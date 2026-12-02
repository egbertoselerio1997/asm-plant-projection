"""Central study workflow: reference generation, nested benchmarks and reports."""
from __future__ import annotations

from copy import deepcopy
from contextlib import nullcontext
from dataclasses import dataclass, replace
import gc
from hashlib import sha256
import json
from pathlib import Path
import shutil
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .analysis import benchmark_latency, master_nested_splits, prediction_displacement, regression_metrics
from .artifacts import create_run, finish_run, json_value, write_json
from .baselines import TuningResult, build_estimator, tune_estimator
from .configuration import ROOT, deep_update
from .data import generate_dataset, input_bounds, latin_hypercube, load_dataset
from .dataset_reuse import load_reusable_dataset
from .definitions import COMPONENTS, COMPOSITE_MATRIX
from .learner import ExtendedICSOR, RESPONSE_NAMES, FEATURE_NAMES, basis_names
from .reporting import make_reports
from .parallel import parallel_map, serial_execution
from .resumption import (RunRecovery, atomic_dump, document, load_run_config,
                         record_resume, run_lock, valid_timing)


def model_settings(config: dict, name: str) -> dict:
    settings = deepcopy(config["models"][name])
    if not config["evaluation"].get("optimize_hyperparameters", True):
        settings["training_defaults"] = deepcopy(config["reference_hyperparameters"]["models"][name]["training_defaults"])
        settings["search_space"] = {}
    overrides = config.get("model_overrides", {}).get(name, {})
    settings["training_defaults"] = deep_update(settings["training_defaults"], overrides)
    # A reduced verification budget is frozen before any scored data is read.
    if not config["scientifically_eligible"]:
        settings["search_space"] = {}
    return settings


def ood_design(config: dict, regime: str) -> tuple[np.ndarray, pd.DataFrame]:
    settings = config["ood"]["regimes"][regime]
    count, seed = int(settings["candidate_count"]), int(settings["seed"])
    lower, upper = input_bounds(config)
    inputs = latin_hypercube(count, seed, config)
    rng = np.random.default_rng(seed)
    features = config["ood"]["feature_indices"]
    records = []
    for index in range(count):
        number = 1 if rng.random() < config["ood"]["one_feature_probability"] else 2
        chosen = rng.choice(features, size=number, replace=False)
        for feature in chosen:
            exceedance = rng.uniform(*settings["exceedance"])
            inputs[index, feature] = upper[feature] + exceedance * (upper[feature] - lower[feature])
        records.append({"candidate_index": index, "regime": regime, "perturbed_feature_count": number,
                        "perturbed_feature_indices": ";".join(map(str, sorted(chosen)))})
    return inputs, pd.DataFrame(records)


def concentration_blocks(inputs: np.ndarray, responses: np.ndarray) -> dict[str, np.ndarray]:
    values = {"mixer": responses[:, :20]}
    values.update({f"reactor_{stage+1}": responses[:, 20*(stage+1):20*(stage+2)] for stage in range(5)})
    values["overflow"] = responses[:, 120:140] / (1 - inputs[:, 6, None])
    values["underflow"] = responses[:, 140:160] / (inputs[:, 5, None] + inputs[:, 6, None])
    return values


def _score_rows(truth, predictions, scales, names):
    aggregate, components = regression_metrics(truth, predictions, scales, names)
    return {key.lower(): value for key, value in aggregate.items()}, components


class StudyRecords:
    RECORD_FIELDS = ("metrics", "components", "blocks", "composites", "physics", "physics_details",
                     "effects", "timings", "failures", "selections", "training_gaps", "ood_strata")
    TABLE_FIELDS = (("components", "component_errors"), ("blocks", "location_errors"),
                    ("composites", "water_quality_errors"), ("physics_details", "physical_case_audits"),
                    ("selections", "hyperparameter_selections"), ("failures", "failure_accounting"),
                    ("training_gaps", "training_validation_gaps"), ("ood_strata", "ood_stratum_metrics"),
                    ("metrics", "metrics"), ("physics", "physics"), ("timings", "timing"),
                    ("effects", "projection_effects"))

    def __init__(self, folder: Path, config: dict):
        self.folder, self.config = folder, config
        self.metrics, self.components, self.blocks, self.composites = [], [], [], []
        self.physics, self.physics_details, self.effects, self.timings, self.failures = [], [], [], [], []
        self.selections, self.training_gaps, self.ood_strata = [], [], []
        self._checkpoint_counts, self._checkpoint_columns = {}, {}
        self.recovery = None

    def evaluate(self, *, model_name: str, estimator, context: ExtendedICSOR,
                 X: np.ndarray, Y: np.ndarray, train_X: np.ndarray, train_Y: np.ndarray,
                 row_ids: np.ndarray, regime: str, sample_size: int, fold: int,
                 fit_seconds: float, context_seconds: float, strata: pd.DataFrame | None = None,
                 measure_timing: bool = True):
        label = {"regime": regime, "sample_size": sample_size, "fold": fold, "model": model_name}
        raw_call = estimator.predict_raw if model_name == "extended_icsor" else estimator.predict
        raw = np.asarray(raw_call(X), dtype=float)
        if raw.shape != Y.shape or not np.isfinite(raw).all():
            raise RuntimeError(f"{model_name} returned invalid raw predictions")
        projected, diagnostics = context.project_raw(X, raw, return_diagnostics=True, raise_on_failure=False)
        valid = np.isfinite(projected).all(axis=1)
        failure_count = int(np.count_nonzero(~valid))
        diagnostics = diagnostics.assign(**label)
        diagnostics["row_id"] = row_ids
        diagnostics.to_csv(self.folder / "tables" / f"projection_{regime}_{sample_size}_{fold}_{model_name}.csv", index=False)
        self.failures.append({**label, "scored_candidates": len(X), "projected_accepted": int(valid.sum()),
                              "projection_failed": failure_count})
        file_label = f"{regime}_{sample_size}_{fold}_{model_name}"
        np.savez_compressed(self.folder / "predictions" / f"{file_label}.npz", inputs=X, targets=Y,
                            raw=raw, projected=projected, projection_accepted=valid,
                            row_ids=row_ids, training_scales=context.state_scale_)
        training_raw = np.asarray(raw_call(train_X), dtype=float)
        training_score, _ = _score_rows(train_Y, training_raw, context.state_scale_, RESPONSE_NAMES)
        train_blocks = concentration_blocks(train_X, train_Y)
        truth_blocks, raw_blocks = concentration_blocks(X, Y), concentration_blocks(X, raw)
        projected_blocks = concentration_blocks(X, projected)
        for kind, values, mask in [("raw", raw, np.ones(len(X), dtype=bool)), ("projected", projected, valid)]:
            if not mask.any():
                continue
            score, components = _score_rows(Y[mask], values[mask], context.state_scale_, RESPONSE_NAMES)
            self.metrics.append({**label, "prediction": kind, "scored_rows": int(mask.sum()),
                                 "eligible_rows": len(X), **score})
            self.components.extend({**label, "prediction": kind, **row} for row in components)
            audit = context.audit(X[mask], values[mask], method=kind, include_closure=False)
            residuals = context.physical_residuals(X[mask], values[mask], include_closure=True)
            audit["negative_standardized_l1"] = residuals["nonnegativity"].sum(axis=1)
            audit["closure_scaled_residual"] = residuals["equality"][:, -1]
            audit["row_id"] = row_ids[mask]
            self.physics_details.extend({**label, "prediction": kind, **row} for row in audit.to_dict("records"))
            physical = {**label, "prediction": kind, "scored_rows": int(mask.sum())}
            for name in ["mass_conservation", "network_inequality", "nonnegativity"]:
                column = audit[f"{name}_violation_max"].to_numpy()
                physical.update({f"{name}_mean": float(column.mean()), f"{name}_median": float(np.median(column)),
                                 f"{name}_max": float(column.max()),
                                 f"{name}_violation_rate": float((audit[f"{name}_violation_count"] > 0).mean())})
            physical.update(prediction_displacement(raw[mask], values[mask], context.state_scale_))
            physical.update(negative_mean_standardized_l1=float(audit.negative_standardized_l1.mean()),
                            negative_median_standardized_l1=float(audit.negative_standardized_l1.median()),
                            negative_max_standardized_l1=float(audit.negative_standardized_l1.max()),
                            closure_max_scaled_residual=float(audit.closure_scaled_residual.abs().max()))
            self.physics.append(physical)
            if strata is not None:
                annotations = strata.set_index("candidate_index").loc[row_ids]
                masks = {f"{number}_coordinate": annotations.perturbed_feature_count.to_numpy() == number
                         for number in [1, 2]}
                for feature in self.config["ood"]["feature_indices"]:
                    masks[f"feature_{FEATURE_NAMES[feature]}"] = np.asarray([
                        str(feature) in str(value).split(";") for value in annotations.perturbed_feature_indices])
                for stratum, selected in masks.items():
                    selected = selected & mask
                    if selected.any():
                        stratum_score, _ = _score_rows(Y[selected], values[selected], context.state_scale_, RESPONSE_NAMES)
                        self.ood_strata.append({**label, "prediction": kind, "stratum": stratum,
                                                "scored_rows": int(selected.sum()), "eligible_rows": int(masks[stratum].sum()),
                                                **stratum_score})
            if kind == "raw":
                self.training_gaps.append({**label, "training_nrmse": training_score["nrmse"],
                                           "validation_nrmse": score["nrmse"],
                                           "gap_nrmse": score["nrmse"] - training_score["nrmse"]})
            values_blocks = raw_blocks if kind == "raw" else projected_blocks
            for block, target in truth_blocks.items():
                block_scale = train_blocks[block].std(axis=0, ddof=0)
                block_score, _ = _score_rows(target[mask], values_blocks[block][mask], block_scale, COMPONENTS)
                self.blocks.append({**label, "prediction": kind, "location": block, **block_score})
                quality_truth = target[mask] @ COMPOSITE_MATRIX.T
                quality_pred = values_blocks[block][mask] @ COMPOSITE_MATRIX.T
                quality_scale = (train_blocks[block] @ COMPOSITE_MATRIX.T).std(axis=0, ddof=0)
                _, quality_components = _score_rows(quality_truth, quality_pred, quality_scale, ["COD", "TN", "TP", "TSS"])
                self.composites.extend({**label, "prediction": kind, "location": block, **row} for row in quality_components)
        if valid.any():
            raw_pair, _ = _score_rows(Y[valid], raw[valid], context.state_scale_, RESPONSE_NAMES)
            projected_pair, _ = _score_rows(Y[valid], projected[valid], context.state_scale_, RESPONSE_NAMES)
            self.effects.append({**label, "paired_rows": int(valid.sum()),
                                 "delta_nrmse": projected_pair["nrmse"] - raw_pair["nrmse"],
                                 **prediction_displacement(raw[valid], projected[valid], context.state_scale_)})
        if measure_timing:
            self.benchmark(model_name=model_name, estimator=estimator, context=context, X=X, regime=regime,
                           sample_size=sample_size, fold=fold, fit_seconds=fit_seconds,
                           context_seconds=context_seconds)

    def benchmark(self, *, model_name, estimator, context, X, regime, sample_size, fold,
                  fit_seconds, context_seconds):
        """Measure prediction only after every training/scoring task in a wave has finished."""
        label = {"regime": regime, "sample_size": sample_size, "fold": fold, "model": model_name}
        file_label = f"{regime}_{sample_size}_{fold}_{model_name}"
        raw_call = estimator.predict_raw if model_name == "extended_icsor" else estimator.predict
        time_label = {**label, "fit_seconds": fit_seconds, "common_context_seconds": context_seconds}
        timing = self.config["timing"]
        paths = {"raw": raw_call,
                 "projection": lambda batch: context.project_raw(batch, raw_call(batch), raise_on_failure=False),
                 "end_to_end": lambda batch: context.project_raw(batch, raw_call(batch), raise_on_failure=False)}
        # Lower-level process pools and native threads are disabled during published
        # latency measurements. Workers from the completed wave are idle here.
        single_thread = getattr(estimator, "single_thread_prediction", nullcontext)
        with serial_execution(), threadpool_limits(limits=1), single_thread():
            # Isolate projection: reuse exactly the corresponding frozen raw batch.
            frozen_inputs = X[np.arange(timing["batch_size"]) % len(X)]
            frozen_raw = raw_call(frozen_inputs)
            paths["projection"] = lambda batch: context.project_raw(batch, frozen_raw, raise_on_failure=False)
            for path, call in paths.items():
                destination = self.folder / "tables" / f"timing_{file_label}_{path}.json"
                measured = valid_timing(destination, self.config, len(X)) if self.recovery is not None else None
                if measured is None:
                    measured = benchmark_latency(call, X, **timing)
                    write_json(destination, measured)
                self.timings.append({**time_label, "prediction": path,
                                     **{key: value for key, value in measured.items() if key != "batch_seconds"}})

    def merge(self, other):
        for name in self.RECORD_FIELDS:
            if name == "selections":
                known = {(row["study"], row["model"]) for row in self.selections}
                self.selections.extend(row for row in other.selections if (row["study"], row["model"]) not in known)
            else:
                getattr(self, name).extend(getattr(other, name))

    def order(self):
        """Restore the original fold/size/model order independently of task completion."""
        regimes = {name: index for index, name in enumerate(["id", *self.config["ood"]["regimes"]])}
        models = {name: index for index, name in enumerate(self.config["enabled_models"])}
        def key(row):
            return (regimes.get(row.get("regime"), len(regimes)), row.get("fold", -1),
                    row.get("sample_size", -1), models.get(row.get("model"), len(models)))
        for name in self.RECORD_FIELDS:
            if name != "selections":
                getattr(self, name).sort(key=key)
        self.selections.sort(key=lambda row: (row["study"] == "full_id",
                             int(row["study"].rsplit("_", 1)[-1]) if row["study"] != "full_id" else -1,
                             models.get(row["model"], len(models))))

    def save(self, *, render_reports=True, incremental=False):
        if incremental:
            # Only the parent writes common CSVs. Appending completed waves keeps
            # audits recoverable without repeatedly rewriting all previous rows.
            # The final save restores canonical ordering and writes each full file.
            for field, name in self.TABLE_FIELDS:
                rows = getattr(self, field)
                previous = self._checkpoint_counts.get(field, 0)
                path = self.folder / "tables" / f"{name}.csv"
                if len(rows) == previous:
                    if not path.exists():
                        pd.DataFrame().to_csv(path, index=False)
                    continue
                frame = pd.DataFrame(rows[previous:])
                columns = list(frame.columns)
                if previous and columns != self._checkpoint_columns[field]:
                    frame = pd.DataFrame(rows)
                    columns = list(frame.columns)
                    previous = 0
                frame.to_csv(path, index=False, mode="a" if previous else "w", header=not previous)
                self._checkpoint_counts[field] = len(rows)
                self._checkpoint_columns[field] = columns
            return
        self.order()
        for records, name in [(self.components, "component_errors"), (self.blocks, "location_errors"),
                              (self.composites, "water_quality_errors"), (self.physics_details, "physical_case_audits"),
                              (self.selections, "hyperparameter_selections"), (self.failures, "failure_accounting"),
                              (self.training_gaps, "training_validation_gaps"), (self.ood_strata, "ood_stratum_metrics")]:
            pd.DataFrame(records).to_csv(self.folder / "tables" / f"{name}.csv", index=False)
        if render_reports:
            make_reports(self.folder, pd.DataFrame(self.metrics), pd.DataFrame(self.physics),
                         pd.DataFrame(self.timings), pd.DataFrame(self.effects))
        else:
            for name, rows in [("metrics", self.metrics), ("physics", self.physics),
                               ("timing", self.timings), ("projection_effects", self.effects)]:
                pd.DataFrame(rows).to_csv(self.folder / "tables" / f"{name}.csv", index=False)


def _fit_context(config, X, Y, fixed=None):
    settings = deepcopy(config["learner"])
    execution = config.get("execution", {})
    settings["inner_workers"] = execution.get("inner_workers", 1)
    settings["projection_workers"] = execution.get("projection_workers", 1)
    settings["projection_chunk_size"] = execution.get("projection_chunk_size", 32)
    started = perf_counter()
    context = ExtendedICSOR(settings).fit(X, Y, fixed_penalties=fixed)
    return context, perf_counter() - started


def _training_signature(config, X, Y, extra):
    digest = sha256(json.dumps({"learner": config["learner"], "seed": config["seed"], "extra": extra},
                               sort_keys=True).encode())
    for array in (X, Y):
        values = np.ascontiguousarray(array)
        digest.update(str((values.shape, values.dtype.str)).encode())
        digest.update(values.tobytes())
    return digest.hexdigest()


def _same_partition(path, partition):
    return json.dumps(document(path), sort_keys=True) == json.dumps(partition, default=json_value, sort_keys=True)


def _retained_context(config, folder, label, X, Y, fixed=None):
    path = folder / "_resume" / "contexts" / f"{label}.joblib"
    # The original unfixed selection and its deterministic fixed replay represent
    # the same frozen context. Include training identity and learner contract.
    signature = _training_signature(config, X, Y, "physical_context")
    if path.is_file():
        try:
            saved = joblib.load(path)
            if saved["signature"] == signature:
                context = saved["context"]
                execution = config.get("execution", {})
                for name in ("inner_workers", "projection_workers", "projection_chunk_size"):
                    if name in execution:
                        context.config[name] = execution[name]
                return context, saved["seconds"]
        except Exception:
            pass
    context, seconds = _fit_context(config, X, Y, fixed)
    atomic_dump({"signature": signature, "context": context, "seconds": seconds}, path)
    return context, seconds


def _saved_selection(config, name, X, Y, folder, study_name):
    path = folder / "_resume" / "selections" / f"{study_name}_{name}.joblib"
    recovery = RunRecovery(folder, config, StudyRecords.TABLE_FIELDS)
    signature = _training_signature(config, X, Y, {"model": model_settings(config, name),
                                    "evaluation": config["evaluation"]})
    if path.is_file():
        try:
            saved = joblib.load(path)
            if (saved["signature"] == signature and isinstance(saved.get("params"), dict)
                    and isinstance(saved.get("trials"), list) and isinstance(saved.get("selections"), list)
                    and all(name in saved for name in ("score", "search_seconds", "parameter_source"))):
                rows = [row for row in saved["selections"] if row.get("study") == study_name and row.get("model") == name]
                if (len(rows) == 1 and recovery.selection_row_valid(rows[0])
                        and saved["params"] == json.loads(rows[0]["best_parameters_json"])):
                    return saved, signature
        except Exception:
            pass
    # Older runs did not archive selected estimators, but their complete search
    # and selected parameter vector allow a deterministic refit without retuning.
    if recovery.selection_valid(study_name, name):
        try:
            frame = pd.read_csv(recovery.source_tables / "hyperparameter_selections.csv")
        except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
            return None, signature
        selected = frame.loc[(frame.study == study_name) & (frame.model == name)]
        if len(selected) == 1:
            row = selected.iloc[0].to_dict()
            if not recovery.selection_row_valid(row):
                return None, signature
            parameters = document(folder / "tables" / f"parameters_{study_name}_{name}.json")
            trials = json.loads((folder / "tables" / f"search_{study_name}_{name}.json").read_text(encoding="utf-8"))
            score = row["best_nmse"]
            return {"signature": signature, "params": json.loads(row["best_parameters_json"]),
                    "score": None if pd.isna(score) else float(score), "trials": trials,
                    "search_seconds": float(row["search_seconds"]), "selections": [row],
                    "parameter_source": parameters["parameter_source"], "provenance": parameters.get("provenance")}, signature
    return None, signature


def _tune_baseline(config, name, X, Y, folder, study_name, records):
    settings = model_settings(config, name)
    selection_enabled = config["evaluation"].get("optimize_hyperparameters", True)
    execution = config.get("execution", {})
    output_workers = execution.get("output_workers", config["evaluation"]["n_jobs"])
    estimator_threads = execution.get("native_threads", 1)
    saved, signature = _saved_selection(config, name, X, Y, folder, study_name)
    if saved is not None:
        estimator = build_estimator(name, settings, config["seed"], saved["params"], n_jobs=output_workers,
                                    estimator_threads=estimator_threads).fit(X, Y)
        result = TuningResult(estimator=estimator, best_params=saved["params"], trials=saved["trials"],
                              search_seconds=saved["search_seconds"], best_score=saved["score"])
        parameter_source, provenance = saved["parameter_source"], saved.get("provenance")
        print(f"Reuse frozen selection {study_name}/{name}; refit retained parameters", flush=True)
    elif selection_enabled:
        result = tune_estimator(name, settings, X, Y,
                                cv=config["evaluation"]["inner_folds"], n_trials=config["evaluation"]["n_trials"],
                                seed=config["seed"], n_jobs=output_workers,
                                estimator_threads=estimator_threads,
                                inner_workers=execution.get("inner_workers", 1))
        parameter_source = "Optuna inner-training selection"
        provenance = None
    else:
        estimator = build_estimator(name, settings, config["seed"], n_jobs=output_workers,
                                    estimator_threads=estimator_threads).fit(X, Y)
        result = TuningResult(estimator=estimator, best_params=deepcopy(settings["training_defaults"]),
                              trials=[], search_seconds=0.0, best_score=None)
        reference = config["reference_hyperparameters"]["models"][name]
        parameter_source = reference["parameter_source"]
        provenance = reference.get("provenance", {})
    mode = "optuna" if selection_enabled else "reference_parameters"
    effective = deep_update(settings["training_defaults"], result.best_params)
    write_json(folder / "tables" / f"search_{study_name}_{name}.json", result.trials)
    write_json(folder / "tables" / f"parameters_{study_name}_{name}.json", {
        "selection_mode": mode, "selection_performed": selection_enabled,
        "parameter_source": parameter_source, "provenance": provenance,
        "effective_parameters": effective, "configured_overrides": config.get("model_overrides", {}).get(name, {}),
        "scaling_policy": settings.get("hyperparameters", settings),
        "study_seed": config["seed"], "n_jobs": config["evaluation"]["n_jobs"],
        "configured_execution": execution,
        "requested_output_workers": output_workers,
        "fitted_estimator_threads": getattr(result.estimator, "estimator_threads_", estimator_threads),
    })
    records.selections.append({"study": study_name, "model": name, "search_seconds": result.search_seconds,
                               "best_nmse": result.best_score, "best_parameters_json": json.dumps(result.best_params, sort_keys=True),
                               "selection_mode": mode, "selection_performed": selection_enabled,
                               "trial_count": len(result.trials), "parameter_source": parameter_source,
                               "effective_parameters_json": json.dumps(effective, sort_keys=True)})
    atomic_dump({"signature": signature, "params": result.best_params, "score": result.best_score,
                 "trials": result.trials, "search_seconds": result.search_seconds,
                 "selections": records.selections, "parameter_source": parameter_source, "provenance": provenance},
                folder / "_resume" / "selections" / f"{study_name}_{name}.joblib")
    return result


@dataclass
class _ModelTask:
    config: dict
    folder: Path
    name: str
    context: ExtendedICSOR
    context_seconds: float
    train_X: np.ndarray
    train_Y: np.ndarray
    X: np.ndarray
    Y: np.ndarray
    row_ids: np.ndarray
    regime: str
    sample_size: int
    fold: int
    mode: str
    parameters: dict | None = None
    estimator: object | None = None
    fit_seconds: float | None = None
    strata: pd.DataFrame | None = None
    estimator_path: Path | None = None


@dataclass
class _ScoredModel:
    records: StudyRecords
    estimator: object
    best_params: dict | None
    fit_seconds: float


def _fit_context_task(task):
    config, folder, fold, X, Y, fixed = task
    context, seconds = _retained_context(config, folder, f"outer_{fold}", X, Y, fixed)
    if fixed is None:
        context.cv_results_.to_csv(folder / "tables" / f"ridge_outer_{fold}.csv", index=False)
    return fold, context, seconds


def _fit_partition_context_task(task):
    config, size, fold, X, Y, fixed, *retained_folder = task
    context, seconds = (_retained_context(config, retained_folder[0], f"id_{size}_{fold}", X, Y, fixed)
                        if retained_folder else _fit_context(config, X, Y, fixed))
    return size, fold, context, seconds


def _context_waves(splits, config):
    """Bound OOF-context memory while admitting independent sample sizes together."""
    execution = config.get("execution", {})
    budget = max(1, min(int(execution.get("workers", 1)),
                        int(execution.get("fold_workers", execution.get("workers", 1)))))
    # A persistent fold's smaller partitions share frozen settings, but their
    # fits are independent. Adjacent sizes can therefore use the same wave.
    pending = sorted(splits, key=lambda split: (split["fold"], split["sample_size"]))
    for start in range(0, len(pending), budget):
        yield pending[start:start + budget]


def _evaluate_id_partitions(splits, contexts, config, folder, X, Y, row_ids, records,
                            selected_parameters, *, selection):
    """Share one fitted physical context among every model for its partition."""
    tasks = []
    for split in splits:
        train, test, fold, size = split["train_idx"], split["test_idx"], split["fold"], split["sample_size"]
        context, seconds = contexts[(size, fold)]
        train_X, train_Y, test_X, test_Y = X[train], Y[train], X[test], Y[test]
        for name in config["enabled_models"]:
            if records.recovery is not None and ("id", size, fold, name) in records.recovery.completed:
                continue
            tasks.append(_ModelTask(config, folder, name, context, seconds, train_X, train_Y,
                         test_X, test_Y, row_ids[test], "id", size, fold,
                         "selection" if selection else "fit",
                         parameters=selected_parameters.get((fold, name))))
    return _evaluate_waves(tasks, records)


def _score_model_task(task: _ModelTask) -> _ScoredModel:
    """Fit and score a private estimator; only unique per-model artifacts are written."""
    records = StudyRecords(task.folder, task.config)
    best_params = None
    if task.name == "extended_icsor":
        estimator, fit_seconds = task.context, task.context_seconds
    elif task.mode == "selection":
        selected = _tune_baseline(task.config, task.name, task.train_X, task.train_Y,
                                  task.folder, f"outer_{task.fold}", records)
        estimator, best_params = selected.estimator, selected.best_params
        fit_seconds = getattr(estimator, "fit_seconds_", np.nan)
    elif task.mode == "fit":
        execution = task.config.get("execution", {})
        started = perf_counter()
        estimator = build_estimator(task.name, model_settings(task.config, task.name), task.config["seed"],
                                     task.parameters,
                                     n_jobs=execution.get("output_workers", task.config["evaluation"]["n_jobs"]),
                                     estimator_threads=execution.get("native_threads", 1)).fit(task.train_X, task.train_Y)
        fit_seconds = perf_counter() - started
    else:
        # These archives were produced by the current run before any OOD
        # response was accessed. Load only this wave's frozen fitted models.
        estimator = joblib.load(task.estimator_path) if task.estimator_path is not None else task.estimator
        fit_seconds = task.fit_seconds
    print(f"Evaluate {task.name}, {task.regime} n={task.sample_size}, fold={task.fold}", flush=True)
    records.evaluate(model_name=task.name, estimator=estimator, context=task.context,
                     X=task.X, Y=task.Y, train_X=task.train_X, train_Y=task.train_Y,
                     row_ids=task.row_ids, regime=task.regime, sample_size=task.sample_size,
                     fold=task.fold, fit_seconds=fit_seconds, context_seconds=task.context_seconds,
                     strata=task.strata, measure_timing=False)
    return _ScoredModel(records, estimator, best_params, fit_seconds)


def _large_forest_task(task):
    """Avoid copying a multi-GiB, 161-output forest between worker and parent."""
    if getattr(task, "name", None) not in ("random_forest_regressor", "extra_trees_regressor"):
        return False
    settings = model_settings(task.config, task.name)
    params = deep_update(settings["training_defaults"], getattr(task, "parameters", None) or {})
    rows, outputs = task.train_Y.shape
    trees = int(params.get("n_estimators", 100))
    leaf = params.get("min_samples_leaf", 1)
    depth = params.get("max_depth")
    if task.mode == "selection":
        space = settings.get("search_space", {})
        trees = max(trees, int(space.get("n_estimators", {}).get("high", trees)))
        leaf = min(leaf, space.get("min_samples_leaf", {}).get("low", leaf))
        if "max_depth" in space:
            depth = None  # Use the conservative size of any allowed tree.
    minimum_leaf = max(1, int(np.ceil(leaf * rows if 0 < leaf < 1 else leaf)))
    nodes = max(1, 2 * int(np.ceil(rows / minimum_leaf)) - 1)
    if depth is not None and int(depth) < 30:
        nodes = min(nodes, 2 ** (int(depth) + 1) - 1)
    # Values plus sklearn's per-node bookkeeping, before serialization copies.
    estimated_bytes = trees * nodes * (8 * outputs + 72)
    return estimated_bytes >= 1024 ** 3


def _task_waves(tasks, config):
    """Bound live fitted models by the global, fold and per-fold model budgets."""
    execution = config.get("execution", {})
    budget = max(1, int(execution.get("workers", 1)))
    fold_budget = max(1, int(execution.get("fold_workers", budget)))
    model_budget = max(1, int(execution.get("model_workers", budget)))
    pending = list(tasks)
    while pending:
        wave, deferred, per_fold = [], [], {}
        for task in pending:
            if _large_forest_task(task):
                if wave:
                    deferred.append(task)
                    continue
                # A single direct parent job avoids a second resident copy.
                # Inner CV is also serial while that large model is live.
                constrained = deep_update(task.config, {"execution": {
                    "inner_workers": 1, "output_workers": 1,
                }})
                wave.append(replace(task, config=constrained))
                per_fold[task.fold] = model_budget
                continue
            if wave and _large_forest_task(wave[0]):
                deferred.append(task)
                continue
            fold = task.fold
            can_start = (len(wave) < budget and per_fold.get(fold, 0) < model_budget
                         and (fold in per_fold or len(per_fold) < fold_budget))
            if can_start:
                wave.append(task)
                per_fold[fold] = per_fold.get(fold, 0) + 1
            else:
                deferred.append(task)
        yield wave
        pending = deferred


def _evaluate_waves(tasks, records):
    """Complete compute waves, then benchmark without overlapping CPU work.

    Each wave retains at most ``execution.workers`` estimators. Smaller fitted
    models are discarded immediately after their isolated latency measurements;
    only largest-partition selected parameter dictionaries are retained.
    """
    selected = {}
    for wave in _task_waves(tasks, records.config):
        results = parallel_map(_score_model_task, wave, workers=len(wave),
                               native_threads=records.config.get("execution", {}).get("native_threads", 1))
        # parallel_map returns only after every score task has finished. No new
        # work is submitted until all benchmarks in this bounded wave complete.
        for task, result in zip(wave, results, strict=True):
            records.merge(result.records)
            previous_timing = len(records.timings)
            records.benchmark(model_name=task.name, estimator=result.estimator, context=task.context,
                              X=task.X, regime=task.regime, sample_size=task.sample_size, fold=task.fold,
                              fit_seconds=result.fit_seconds, context_seconds=task.context_seconds)
            if records.recovery is not None:
                result.records.timings = records.timings[previous_timing:]
                records.recovery.commit(task, result.records)
            if result.best_params is not None:
                selected[(task.fold, task.name)] = result.best_params
            result.estimator = None
        results.clear()
        del result
        gc.collect()
        records.save(render_reports=False, incremental=True)
    return selected


def _archive_full_model(name, estimator, folder):
    path = folder / "models" / f"{name}.joblib"
    atomic_dump(estimator, path)
    if name in ["pls_regressor", "multitask_elastic_net_regressor", "multitask_lasso_regressor"]:
        np.savez_compressed(folder / "models" / f"{name}_coefficients.npz", **estimator.linear_coefficients(),
                            feature_names=np.asarray(FEATURE_NAMES), response_names=np.asarray(RESPONSE_NAMES))
    return path


def _full_selection_task(task):
    config, name, X, Y, folder = task
    records = StudyRecords(folder, config)
    result = _tune_baseline(config, name, X, Y, folder, "full_id", records)
    seconds = getattr(result.estimator, "fit_seconds_", np.nan)
    # Each worker owns a unique permanent filename. Returning descriptors avoids
    # retaining or transporting all frozen full-ID forests in the parent.
    path = _archive_full_model(name, result.estimator, folder)
    _commit_full_model(config, name, X, Y, folder, path, seconds)
    return name, path, seconds, records


def _commit_full_model(config, name, X, Y, folder, path, seconds):
    from .artifacts import file_hash
    artifacts = [path]
    if name in ["pls_regressor", "multitask_elastic_net_regressor", "multitask_lasso_regressor"]:
        artifacts.append(folder / "models" / f"{name}_coefficients.npz")
    write_json(folder / "_resume" / f"full_{name}.json", {
        "signature": _training_signature(config, X, Y, name), "fit_seconds": seconds,
        "file_sha256": {value.relative_to(folder).as_posix(): file_hash(value) for value in artifacts}})


def _retained_full_model(config, name, X, Y, folder):
    from .artifacts import file_hash
    receipt = folder / "_resume" / f"full_{name}.json"
    try:
        saved = document(receipt)
        if saved["signature"] != _training_signature(config, X, Y, name):
            return None
        files = saved["file_sha256"]
        required = f"models/{name}.joblib"
        if not isinstance(files, dict) or required not in {value.replace("\\", "/") for value in files}:
            return None
        for relative, digest in files.items():
            path = (folder / relative.replace("\\", "/")).resolve()
            if not path.is_relative_to(folder.resolve()) or not path.is_file() or file_hash(path) != digest:
                return None
        return folder / "models" / f"{name}.joblib", saved["fit_seconds"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def export_interpretation(context: ExtendedICSOR, X: np.ndarray, row_ids: np.ndarray,
                          config: dict, folder: Path) -> None:
    """Explain one accepted median-nearest state and the full projected response."""
    lower, upper = input_bounds(config)
    location = np.argmin(np.linalg.norm((X - np.median(X, axis=0)) / (upper-lower), axis=1))
    representative = X[location:location+1]
    raw = context.predict_raw(representative)
    projected, diagnostics = context.predict(representative, return_diagnostics=True, raise_on_failure=False)
    design = context.model_.feature_map.transform(representative[:, :7], representative[:, 7:])[0]
    contributions = design[:, None] * context.model_.coefficients.T * context.state_scale_[None, :]
    contributions[0] += context.model_.response_center
    if not np.allclose(contributions.sum(axis=0), raw[0], rtol=1e-10, atol=1e-10):
        raise RuntimeError("Named regression contributions do not reconstruct the raw response")
    table = pd.DataFrame(contributions, index=basis_names(), columns=RESPONSE_NAMES)
    table.rename_axis("basis_term").reset_index().to_csv(folder / "models" / "representative_contributions.csv", index=False)
    np.savez_compressed(folder / "models" / "representative_prediction.npz", inputs=representative,
                        row_id=row_ids[location], raw=raw, projected=projected, displacement=projected-raw,
                        contributions=contributions)
    diagnostics.to_csv(folder / "models" / "representative_projection_audit.csv", index=False)
    # Evaluate all independent +/- perturbations in one ordered batch instead
    # of rebuilding prediction/projection inputs in 27 separate calls.
    steps = (upper - lower) * config["interpretation"]["finite_difference_fraction"]
    perturbations = np.repeat(representative, 2 * len(FEATURE_NAMES), axis=0)
    columns = np.arange(len(FEATURE_NAMES))
    perturbations[2 * columns, columns] -= steps
    perturbations[2 * columns + 1, columns] += steps
    raw_pairs = context.predict_raw(perturbations).reshape(len(FEATURE_NAMES), 2, -1)
    projected_pairs = context.predict(perturbations, raise_on_failure=False).reshape(len(FEATURE_NAMES), 2, -1)
    sensitivity = []
    for column, name in enumerate(FEATURE_NAMES):
        step = steps[column]
        derivative_raw = (raw_pairs[column, 1]-raw_pairs[column, 0])/(2*step)
        derivative_projected = (projected_pairs[column, 1]-projected_pairs[column, 0])/(2*step)
        sensitivity.extend({"input": name, "response": response, "step": step,
                            "raw_derivative": derivative_raw[j], "projected_derivative": derivative_projected[j],
                            "projection_accepted": bool(np.isfinite(projected_pairs[column]).all())}
                           for j, response in enumerate(RESPONSE_NAMES))
    pd.DataFrame(sensitivity).to_csv(folder / "models" / "representative_sensitivities.csv", index=False)
    if np.isfinite(projected).all():
        residuals = context.physical_residuals(representative, projected, include_closure=True)
        write_json(folder / "models" / "representative_active_constraints.json", {
            "candidate_row_id": row_ids[location], "interpretation": "numerical local fitted response, not a causal effect",
            "active_physical_inequalities": np.flatnonzero(np.abs(residuals["inequality"][0]) <= context.config["projection"]["active_set_tolerance"]),
            "active_nonnegative_coordinates": np.flatnonzero(np.abs(projected[0]/context.state_scale_) <= context.config["projection"]["active_set_tolerance"]),
        })


def _execute_study(config: dict, *, reference: Path | None = None, reuse_run: Path | None = None,
                   _resume_folder: Path | None = None, _recovery: RunRecovery | None = None,
                   _fresh_folder: Path | None = None) -> Path:
    config = deepcopy(config)
    reuse_value = reuse_run if reuse_run is not None else config.get("reuse_run")
    reuse_source = Path(reuse_value).resolve() if reuse_value else None
    if reference is not None and reuse_source is not None:
        raise ValueError("Choose either validation-reference reuse or a prior-run dataset source.")
    if reuse_source is not None and _resume_folder is None:
        if not reuse_source.is_dir():
            raise ValueError(f"The reusable run folder does not exist: {reuse_source}")
        config["reuse_run"] = str(reuse_source)
    folder = _resume_folder or _fresh_folder or create_run(ROOT, config)
    records = StudyRecords(folder, config)
    recovery = _recovery or RunRecovery(folder, config, StudyRecords.TABLE_FIELDS)
    recovery.prepare(fresh=_resume_folder is None)
    records.recovery = recovery
    if _resume_folder is not None:
        recovery.restore(records)
        records.save(render_reports=False)
    for field, _ in records.TABLE_FIELDS:
        rows = getattr(records, field)
        records._checkpoint_counts[field] = len(rows)
        records._checkpoint_columns[field] = list(pd.DataFrame(rows).columns)
    print(f"Run artifacts: {folder}", flush=True)
    selection_label = "Optuna search" if config["evaluation"].get("optimize_hyperparameters", True) else "fixed reference parameters; Optuna omitted"
    print(f"Baseline hyperparameters: {selection_label}", flush=True)
    try:
        started = perf_counter()
        dataset_provenance = []
        if _resume_folder is not None and (folder / "datasets" / "reuse_provenance.json").is_file():
            dataset_provenance = json.loads((folder / "datasets" / "reuse_provenance.json").read_text(encoding="utf-8"))
        dataset = None
        if _resume_folder is not None:
            dataset, _ = load_reusable_dataset(folder, "id", config)
            if dataset is not None:
                print(f"Resume ID references: {len(dataset.inputs)} accepted; generation complete", flush=True)
        elif reuse_source is not None:
            dataset, provenance = load_reusable_dataset(reuse_source, "id", config)
            dataset_provenance.append(provenance)
            if dataset is not None:
                shutil.copytree(Path(provenance["source_dataset"]), folder / "datasets" / "id")
                print(f"Reusing ID dataset: {len(dataset.inputs)} accepted of {len(dataset.candidate_inputs)} attempted; generation skipped", flush=True)
            else:
                print("No complete ID dataset found in the referenced run; generating the configured ID design", flush=True)
        if dataset is None and reference is None:
            dataset = generate_dataset(config, ROOT / config["workbook"], folder / "datasets" / "id",
                                       **({"resume": True} if _resume_folder is not None else {}),
                                       progress_callback=lambda row: print(f"ID candidate {row['candidate_index']}: {'accepted' if row['accepted'] else row['rejection_reason']}", flush=True))
        elif reference is not None:
            if config["scientifically_eligible"]:
                raise ValueError("External validation reference reuse is allowed only in a verification profile.")
            dataset = load_dataset(reference)
            shutil.copytree(reference if reference.is_dir() else reference.parent, folder / "datasets" / "id")
        X, Y = dataset.inputs, dataset.responses
        n_rows = len(X)
        evaluation = config["evaluation"]
        fold_count = evaluation["outer_folds"]
        sizes = sorted({int(np.floor(n_rows * fraction)) for fraction in evaluation["sample_fractions"]})
        if not sizes or sizes[0] * (fold_count-1) // fold_count < evaluation["minimum_training_rows"]:
            raise RuntimeError(f"Only {n_rows} accepted references; the prespecified smallest training partition is too small.")
        partition = master_nested_splits(n_rows, sizes, fold_count, config["seed"])
        partition_path = folder / "datasets" / "nested_partitions.json"
        if partition_path.is_file():
            if not _same_partition(partition_path, partition):
                raise ValueError("Archived nested partitions differ from the frozen study design")
        else:
            write_json(partition_path, partition)
        summary_path = folder / "tables" / "generation_id_summary.json"
        summary = {
            "attempted": len(dataset.candidate_inputs), "accepted": n_rows, "rejected": len(dataset.candidate_inputs)-n_rows,
            "accepted_sample_sizes": sizes, "generation_seconds": 0.0 if dataset_provenance and dataset_provenance[0]["reused"] else perf_counter()-started,
            "dataset_preparation_seconds": perf_counter()-started,
            "dataset_reused": bool(dataset_provenance and dataset_provenance[0]["reused"])}
        if not summary_path.is_file():
            write_json(summary_path, summary)
        if reuse_source is not None and _resume_folder is None:
            write_json(folder / "datasets" / "reuse_provenance.json", dataset_provenance)
        execution = config.get("execution", {})
        fold_workers = min(int(execution.get("workers", 1)), int(execution.get("fold_workers", 1)))
        largest_splits = [item for item in partition["splits"] if item["sample_size"] == sizes[-1]]
        selected_parameters = {(int(row["study"].rsplit("_", 1)[-1]), row["model"]):
                               json.loads(row["best_parameters_json"])
                               for row in records.selections if row["study"].startswith("outer_")}
        pending_splits = [item for item in partition["splits"] if any(
            ("id", item["sample_size"], item["fold"], name) not in recovery.completed
            for name in config["enabled_models"])]
        needed_folds = {item["fold"] for item in pending_splits}
        for item in largest_splits:
            for name in config["enabled_models"]:
                if name != "extended_icsor" and (item["fold"], name) not in selected_parameters:
                    needed_folds.add(item["fold"])
                    recovery.completed.discard(("id", sizes[-1], item["fold"], name))
        retained_penalties = {}
        for item in largest_splits:
            path = folder / "tables" / f"ridge_outer_{item['fold']}.csv"
            if path.is_file():
                ridge = pd.read_csv(path)
                response = ridge.loc[ridge.response_selected, "ridge_penalty"]
                closure = ridge.loc[ridge.closure_selected, "ridge_penalty"]
                if len(response) == len(closure) == 1:
                    retained_penalties[item["fold"]] = (float(response.iloc[0]), float(closure.iloc[0]))
        print(f"Select largest-partition settings across {fold_count} persistent outer folds", flush=True)
        fitted = parallel_map(_fit_context_task,
                              [(config, folder, item["fold"], X[item["train_idx"]], Y[item["train_idx"]],
                                retained_penalties.get(item["fold"]))
                               for item in largest_splits if item["fold"] in needed_folds], workers=fold_workers,
                              native_threads=execution.get("native_threads", 1))
        largest_contexts = {(sizes[-1], fold): (context, seconds) for fold, context, seconds in fitted}
        fixed_penalties = {fold: (context.ridge_penalty_, context.closure_ridge_penalty_)
                           for fold, context, _ in fitted}
        # Largest-partition selection is frozen before any smaller fit. Evaluation
        # scheduling is independent of the archived, immutable master fold IDs.
        selected_parameters.update(_evaluate_id_partitions(
            [item for item in largest_splits if item["fold"] in needed_folds], largest_contexts, config, folder,
            X, Y, dataset.accepted_indices, records, selected_parameters, selection=True))
        del largest_contexts, fitted
        gc.collect()
        smaller_splits = [item for item in pending_splits if item["sample_size"] != sizes[-1]]
        for splits in _context_waves(smaller_splits, config):
            fitted = parallel_map(_fit_partition_context_task,
                [(config, item["sample_size"], item["fold"], X[item["train_idx"]], Y[item["train_idx"]],
                  fixed_penalties[item["fold"]], folder) for item in splits],
                workers=fold_workers, native_threads=execution.get("native_threads", 1))
            contexts = {(size, fold): (context, seconds) for size, fold, context, seconds in fitted}
            _evaluate_id_partitions(splits, contexts, config, folder, X, Y, dataset.accepted_indices,
                                     records, selected_parameters, selection=False)
            del contexts, fitted
            gc.collect()
        # Full-ID training is completed before accessing OOD responses.
        print("Fit frozen full-ID learners for extrapolation", flush=True)
        full_context, full_context_seconds = _retained_context(config, folder, "full_id", X, Y)
        full_context.coefficient_table().to_csv(folder / "models" / "extended_icsor_coefficients.csv", index=False)
        write_json(folder / "models" / "extended_icsor_interpretation.json", full_context.interpretation_metadata())
        export_interpretation(full_context, X, dataset.accepted_indices, config, folder)
        full_context.cv_results_.to_csv(folder / "tables" / "ridge_full_id.csv", index=False)
        write_json(folder / "models" / "extended_icsor_fit.json", full_context.fitting_diagnostics())
        extended_archive = _retained_full_model(config, "extended_icsor", X, Y, folder)
        if extended_archive is None:
            extended_path = _archive_full_model("extended_icsor", full_context, folder)
            _commit_full_model(config, "extended_icsor", X, Y, folder, extended_path, full_context_seconds)
            extended_archive = (extended_path, full_context_seconds)
        final_models = {"extended_icsor": extended_archive}
        for name in config["enabled_models"]:
            if name != "extended_icsor":
                saved_model = _retained_full_model(config, name, X, Y, folder)
                if saved_model is not None:
                    final_models[name] = saved_model
        full_tasks = [_ModelTask(config, folder, name, full_context, full_context_seconds, X, Y,
                                X, Y, dataset.accepted_indices, "id", n_rows, -1, "selection")
                      for name in config["enabled_models"] if name not in final_models]
        for wave in _task_waves(full_tasks, config):
            results = parallel_map(_full_selection_task,
                                   [(task.config, task.name, X, Y, folder) for task in wave], workers=len(wave),
                                   native_threads=execution.get("native_threads", 1))
            for name, estimator_path, seconds, selection_records in results:
                final_models[name] = (estimator_path, seconds)
                records.merge(selection_records)
            results.clear()
            del selection_records
            gc.collect()
            records.save(render_reports=False, incremental=True)
        del full_tasks
        for regime in config["ood"]["regimes"]:
            inputs, design_audit = ood_design(config, regime)
            block_config = deep_update(config, {"generation": config["ood"]["regimes"][regime]})
            ood = None
            if _resume_folder is not None:
                ood, _ = load_reusable_dataset(folder, regime, config, expected_inputs=inputs)
                if ood is not None:
                    print(f"Resume {regime} references: {len(ood.inputs)} accepted; generation complete", flush=True)
            elif reuse_source is not None:
                ood, provenance = load_reusable_dataset(reuse_source, regime, config, expected_inputs=inputs)
                dataset_provenance.append(provenance)
                if ood is not None:
                    shutil.copytree(Path(provenance["source_dataset"]), folder / "datasets" / regime)
                    print(f"Reusing {regime} dataset: {len(ood.inputs)} accepted; generation skipped", flush=True)
                else:
                    print(f"No complete {regime} dataset found in the referenced run; generating the configured excursion design", flush=True)
                write_json(folder / "datasets" / "reuse_provenance.json", dataset_provenance)
            if ood is None:
                ood = generate_dataset(block_config, ROOT / config["workbook"], folder / "datasets" / regime, inputs=inputs,
                                       **({"resume": True} if _resume_folder is not None else {}),
                                       progress_callback=lambda row: print(f"OOD {regime} candidate {row['candidate_index']}: {'accepted' if row['accepted'] else row['rejection_reason']}", flush=True))
            design_audit["accepted"] = design_audit.candidate_index.isin(ood.accepted_indices)
            design_audit.to_csv(folder / "datasets" / regime / "extrapolation_design.csv", index=False)
            if len(ood.inputs) == 0:
                records.failures.append({"regime": regime, "model": "mechanistic_reference", "scored_candidates": len(inputs), "projection_failed": 0,
                                         "reference_failure": "No candidate passed the mechanistic reference audit."})
                continue
            tasks = [_ModelTask(config, folder, name, full_context, full_context_seconds, X, Y,
                                ood.inputs, ood.responses, ood.accepted_indices, regime, n_rows, -1, "frozen",
                                estimator_path=final_models[name][0], fit_seconds=final_models[name][1], strata=design_audit)
                     for name in config["enabled_models"] if (regime, n_rows, -1, name) not in recovery.completed]
            _evaluate_waves(tasks, records)
        records.save()
        failed = sum(row.get("projection_failed", 0) for row in records.failures)
        empty_regimes = any("reference_failure" in row for row in records.failures)
        _commit_reports(folder)
        finish_run(folder, status="completed", details={"accepted_id_rows": n_rows, "models_evaluated": config["enabled_models"],
                   "reused_dataset_regimes": [row["regime"] for row in dataset_provenance if row["reused"]],
                   "dataset_source_run": str(reuse_source) if reuse_source else None,
                   "projection_failures": failed, "scientifically_eligible": config["scientifically_eligible"] and failed == 0 and not empty_regimes,
                   "scientific_eligibility_reasons": [reason for condition, reason in [(not config["scientifically_eligible"], "verification_profile"),
                          (failed > 0, "projection_audit_failures"), (empty_regimes, "empty_ood_reference")] if condition]})
        return folder
    except BaseException as error:
        records.save(render_reports=False)
        finish_run(folder, status="failed", details={"error_type": type(error).__name__, "error": str(error), "scientifically_eligible": False})
        raise


def execute_study(config: dict, *, reference: Path | None = None, reuse_run: Path | None = None) -> Path:
    config = deepcopy(config)
    reuse_value = reuse_run if reuse_run is not None else config.get("reuse_run")
    if reference is not None and reuse_value:
        raise ValueError("Choose either validation-reference reuse or a prior-run dataset source.")
    if reuse_value and not Path(reuse_value).resolve().is_dir():
        raise ValueError(f"The reusable run folder does not exist: {reuse_value}")
    if reuse_value:
        config["reuse_run"] = str(Path(reuse_value).resolve())
    if reference is not None and config["scientifically_eligible"]:
        raise ValueError("External validation reference reuse is allowed only in a verification profile.")
    folder = create_run(ROOT, config)
    with run_lock(folder):
        return _execute_study(config, reference=reference, reuse_run=reuse_run, _fresh_folder=folder)


def _commit_reports(folder):
    from .artifacts import file_hash
    artifacts = [*folder.joinpath("figures").glob("*.pdf"), *folder.joinpath("figures").glob("*.png"),
                 *(folder / "tables" / f"{name}.csv" for _, name in StudyRecords.TABLE_FIELDS),
                 *folder.joinpath("tables").glob("*_summary.csv"), *folder.joinpath("tables").glob("*_summary.tex"),
                 folder / "tables" / "learning_curve_auc.csv"]
    write_json(folder / "_resume" / "reports.json", {
        "file_sha256": {path.relative_to(folder).as_posix(): file_hash(path) for path in artifacts if path.is_file()}})


def _reports_complete(folder, has_ood):
    from .artifacts import file_hash
    names = ["learning_curves", "id_accuracy", "projection_accuracy_effect"]
    if has_ood:
        names.append("ood_accuracy")
    if any(not (folder / "figures" / f"{name}.{suffix}").is_file() for name in names for suffix in ("pdf", "png")):
        return False
    try:
        saved = document(folder / "_resume" / "reports.json")["file_sha256"]
        return bool(saved) and all((folder / relative).is_file() and file_hash(folder / relative) == digest
                                   for relative, digest in saved.items())
    except (OSError, ValueError, KeyError):
        return False


def _inspect_state(folder, config):
    recovery = RunRecovery(folder, config, StudyRecords.TABLE_FIELDS)
    dataset, _ = load_reusable_dataset(folder, "id", config)
    expected = {}
    datasets = {"id": {"status": "complete" if dataset is not None else "incomplete",
                       "attempted": config["generation"]["candidate_count"],
                       "accepted": len(dataset.inputs) if dataset is not None else None}}
    final_models = {}
    ood_datasets = {}
    if dataset is not None:
        count = len(dataset.inputs)
        evaluation = config["evaluation"]
        sizes = sorted({int(np.floor(count * value)) for value in evaluation["sample_fractions"]})
        partition = master_nested_splits(count, sizes, evaluation["outer_folds"], config["seed"])
        path = folder / "datasets" / "nested_partitions.json"
        if path.is_file() and not _same_partition(path, partition):
            raise ValueError("Archived nested partitions differ from the frozen study design")
        for split in partition["splits"]:
            test = split["test_idx"]
            arrays = dataset.inputs[test], dataset.responses[test], dataset.accepted_indices[test]
            for name in config["enabled_models"]:
                expected[("id", split["sample_size"], split["fold"], name)] = arrays
        final_models = {name: _retained_full_model(config, name, dataset.inputs, dataset.responses, folder)
                        for name in config["enabled_models"]}
        # Read OOD responses for recovery only after all frozen models exist.
        if all(final_models.values()):
            for regime in config["ood"]["regimes"]:
                inputs, _ = ood_design(config, regime)
                ood, _ = load_reusable_dataset(folder, regime, config, expected_inputs=inputs)
                ood_datasets[regime] = ood
                if ood is not None and len(ood.inputs):
                    arrays = ood.inputs, ood.responses, ood.accepted_indices
                    for name in config["enabled_models"]:
                        expected[(regime, count, -1, name)] = arrays
    for regime, settings in config["ood"]["regimes"].items():
        ood = ood_datasets.get(regime)
        datasets[regime] = {"status": "complete" if ood is not None else "incomplete",
                            "attempted": settings["candidate_count"], "accepted": len(ood.inputs) if ood is not None else None}
    recovery.scan(expected)
    inventory = {"run": str(folder), "manifest_status": document(folder / "manifest.json").get("status"),
                 "datasets": datasets, **recovery.summary(),
                 "full_models": {"complete": [name for name, saved in final_models.items() if saved],
                                 "remaining": [name for name in config["enabled_models"] if not final_models.get(name)]},
                 "reports_complete": _reports_complete(folder, any(value is not None and len(value.inputs)
                                                                    for value in ood_datasets.values()))}
    # Missing reference datasets cannot yet establish accepted evaluation rows.
    for regime in config["ood"]["regimes"]:
        if regime not in inventory["evaluations"]:
            empty = ood_datasets.get(regime) is not None and len(ood_datasets[regime].inputs) == 0
            inventory["evaluations"][regime] = {"expected": 0 if empty else len(config["enabled_models"]),
                                                "complete": 0, "remaining": 0 if empty else len(config["enabled_models"])}
    inventory["complete"] = (dataset is not None and all(final_models.values())
                             and all(value["status"] == "complete" for value in datasets.values())
                             and all(row["remaining"] == 0 for row in inventory["evaluations"].values())
                             and inventory["reports_complete"])
    return recovery, inventory


def resume_run(path, *, worker_overrides=None, inspect_only=False):
    """Continue in place from a path, using the run's frozen scientific settings."""
    folder = Path(path).expanduser().resolve()
    config = load_run_config(folder, worker_overrides)
    if inspect_only:
        _, inventory = _inspect_state(folder, config)
        return inventory
    with run_lock(folder), threadpool_limits(limits=1):
        config = load_run_config(folder, worker_overrides)
        recovery, inventory = _inspect_state(folder, config)
        if inventory["complete"] and inventory["manifest_status"] == "completed":
            print(f"All configured work is already complete: {folder}", flush=True)
            return folder
        print(f"Resume inventory: {json.dumps(inventory['evaluations'])}", flush=True)
        recovery.prepare()
        record_resume(folder, config, inventory)
        return _execute_study(config, _resume_folder=folder, _recovery=recovery)


def run(config: dict, *, reference: Path | None = None, reuse_run: Path | None = None) -> Path:
    with threadpool_limits(limits=1):
        return execute_study(config, reference=reference, reuse_run=reuse_run)
