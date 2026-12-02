"""Recover completed work from durable receipts and pre-receipt study runs."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
from uuid import uuid4
from zipfile import BadZipFile
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd

from .artifacts import file_hash, write_json
from .configuration import ROOT
from .parallel import configure_execution


LABEL_COLUMNS = ["regime", "sample_size", "fold", "model"]
# These files implement persistence/scheduling. Scientific computation remains
# bound to the original source and installed dependencies.
RECOVERY_FILES = {"main.py", "src/extended_icsor/workflow.py", "src/extended_icsor/artifacts.py",
                  "src/extended_icsor/data.py", "src/extended_icsor/resumption.py"}


def document(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read run record {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Run record must be an object: {path}")
    return value


def load_run_config(folder, worker_overrides=None):
    """Read frozen settings and reject incompatible scientific environments."""
    folder = Path(folder).expanduser().resolve()
    if not folder.is_dir():
        raise ValueError(f"The run folder does not exist: {folder}")
    config = document(folder / "configuration.json")
    manifest = document(folder / "manifest.json")
    initialized = folder / "_resume" / "initialized.json"
    if initialized.is_file():
        original = document(initialized).get("configuration_sha256")
        if original is not None and original != file_hash(folder / "configuration.json"):
            raise ValueError("Frozen configuration hash differs from the recovery contract")
    for name in ("profile", "generation", "ood", "evaluation", "learner", "models", "enabled_models",
                 "scientifically_eligible", "workbook", "timing", "seed"):
        if name not in config:
            raise ValueError(f"Frozen run configuration is missing {name!r}")
    for name in ("generation", "ood", "evaluation", "learner", "models", "timing"):
        if not isinstance(config[name], dict):
            raise ValueError(f"Frozen run configuration {name!r} must be an object")
    if not isinstance(config["workbook"], str) or not config["workbook"]:
        raise ValueError("Frozen run workbook must be a nonempty path")
    if manifest.get("profile") != config["profile"]:
        raise ValueError("Manifest profile differs from the frozen configuration")
    hashes = manifest.get("file_sha256")
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("Run manifest has no source/input hash contract")
    normalized_hashes = {relative.replace("\\", "/"): digest for relative, digest in hashes.items()}
    essential_hashes = {f"src/extended_icsor/{name}.py" for name in (
        "analysis", "baselines", "definitions", "learner", "model_config", "operating",
        "physical_audit", "physics", "plant", "regression", "reporting", "workbook")}
    workbook = (ROOT / config["workbook"]).resolve()
    if not workbook.is_relative_to(ROOT.resolve()):
        raise ValueError("Frozen workbook path resolves outside the scientific source tree")
    essential_hashes.update({"config/plant.json", workbook.relative_to(ROOT).as_posix()})
    if not config["evaluation"].get("optimize_hyperparameters", True):
        essential_hashes.add("config/reference_hyperparameters.json")
    missing_hashes = essential_hashes - normalized_hashes.keys()
    if missing_hashes:
        raise ValueError(f"Run manifest is missing essential scientific source/input hashes: {sorted(missing_hashes)}")
    for relative, expected in hashes.items():
        relative = relative.replace("\\", "/")
        if relative in RECOVERY_FILES:
            continue
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT.resolve()):
            raise ValueError(f"Invalid source hash path: {relative}")
        if not path.is_file() or file_hash(path) != expected:
            raise ValueError(f"Scientific source/input hash differs: {relative}. Resume with the original scientific environment.")
    dependencies = manifest.get("dependencies")
    essential_dependencies = {"numpy", "scipy", "pandas", "scikit-learn", "osqp", "optuna",
                              "xgboost", "lightgbm", "catboost", "torch", "pytorch-tabnet",
                              "matplotlib", "openpyxl"}
    if not isinstance(dependencies, dict):
        raise ValueError("Run manifest has no dependency version contract")
    missing_dependencies = essential_dependencies - dependencies.keys()
    if missing_dependencies:
        raise ValueError(f"Run manifest is missing essential dependency versions: {sorted(missing_dependencies)}")
    for name, expected in dependencies.items():
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError as error:
            raise ValueError(f"Required run dependency is unavailable: {name}") from error
        if installed != expected:
            raise ValueError(f"Dependency version differs: {name} ({installed}; run used {expected})")
    if worker_overrides:
        allowed = {"workers", "fold_workers", "model_workers", "inner_workers", "projection_workers", "output_workers"}
        if set(worker_overrides) - allowed:
            raise ValueError("Resume overrides may contain only worker resource settings")
        configure_execution(config, worker_overrides)
    return config


@contextmanager
def run_lock(folder):
    """An OS lock is automatically released even after abrupt termination."""
    path = Path(folder) / ".run.lock"
    with path.open("a+b") as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        locked = False
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except OSError as error:
            raise RuntimeError(f"Another process is already executing this run: {folder}") from error
        try:
            yield
        finally:
            if locked:
                stream.seek(0)
                if os.name == "nt":
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def atomic_dump(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        joblib.dump(value, temporary, compress=3)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def label_key(row):
    return (str(row["regime"]), int(row["sample_size"]), int(row["fold"]), str(row["model"]))


def file_label(key):
    return "_".join(map(str, key))


def read_table(path):
    try:
        return pd.read_csv(path) if path.is_file() else pd.DataFrame()
    except (pd.errors.EmptyDataError, pd.errors.ParserError, ValueError):
        return pd.DataFrame()


def valid_timing(path, config, row_count):
    try:
        measured = document(path)
        timing = config["timing"]
        if any(measured.get(name) != timing[name] for name in ("batch_size", "warmup_runs", "measured_runs")):
            return None
        samples = np.asarray(measured["batch_seconds"], dtype=float)
        if samples.shape != (timing["measured_runs"],) or not np.isfinite(samples).all() or (samples < 0).any():
            return None
        if measured.get("unique_source_rows") != min(row_count, timing["batch_size"]):
            return None
        median = float(np.median(samples))
        if not np.isclose(measured["median_batch_seconds"], median) or not np.isclose(
                measured["median_ms_per_sample"], median * 1000 / timing["batch_size"]):
            return None
        return measured
    except (OSError, ValueError, KeyError, TypeError):
        return None


def validate_prediction(folder, key, expected):
    """A filename alone never establishes completion."""
    try:
        with np.load(folder / "predictions" / f"{file_label(key)}.npz", allow_pickle=False) as saved:
            X, Y, ids = expected
            for name, values in (("inputs", X), ("targets", Y), ("row_ids", ids)):
                if not np.array_equal(saved[name], values):
                    return None
            raw, projected = saved["raw"], saved["projected"]
            if raw.shape != Y.shape or not np.isfinite(raw).all() or projected.shape != Y.shape:
                return None
            mask = np.isfinite(projected).all(axis=1)
            if not np.array_equal(saved["projection_accepted"], mask):
                return None
            if not np.isnan(projected[~mask]).all():
                return None
            scales = saved["training_scales"]
            if scales.shape != (Y.shape[1],) or not np.isfinite(scales).all() or (scales <= 0).any():
                return None
        diagnostics = read_table(folder / "tables" / f"projection_{file_label(key)}.csv")
        if len(diagnostics) != len(ids) or not np.array_equal(diagnostics.get("row_id"), ids):
            return None
        if any(column not in diagnostics for column in LABEL_COLUMNS):
            return None
        if any(label_key(row) != key for row in diagnostics[LABEL_COLUMNS].to_dict("records")):
            return None
        if ("accepted" not in diagnostics or not pd.api.types.is_bool_dtype(diagnostics["accepted"])
                or not np.array_equal(diagnostics["accepted"].to_numpy(), mask)):
            return None
        return int(mask.sum())
    except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile):
        return None


class RunRecovery:
    """Import legacy tables once, then use independently committed task receipts."""

    def __init__(self, folder, config, table_fields):
        self.folder, self.config = Path(folder), config
        self.table_fields = table_fields
        self.directory = self.folder / "_resume"
        self.legacy = self.directory / "legacy_tables"
        self.source_tables = self.legacy if (self.directory / "initialized.json").is_file() else self.folder / "tables"
        self.completed, self.checkpoints, self.incomplete_reasons = set(), {}, {}
        self.expected = {}
        self.selection_rows = []

    def prepare(self, *, fresh=False):
        if (self.directory / "initialized.json").is_file():
            return
        self.legacy.mkdir(parents=True, exist_ok=True)
        if not fresh:
            for _, name in self.table_fields:
                path = self.folder / "tables" / f"{name}.csv"
                if path.is_file():
                    temporary = self.legacy / f".{name}.tmp"
                    shutil.copyfile(path, temporary)
                    os.replace(temporary, self.legacy / path.name)
        configuration = self.folder / "configuration.json"
        write_json(self.directory / "initialized.json", {
            "schema_version": 1, "legacy_import": not fresh,
            "configuration_sha256": file_hash(configuration) if configuration.is_file() else None})
        self.source_tables = self.legacy

    def scan(self, expected):
        from .learner import FEATURE_NAMES, RESPONSE_NAMES
        from .workflow import ood_design

        self.expected = expected
        self.completed, self.checkpoints, self.incomplete_reasons = set(), {}, {}
        self.selection_rows = []
        aggregate = {"nmse", "nrmse", "nmae", "macro_r2"}
        component = {"component", "component_index", "MSE", "RMSE", "MAE", "bias",
                     "nMSE", "nRMSE", "nMAE", "R2", "training_SD"}
        displacement = {f"displacement_{stat}_standardized_l2" for stat in ("mean", "median", "max")}
        physical = {f"{name}_{stat}" for name in ("mass_conservation", "network_inequality", "nonnegativity")
                    for stat in ("mean", "median", "max", "violation_rate")}
        physical |= displacement | {f"negative_{stat}_standardized_l1" for stat in ("mean", "median", "max")}
        physical.add("closure_max_scaled_residual")
        audit = {f"{name}_violation_{stat}" for name in ("mass_conservation", "network_inequality", "nonnegativity")
                 for stat in ("max", "count")}
        audit |= {"row_id", "method", "negative_standardized_l1", "closure_scaled_residual"}
        time_columns = {"fit_seconds", "common_context_seconds", "batch_size", "unique_source_rows", "warmup_runs",
                        "measured_runs", "median_batch_seconds", "median_ms_per_sample"}
        schemas = {
            "metrics": aggregate | {"prediction", "scored_rows", "eligible_rows"},
            "physics": physical | {"prediction", "scored_rows"},
            "components": component | {"prediction"},
            "blocks": aggregate | {"prediction", "location"},
            "composites": component | {"prediction", "location"},
            "physics_details": audit | {"prediction"},
            "effects": displacement | {"paired_rows", "delta_nrmse"},
            "timings": time_columns | {"prediction"},
            "failures": {"scored_candidates", "projected_accepted", "projection_failed"},
            "training_gaps": {"training_nrmse", "validation_nrmse", "gap_nrmse"},
            "ood_strata": aggregate | {"prediction", "stratum", "scored_rows", "eligible_rows"},
        }
        identities = {
            "metrics": ("prediction",), "physics": ("prediction",),
            "components": ("prediction", "component", "component_index"),
            "blocks": ("prediction", "location"),
            "composites": ("prediction", "location", "component", "component_index"),
            "physics_details": ("prediction", "row_id"), "timings": ("prediction",),
            "ood_strata": ("prediction", "stratum"),
            "effects": (), "failures": (), "training_gaps": (),
        }
        text_columns = {"prediction", "component", "location", "method", "stratum"}
        locations = ("mixer", *(f"reactor_{index}" for index in range(1, 6)), "overflow", "underflow")
        specifications, timing_records, stratum_counts = {}, {}, {}
        designs = {}
        for key, arrays in expected.items():
            row_count, outputs = arrays[1].shape
            accepted = validate_prediction(self.folder, key, arrays)
            if accepted is None:
                continue
            try:
                with np.load(self.folder / "predictions" / f"{file_label(key)}.npz", allow_pickle=False) as saved:
                    accepted_ids = saved["row_ids"][saved["projection_accepted"]]
                kinds = ("raw", "projected") if accepted else ("raw",)
                specs = {
                    "metrics": {(kind,) for kind in kinds}, "physics": {(kind,) for kind in kinds},
                    "components": {(kind, name, index) for kind in kinds for index, name in enumerate(RESPONSE_NAMES[:outputs])},
                    "blocks": {(kind, location) for kind in kinds for location in locations},
                    "composites": {(kind, location, name, index) for kind in kinds for location in locations
                                   for index, name in enumerate(("COD", "TN", "TP", "TSS"))},
                    "physics_details": {("raw", row_id) for row_id in arrays[2]} |
                                       {("projected", row_id) for row_id in accepted_ids},
                    "effects": {()} if accepted else set(), "timings": {(kind,) for kind in ("raw", "projection", "end_to_end")},
                    "failures": {()}, "training_gaps": {()}, "ood_strata": set(),
                }
                if outputs != len(RESPONSE_NAMES):
                    continue
                if key[0] != "id":
                    if key[0] not in designs:
                        _, design = ood_design(self.config, key[0])
                        designs[key[0]] = design.set_index("candidate_index")
                    annotations = designs[key[0]].loc[arrays[2]]
                    masks = {f"{number}_coordinate": annotations.perturbed_feature_count.to_numpy() == number
                             for number in (1, 2)}
                    for feature in self.config["ood"]["feature_indices"]:
                        masks[f"feature_{FEATURE_NAMES[feature]}"] = np.asarray([
                            str(feature) in str(value).split(";") for value in annotations.perturbed_feature_indices])
                    projected_mask = np.isin(arrays[2], accepted_ids)
                    stratum_counts[key] = {}
                    for kind in kinds:
                        for name, mask in masks.items():
                            scored = int((mask & projected_mask).sum()) if kind == "projected" else int(mask.sum())
                            if scored:
                                specs["ood_strata"].add((kind, name))
                                stratum_counts[key][kind, name] = (scored, int(mask.sum()))
                timing_records[key] = {
                    kind: valid_timing(self.folder / "tables" / f"timing_{file_label(key)}_{kind}.json",
                                       self.config, row_count) for kind in ("raw", "projection", "end_to_end")}
                if any(value is None for value in timing_records[key].values()):
                    continue
                specifications[key] = (specs, row_count, accepted)
            except (OSError, ValueError, KeyError, TypeError, IndexError, EOFError):
                continue

        def collect(field, frame, seen, invalid):
            required = schemas[field] | set(LABEL_COLUMNS)
            if not required <= set(frame.columns):
                raise ValueError(f"Missing {field} record columns")
            for labels, group in frame.groupby(LABEL_COLUMNS, dropna=False, sort=False):
                if any(pd.isna(value) for value in labels):
                    continue
                key = (str(labels[0]), int(labels[1]), int(labels[2]), str(labels[3]))
                if key not in specifications:
                    continue
                if labels[1] != key[1] or labels[2] != key[2]:
                    invalid.add(key)
                    continue
                try:
                    # Only R2 is legitimately undefined for constant scored outputs.
                    # Missing final CSV fields must not masquerade as completed rows.
                    numeric_columns = schemas[field] - text_columns
                    for name in numeric_columns:
                        numeric = pd.to_numeric(group[name], errors="raise")
                        if name not in {"R2", "macro_r2"} and numeric.isna().any():
                            raise ValueError(f"Missing {field}.{name}")
                    if any(group[name].isna().any() for name in schemas[field] & text_columns):
                        raise ValueError("Missing record identity")
                    row_identities = list(group[list(identities[field])].itertuples(index=False, name=None)) if identities[field] else [()] * len(group)
                    current = seen.setdefault(key, set())
                    unique = set(row_identities)
                    if len(unique) != len(row_identities) or current & unique:
                        raise ValueError("Duplicate record identity")
                    if not unique <= specifications[key][0][field]:
                        raise ValueError("Unexpected record identity")
                    _, row_count, accepted = specifications[key]
                    if field in {"metrics", "physics"}:
                        wanted = np.where(group.prediction == "raw", row_count, accepted)
                        if not np.array_equal(group.scored_rows.to_numpy(), wanted):
                            raise ValueError("Incorrect scored row count")
                        if field == "metrics" and not (group.eligible_rows == row_count).all():
                            raise ValueError("Incorrect eligible row count")
                    elif field == "physics_details":
                        if not (group.method == group.prediction).all():
                            raise ValueError("Audit method differs from prediction path")
                    elif field == "failures":
                        row = group.iloc[0]
                        if (row.scored_candidates, row.projected_accepted, row.projection_failed) != (row_count, accepted, row_count - accepted):
                            raise ValueError("Incomplete failure accounting")
                    elif field == "effects" and not (group.paired_rows == accepted).all():
                        raise ValueError("Incorrect projected pair count")
                    elif field == "timings":
                        for row in group.to_dict("records"):
                            measured = timing_records[key][row["prediction"]]
                            for name in time_columns - {"fit_seconds", "common_context_seconds"}:
                                equal = (np.isclose(row[name], measured[name]) if name.startswith("median_")
                                         else row[name] == measured[name])
                                if not equal:
                                    raise ValueError("Timing record differs from measured path")
                    elif field == "ood_strata":
                        for row in group.to_dict("records"):
                            if (row["scored_rows"], row["eligible_rows"]) != stratum_counts[key][row["prediction"], row["stratum"]]:
                                raise ValueError("Incomplete OOD stratum scoring")
                    current.update(unique)
                except (ValueError, KeyError, TypeError):
                    invalid.add(key)

        seen = {field: {} for field in schemas}
        invalid = {field: set() for field in schemas}
        for field, name in self.table_fields:
            path = self.source_tables / f"{name}.csv"
            if field == "selections":
                rows = read_table(path)
                if not rows.empty:
                    self.selection_rows = rows.to_dict("records")
                continue
            if not path.is_file():
                continue
            try:
                with path.open("rb") as stream:
                    stream.seek(0, 2)
                    if stream.tell():
                        stream.seek(-1, 2)
                        if stream.read(1) != b"\n":
                            raise ValueError("Unterminated aggregate CSV record")
                for frame in pd.read_csv(path, chunksize=50000, low_memory=False):
                    collect(field, frame, seen[field], invalid[field])
            except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError, ValueError, TypeError, OverflowError):
                # A torn aggregate table is never trusted. Durable receipts can
                # still recover its tasks independently below.
                seen[field] = {}
                invalid[field] = {key for key, (specs, _, _) in specifications.items() if specs[field]}
        for key in expected:
            valid = key in specifications and all(
                key not in invalid[field] and seen[field].get(key, set()) == wanted
                for field, wanted in specifications[key][0].items())
            if valid:
                self.completed.add(key)
            else:
                self.incomplete_reasons[file_label(key)] = "Missing or incomplete predictions, audits, records, or timing paths"
        receipt_directory = self.directory / "evaluations"
        for path in sorted(receipt_directory.glob("*.json")):
            try:
                receipt = document(path)
                key = tuple(receipt["key"])
                if key not in specifications or receipt.get("schema_version") != 1:
                    continue
                files = receipt["file_sha256"]
                checkpoint = receipt_directory / f"{file_label(key)}.joblib"
                required_files = {checkpoint.resolve(),
                                  (self.folder / "predictions" / f"{file_label(key)}.npz").resolve(),
                                  (self.folder / "tables" / f"projection_{file_label(key)}.csv").resolve(),
                                  *((self.folder / "tables" / f"timing_{file_label(key)}_{kind}.json").resolve()
                                    for kind in ("raw", "projection", "end_to_end"))}
                if not isinstance(files, dict) or not required_files <= {self._safe_file(relative) for relative in files}:
                    continue
                if any(not self._safe_file(relative).is_file() or file_hash(self._safe_file(relative)) != digest
                                    for relative, digest in files.items()):
                    continue
                try:
                    retained = joblib.load(checkpoint)
                except Exception:
                    # An authenticated but unreadable checkpoint still needs regeneration.
                    continue
                if not isinstance(retained, dict):
                    continue
                valid = True
                for field, wanted in specifications[key][0].items():
                    rows = retained.get(field)
                    if not isinstance(rows, list) or any(not isinstance(row, dict) or label_key(row) != key for row in rows):
                        valid = False
                        break
                    checkpoint_seen, checkpoint_invalid = {}, set()
                    if rows:
                        collect(field, pd.DataFrame(rows), checkpoint_seen, checkpoint_invalid)
                    if key in checkpoint_invalid or checkpoint_seen.get(key, set()) != wanted:
                        valid = False
                        break
                if not valid:
                    continue
                self.checkpoints[key] = checkpoint
                self.completed.add(key)
                self.incomplete_reasons.pop(file_label(key), None)
            except (OSError, ValueError, KeyError, TypeError):
                continue
        largest_id = max((key[1] for key in expected if key[0] == "id"), default=None)
        for key in tuple(self.completed):
            if key[0] != "id" or key[1] != largest_id or key[2] < 0 or key[3] == "extended_icsor":
                continue
            study, model = f"outer_{key[2]}", key[3]
            selected = [row for row in self.selection_rows if row.get("study") == study and row.get("model") == model]
            valid_selection = len(selected) == 1 and self.selection_row_valid(selected[0])
            checkpoint = self.directory / "selections" / f"{study}_{model}.joblib"
            if not valid_selection and self.selection_valid(study, model) and checkpoint.is_file():
                try:
                    retained = joblib.load(checkpoint)
                    rows = [row for row in retained["selections"] if isinstance(row, dict)
                            and row.get("study") == study and row.get("model") == model]
                    trials = json.loads((self.folder / "tables" / f"search_{study}_{model}.json").read_text(encoding="utf-8"))
                    parameters = document(self.folder / "tables" / f"parameters_{study}_{model}.json")
                    valid_selection = (isinstance(retained.get("signature"), str) and bool(retained["signature"])
                                       and isinstance(retained.get("selections"), list) and len(rows) == 1
                                       and self.selection_row_valid(rows[0])
                                       and retained.get("params") == json.loads(rows[0]["best_parameters_json"])
                                       and retained.get("trials") == trials
                                       and np.isclose(retained["search_seconds"], rows[0]["search_seconds"])
                                       and retained.get("parameter_source") == parameters["parameter_source"]
                                       and ((pd.isna(retained["score"]) and pd.isna(rows[0]["best_nmse"]))
                                            or np.isclose(retained["score"], rows[0]["best_nmse"])))
                except Exception:
                    valid_selection = False
            if not valid_selection:
                self.completed.discard(key)
                self.checkpoints.pop(key, None)
                self.incomplete_reasons[file_label(key)] = "Missing or incomplete frozen largest-partition model selection"
        for key in self.completed:
            self.incomplete_reasons.pop(file_label(key), None)
        return self.completed

    def _safe_file(self, relative):
        path = (self.folder / str(relative).replace("\\", "/")).resolve()
        if not path.is_relative_to(self.folder.resolve()):
            raise ValueError("Invalid checkpoint artifact path")
        return path

    def restore(self, records):
        legacy_keys = self.completed - self.checkpoints.keys()
        for field, name in self.table_fields:
            if field == "selections":
                continue
            path = self.source_tables / f"{name}.csv"
            if not path.is_file():
                continue
            try:
                for frame in pd.read_csv(path, chunksize=50000, low_memory=False):
                    if not set(LABEL_COLUMNS) <= set(frame.columns):
                        continue
                    keep = [False if any(pd.isna(value) for value in values) else
                            (str(values[0]), int(values[1]), int(values[2]), str(values[3])) in legacy_keys
                            for values in frame[LABEL_COLUMNS].itertuples(index=False, name=None)]
                    getattr(records, field).extend(frame.loc[keep].to_dict("records"))
            except (pd.errors.EmptyDataError, pd.errors.ParserError, ValueError):
                continue
        for path in self.checkpoints.values():
            retained = joblib.load(path)
            for field in records.RECORD_FIELDS:
                if field != "selections":
                    getattr(records, field).extend(retained.get(field, []))
        # Selections are independent of evaluation/latency completion.
        selections = {}
        groups = {}
        for row in self.selection_rows:
            study, name = row.get("study"), row.get("model")
            groups.setdefault((study, name), []).append(row)
        for key, rows in groups.items():
            if len(rows) == 1 and self.selection_row_valid(rows[0]):
                selections[key] = rows[0]
        for path in (self.directory / "selections").glob("*.joblib"):
            try:
                retained = joblib.load(path)
                for row in retained["selections"]:
                    if self.selection_row_valid(row):
                        selections[(row["study"], row["model"])] = row
            except Exception:
                continue
        records.selections.extend(selections.values())

    def selection_valid(self, study, name):
        """Verify a complete search/reference parameter contract, including failed trials."""
        try:
            params = document(self.folder / "tables" / f"parameters_{study}_{name}.json")
            trials = json.loads((self.folder / "tables" / f"search_{study}_{name}.json").read_text(encoding="utf-8"))
            enabled = self.config["evaluation"].get("optimize_hyperparameters", True)
            mode = "optuna" if enabled else "reference_parameters"
            if (params.get("selection_mode") != mode or params.get("selection_performed") is not enabled
                    or not isinstance(params.get("effective_parameters"), dict)
                    or not isinstance(params.get("parameter_source"), str) or not params["parameter_source"]
                    or not isinstance(trials, list)
                    or len(trials) != (self.config["evaluation"]["n_trials"] if enabled else 0)):
                return False
            numbers, completed = set(), 0
            for trial in trials:
                if not isinstance(trial, dict) or not {"trial", "state", "value", "params", "seconds"} <= set(trial):
                    return False
                number = trial["trial"]
                if (isinstance(number, bool) or not isinstance(number, int) or number in numbers
                        or number not in range(len(trials)) or not isinstance(trial["params"], dict)
                        or trial["state"] not in {"COMPLETE", "FAIL", "PRUNED"}):
                    return False
                numbers.add(number)
                seconds = trial["seconds"]
                if seconds is not None and (isinstance(seconds, bool) or not np.isfinite(seconds) or seconds < 0):
                    return False
                if trial["state"] == "COMPLETE":
                    if isinstance(trial["value"], bool) or not np.isfinite(trial["value"]):
                        return False
                    completed += 1
            return not enabled or completed > 0
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def selection_row_valid(self, row):
        """Check a legacy or durable selection row against its parameter/search artifacts."""
        try:
            required = {"study", "model", "search_seconds", "best_nmse", "best_parameters_json", "selection_mode",
                        "selection_performed", "trial_count", "parameter_source", "effective_parameters_json"}
            if not isinstance(row, dict) or not required <= set(row):
                return False
            study, name = row["study"], row["model"]
            if not self.selection_valid(study, name):
                return False
            params = document(self.folder / "tables" / f"parameters_{study}_{name}.json")
            trials = json.loads((self.folder / "tables" / f"search_{study}_{name}.json").read_text(encoding="utf-8"))
            best, effective = json.loads(row["best_parameters_json"]), json.loads(row["effective_parameters_json"])
            seconds, score = row["search_seconds"], row["best_nmse"]
            if (not isinstance(best, dict) or not isinstance(effective, dict) or effective != params["effective_parameters"]
                    or row["selection_mode"] != params["selection_mode"]
                    or not isinstance(row["selection_performed"], (bool, np.bool_))
                    or bool(row["selection_performed"]) != params["selection_performed"]
                    or isinstance(row["trial_count"], bool) or row["trial_count"] != len(trials)
                    or row["parameter_source"] != params["parameter_source"]
                    or isinstance(seconds, bool) or not np.isfinite(seconds) or seconds < 0):
                return False
            if not params["selection_performed"]:
                return bool(pd.isna(score)) and best == effective
            if isinstance(score, bool) or not np.isfinite(score):
                return False
            completed = [trial for trial in trials if trial["state"] == "COMPLETE"]
            minimum = min(trial["value"] for trial in completed)
            return bool(np.isclose(score, minimum)) and any(
                trial["params"] == best and np.isclose(trial["value"], minimum) for trial in completed)
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def commit(self, task, local_records):
        key = (task.regime, task.sample_size, task.fold, task.name)
        directory = self.directory / "evaluations"
        retained_path = directory / f"{file_label(key)}.joblib"
        retained = {field: deepcopy(getattr(local_records, field)) for field in local_records.RECORD_FIELDS}
        atomic_dump(retained, retained_path)
        artifacts = [retained_path, self.folder / "predictions" / f"{file_label(key)}.npz",
                     self.folder / "tables" / f"projection_{file_label(key)}.csv",
                     *(self.folder / "tables" / f"timing_{file_label(key)}_{kind}.json"
                       for kind in ("raw", "projection", "end_to_end"))]
        write_json(directory / f"{file_label(key)}.json", {
            "schema_version": 1, "key": key,
            "file_sha256": {path.relative_to(self.folder).as_posix(): file_hash(path) for path in artifacts}})
        self.completed.add(key)

    def summary(self):
        counts = {}
        for key in self.expected:
            regime = key[0]
            row = counts.setdefault(regime, {"expected": 0, "complete": 0, "remaining": 0})
            row["expected"] += 1
            row["complete" if key in self.completed else "remaining"] += 1
        return {"evaluations": counts, "incomplete_evaluations": self.incomplete_reasons}


def record_resume(folder, config, inventory):
    manifest = document(folder / "manifest.json")
    manifest.setdefault("resume_history", []).append({
        "resumed": datetime.now(ZoneInfo("Asia/Manila")).isoformat(), "execution": config.get("execution", {}),
        "inventory": inventory,
        "recovery_source_sha256": {name: file_hash(ROOT / name) for name in sorted(RECOVERY_FILES) if (ROOT / name).is_file()}})
    manifest.update(status="running", scientifically_eligible=False)
    for key in ("finished", "error", "error_type"):
        manifest.pop(key, None)
    write_json(Path(folder) / "manifest.json", manifest)
