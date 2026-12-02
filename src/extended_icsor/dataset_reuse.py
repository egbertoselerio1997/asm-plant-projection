"""Read-only validation of completed mechanistic datasets from earlier runs.

A reusable dataset is independent of a run's training status.  In particular,
an interrupted full benchmark can retain a complete, scientifically eligible
reference dataset even though its final run manifest reports failure.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pandas as pd

from .artifacts import file_hash
from .data import Dataset, input_bounds, load_dataset
from .definitions import N_COMPONENTS, N_STAGES, WORKBOOK_MODEL
from .model_config import PLANT_CONFIG_PATH, PLANT_PARAMETERS
from .physical_audit import reduce_mechanistic_responses


class DatasetReuseError(ValueError):
    """An existing cached dataset cannot safely serve the requested study."""


def _document(path: Path) -> dict:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise DatasetReuseError(f"Cannot read dataset reuse record {path}: {error}") from error
    if not isinstance(document, dict):
        raise DatasetReuseError(f"Dataset reuse record must be a JSON object: {path}")
    return document


def _fail(directory: Path, message: str) -> None:
    raise DatasetReuseError(f"Cannot reuse {directory}: {message}")


def _generation_contract(config: dict) -> dict:
    settings = config.get("generation", config)
    generation = deepcopy(PLANT_PARAMETERS["mechanistic_generation"])
    generation.update(settings.get("mechanistic_generation", config.get("mechanistic_generation", {})))
    geometry = deepcopy(PLANT_PARAMETERS["clarifier"])
    geometry.update(settings.get("clarifier", config.get("clarifier", {})))
    lower, upper = input_bounds(config)
    return {"mechanistic_generation": generation, "clarifier": geometry,
            "lower": lower.tolist(), "upper": upper.tolist()}


def _validate_source_contract(run: Path, directory: Path, regime: str, config: dict) -> tuple[dict, dict]:
    source = _document(run / "configuration.json")
    manifest = _document(run / "manifest.json")
    if config.get("scientifically_eligible", False):
        # finish_run marks failed runs ineligible; the frozen original study
        # configuration, rather than that final flag, establishes data intent.
        if (source.get("scientifically_eligible") is not True
                or source.get("profile") != "full" or manifest.get("profile") != "full"):
            _fail(directory, "a scientific full study requires a full scientific source configuration")
        status_labels = (source.get("data_status", ""), manifest.get("data_status", ""),
                         source.get("profile", ""), manifest.get("profile", ""))
        if any(any(token in str(label).lower() for token in ("dummy", "synthetic", "preview", "smoke"))
               for label in status_labels):
            _fail(directory, "illustrative, synthetic, preview or smoke data cannot enter a scientific full study")
    recorded_hashes = manifest.get("file_sha256", {})
    if not isinstance(recorded_hashes, dict):
        _fail(directory, "source manifest has no valid physical-contract hash record")
    normalized_hashes = {str(key).replace("\\", "/"): value for key, value in recorded_hashes.items()}
    if normalized_hashes.get("config/plant.json") != file_hash(PLANT_CONFIG_PATH):
        _fail(directory, "source config/plant.json hash differs from the current physical contract")
    if _generation_contract(source) != _generation_contract(config):
        _fail(directory, "design bounds, mechanistic solver settings or clarifier parameters differ")
    if regime == "id":
        for key in ("candidate_count", "seed"):
            if source["generation"].get(key) != config["generation"].get(key):
                _fail(directory, f"in-distribution generation {key} differs")
    else:
        try:
            source_regime, requested_regime = source["ood"]["regimes"][regime], config["ood"]["regimes"][regime]
            source_ood, requested_ood = source["ood"], config["ood"]
        except KeyError as error:
            _fail(directory, f"source or requested configuration has no OOD regime {regime!r}: {error}")
        for key in ("candidate_count", "seed", "exceedance"):
            if source_regime.get(key) != requested_regime.get(key):
                _fail(directory, f"OOD regime {regime!r} {key} differs")
        for key in ("feature_indices", "one_feature_probability"):
            if source_ood.get(key) != requested_ood.get(key):
                _fail(directory, f"OOD design {key} differs")
    return source, manifest


def _numeric_matrix(directory: Path, name: str, value: np.ndarray, shape: tuple[int, int],
                    *, require_finite: bool = True) -> None:
    if value.shape != shape or value.dtype.kind not in "fiu":
        _fail(directory, f"{name} must be a numeric array of shape {shape}; found {value.shape}")
    if require_finite and not np.isfinite(value).all():
        _fail(directory, f"{name} contains nonfinite values")


def _validate_dataset(directory: Path, dataset: Dataset, config: dict, regime: str,
                      expected_inputs: np.ndarray | None) -> None:
    settings = config["generation"] if regime == "id" else config["ood"]["regimes"][regime]
    candidate_count = int(settings["candidate_count"])
    accepted_count = len(dataset.inputs)
    layer_count = int(PLANT_PARAMETERS["clarifier"]["layer_count"])
    input_size = len(PLANT_PARAMETERS["control_lower"]) + N_COMPONENTS
    shared_size = (N_STAGES + 3) * N_COMPONENTS
    full_size, state_size = shared_size + layer_count, N_STAGES * N_COMPONENTS + layer_count
    for name, shape in {
        "candidate_inputs": (candidate_count, input_size), "inputs": (accepted_count, input_size),
        "responses": (accepted_count, shared_size + 1),
        "full_responses": (accepted_count, full_size),
        "states_start_1": (accepted_count, state_size), "states_start_2": (accepted_count, state_size),
    }.items():
        _numeric_matrix(directory, name, getattr(dataset, name), shape)
    if expected_inputs is not None:
        expected = np.asarray(expected_inputs, dtype=float)
        if expected.shape != dataset.candidate_inputs.shape or not np.array_equal(expected, dataset.candidate_inputs):
            _fail(directory, "cached candidate inputs differ from the requested deterministic design")
    indices = dataset.accepted_indices
    if (indices.ndim != 1 or indices.dtype.kind not in "iu" or len(indices) != accepted_count
            or np.any(indices < 0) or np.any(indices >= candidate_count)
            or len(np.unique(indices)) != accepted_count):
        _fail(directory, "accepted_indices must be unique integer candidate indices matching the accepted rows")
    attempts = dataset.attempts
    if len(attempts) != candidate_count or not {"candidate_index", "accepted"}.issubset(attempts.columns):
        _fail(directory, "attempts.csv must contain exactly one complete acceptance record per candidate")
    ledger_indices = attempts["candidate_index"].to_numpy()
    if ledger_indices.dtype.kind not in "iu" or not np.array_equal(np.sort(ledger_indices), np.arange(candidate_count)):
        _fail(directory, "attempts.csv candidate indices are incomplete, duplicated or noninteger")
    if not pd.api.types.is_bool_dtype(attempts["accepted"]) or attempts["accepted"].isna().any():
        _fail(directory, "attempts.csv accepted flags must be true/false booleans")
    attempts = attempts.sort_values("candidate_index").reset_index(drop=True)
    expected_indices = np.flatnonzero(attempts["accepted"].to_numpy())
    if not np.array_equal(indices, expected_indices):
        _fail(directory, "accepted_indices disagree with the complete acceptance ledger")
    dataset.attempts = attempts
    if not np.array_equal(dataset.inputs, dataset.candidate_inputs[indices]):
        _fail(directory, "accepted inputs do not match their candidate-index mapping")
    reduced = reduce_mechanistic_responses(
        dataset.full_responses, layer_count,
        layer_volumes_m3=np.full(layer_count, float(PLANT_PARAMETERS["clarifier"]["layer_volume"])),
    )
    if not np.array_equal(reduced, dataset.responses):
        _fail(directory, "reduced responses differ from the physical full-response mapping")
    # Generation retains reactor concentrations and layer TSS verbatim in the
    # first converged start and its full target. Detect mixing of checkpoints.
    reactor_size = N_STAGES * N_COMPONENTS
    if (not np.array_equal(dataset.states_start_1[:, :reactor_size],
                           dataset.full_responses[:, N_COMPONENTS:N_COMPONENTS + reactor_size])
            or not np.array_equal(dataset.states_start_1[:, reactor_size:], dataset.full_responses[:, shared_size:])):
        _fail(directory, "first-start states disagree with the retained full responses")
    for name, accepted_values, columns in (
        ("candidate_full_responses", dataset.full_responses, full_size),
        ("candidate_states_start_1", dataset.states_start_1, state_size),
        ("candidate_states_start_2", dataset.states_start_2, state_size),
    ):
        values = getattr(dataset, name)
        if values is not None:
            _numeric_matrix(directory, name, values, (candidate_count, columns), require_finite=False)
            if not np.array_equal(values[indices], accepted_values):
                _fail(directory, f"{name} accepted rows disagree with the retained arrays")
    audit = dataset.workbook_audit
    if (not isinstance(audit, dict) or audit.get("passed") is not True
            or audit.get("sha256") != WORKBOOK_MODEL.audit["sha256"]):
        _fail(directory, "workbook audit did not pass or belongs to a different ASM2d-TSN workbook")
    jsonl = directory / "attempts.jsonl"
    if jsonl.is_file():
        try:
            records = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
            records.sort(key=lambda row: row["candidate_index"])
            valid = (len(records) == candidate_count
                     and all(type(row["candidate_index"]) is int and row["candidate_index"] == index
                             and type(row["accepted"]) is bool and row["accepted"] == bool(attempts.iloc[index]["accepted"])
                             for index, row in enumerate(records)))
        except (OSError, ValueError, KeyError, TypeError) as error:
            _fail(directory, f"attempts.jsonl is unreadable or malformed: {error}")
        if not valid:
            _fail(directory, "attempts.jsonl disagrees with the complete CSV acceptance ledger")


def load_reusable_dataset(run_dir: str | Path, regime: str, config: dict,
                          expected_inputs: np.ndarray | None = None) -> tuple[Dataset | None, dict]:
    """Load a complete compatible cache, or return ``None`` when NPZ is absent.

    Incompatible or incomplete *present* NPZ artifacts raise an explicit error
    instead of silently regenerating an expensive reference. Only generation
    and physical contracts are compared; models, trial budgets, workers and
    Optuna/reference selection can differ. This function never writes to the
    source run. The caller records provenance and archives the validated cache
    in its fresh run.
    """
    run = Path(run_dir).expanduser().resolve()
    if not regime or Path(regime).name != regime or regime in {".", ".."}:
        raise DatasetReuseError("Dataset regime must be a single directory name")
    directory = (run / "datasets" / regime).resolve()
    if not directory.is_relative_to(run):
        raise DatasetReuseError("Dataset directory resolves outside the referenced run")
    provenance = {"reused": False, "source_run": str(run), "source_dataset": str(directory),
                  "regime": regime, "generation_skipped": False}
    if not (directory / "dataset.npz").is_file():
        return None, {**provenance, "reason": "dataset.npz absent; generate this regime normally"}
    try:
        source, manifest = _validate_source_contract(run, directory, regime, config)
        dataset = load_dataset(directory)
        _validate_dataset(directory, dataset, config, regime, expected_inputs)
        files = [run / "manifest.json", run / "configuration.json", directory / "dataset.npz",
                 directory / "attempts.csv", directory / "workbook_audit.json"]
        if (directory / "attempts.jsonl").is_file():
            files.append(directory / "attempts.jsonl")
        hashes = {str(path.relative_to(run)).replace("\\", "/"): file_hash(path) for path in files}
    except DatasetReuseError:
        raise
    except (OSError, ValueError, KeyError, TypeError, IndexError, BadZipFile) as error:
        _fail(directory, f"missing or corrupt dataset artifacts: {type(error).__name__}: {error}")
    provenance.update(reused=True, generation_skipped=True, source_status=manifest.get("status"),
                      source_profile=source.get("profile"), attempted_count=len(dataset.candidate_inputs),
                      accepted_count=len(dataset.inputs), rejected_count=len(dataset.candidate_inputs) - len(dataset.inputs),
                      file_sha256=hashes, validation="physical contract, deterministic design, complete ledgers and array mappings")
    return dataset, provenance
