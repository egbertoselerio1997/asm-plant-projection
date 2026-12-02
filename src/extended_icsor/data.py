"""Fixed-design, audited mechanistic data generation for independent studies."""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter
from zipfile import BadZipFile

import numpy as np
import pandas as pd
from scipy.stats import qmc
from threadpoolctl import threadpool_limits

from .definitions import WORKBOOK_MODEL, INVARIANT_MATRIX, STOICHIOMETRIC_MATRIX
from .model_config import PLANT_PARAMETERS
from .operating import ClarifierParameters, OperatingPoint
from .plant import assemble_target, branch_classification, generation_scale, solve_steady_state, unpack_state, audit_mechanistic_matrices
from .physical_audit import reduce_mechanistic_responses
from .parallel import effective_workers
from .workbook import load_workbook


@dataclass
class Dataset:
    inputs: np.ndarray
    responses: np.ndarray
    full_responses: np.ndarray
    attempts: pd.DataFrame
    candidate_inputs: np.ndarray
    accepted_indices: np.ndarray
    states_start_1: np.ndarray
    states_start_2: np.ndarray
    workbook_audit: dict
    candidate_full_responses: np.ndarray | None = None
    candidate_states_start_1: np.ndarray | None = None
    candidate_states_start_2: np.ndarray | None = None

    @property
    def X(self):
        return self.inputs

    @property
    def Y(self):
        return self.responses

    @property
    def controls(self):
        return self.inputs[:, :7]

    @property
    def influents(self):
        return self.inputs[:, 7:]


def input_bounds(config: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    settings = (config or {}).get("generation", config or {})
    lower = np.concatenate((settings.get("control_lower", PLANT_PARAMETERS["control_lower"]), settings.get("influent_lower", PLANT_PARAMETERS["influent_lower"]))).astype(float)
    upper = np.concatenate((settings.get("control_upper", PLANT_PARAMETERS["control_upper"]), settings.get("influent_upper", PLANT_PARAMETERS["influent_upper"]))).astype(float)
    if lower.shape != (27,) or upper.shape != (27,) or not np.isfinite(lower).all() or not np.isfinite(upper).all() or np.any(upper <= lower):
        raise ValueError("Design bounds must define 27 positive-width finite intervals")
    return lower, upper


def latin_hypercube(count: int, seed: int, config: dict | None = None) -> np.ndarray:
    if count < 1:
        raise ValueError("candidate_count must be positive")
    lower, upper = input_bounds(config)
    return qmc.scale(qmc.LatinHypercube(d=27, seed=seed, scramble=True).random(count), lower, upper)


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def _atomic_write(path: Path, writer) -> None:
    """Publish an artifact only after its bytes are complete and flushed."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.",
                                         suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _atomic_text(path: Path, value: str) -> None:
    _atomic_write(path, lambda handle: handle.write(value.encode("utf-8")))


def _array_digest(value: np.ndarray) -> str:
    value = np.ascontiguousarray(value)
    digest = sha256()
    digest.update(str(value.shape).encode("ascii"))
    digest.update(value.dtype.str.encode("ascii"))
    digest.update(value.tobytes())
    return digest.hexdigest()


def _generation_contract(candidates: np.ndarray, generation: dict, geometry: dict, audit: dict) -> dict:
    """Bind retained solves to their scientific inputs, never worker budgets."""
    source_directory = Path(__file__).parent
    contract = {
        "schema_version": 1,
        "candidate_shape": list(candidates.shape),
        "candidate_sha256": _array_digest(candidates),
        "mechanistic_generation": generation,
        "clarifier": geometry,
        "physical_parameters": {key: value for key, value in PLANT_PARAMETERS.items()
                                if key not in {"learner", "workbook", "mechanistic_generation"}},
        "workbook_sha256": audit["sha256"],
        "stoichiometric_sha256": _array_digest(STOICHIOMETRIC_MATRIX),
        "invariant_sha256": _array_digest(INVARIANT_MATRIX),
        "solver_source_sha256": {
            name: sha256((source_directory / name).read_bytes()).hexdigest()
            for name in ("plant.py", "definitions.py", "operating.py", "workbook.py", "physical_audit.py")
        },
    }
    serialized = json.dumps(contract, sort_keys=True, default=_json_value, allow_nan=False)
    return json.loads(serialized)


def _result_arrays(result: dict) -> dict:
    return {key: np.asarray([] if result[key] is None else result[key], dtype=float)
            for key in ("target", "state_1", "state_2")}


def _result_digest(record_json: str, arrays: dict, row: np.ndarray) -> str:
    digest = sha256(record_json.encode("utf-8"))
    digest.update(_array_digest(row).encode("ascii"))
    for key in ("target", "state_1", "state_2"):
        digest.update(_array_digest(arrays[key]).encode("ascii"))
    return digest.hexdigest()


def _write_candidate_checkpoint(path: Path, result: dict, row: np.ndarray, fingerprint: str) -> None:
    record_json = json.dumps(result["record"], default=_json_value)
    arrays = _result_arrays(result)
    _atomic_write(path, lambda handle: np.savez_compressed(
        handle, record_json=np.asarray(record_json), candidate_input=row,
        contract_sha256=np.asarray(fingerprint),
        result_sha256=np.asarray(_result_digest(record_json, arrays, row)), **arrays))


def _read_candidate_checkpoint(path: Path, index: int, row: np.ndarray, fingerprint: str,
                               full_size: int, state_size: int) -> dict | None:
    """A missing, torn or invalid candidate is work to do, never a completed solve."""
    try:
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["contract_sha256"].item()) != fingerprint:
                return None
            if not np.array_equal(archive["candidate_input"], row):
                return None
            record_json = str(archive["record_json"].item())
            record = json.loads(record_json)
            arrays = {key: archive[key].copy() for key in ("target", "state_1", "state_2")}
            if str(archive["result_sha256"].item()) != _result_digest(record_json, arrays, row):
                return None
        if (not isinstance(record, dict) or type(record.get("candidate_index")) is not int
                or record["candidate_index"] != index or type(record.get("accepted")) is not bool
                or not isinstance(record.get("rejection_reason"), str)):
            return None
        sizes = {"target": full_size, "state_1": state_size, "state_2": state_size}
        complete = all(arrays[key].shape == (size,) for key, size in sizes.items())
        exception = (record["accepted"] is False and record["rejection_reason"] == "numerical_exception"
                     and all(value.shape == (0,) for value in arrays.values()))
        if not (complete or exception):
            return None
        if record["accepted"] and not all(np.isfinite(value).all() for value in arrays.values()):
            return None
        return {"record": record, **{key: None if value.size == 0 else value
                                     for key, value in arrays.items()}}
    except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile):
        return None


def _solve_candidate(payload):
    index, row, generation, geometry = payload
    started = perf_counter()
    record = {"candidate_index": index, "accepted": False, "rejection_reason": "", "error": ""}
    try:
        operating = OperatingPoint(*map(float, row[:7]))
        clarifier = ClarifierParameters(**geometry)
        kwargs = {key: generation[key] for key in ("max_nfev", "tolerance", "acceptance_tolerance", "balance_tolerance", "minimum_relaxation_days", "solids_turnovers", "integration_rtol", "integration_atol", "logarithmic_only", "require_physical_audit")}
        with threadpool_limits(limits=1):
            first = solve_steady_state(operating, row[7:], starts=(1,), clarifier=clarifier, **kwargs)
            second = solve_steady_state(operating, row[7:], starts=(2,), clarifier=clarifier, **kwargs)
        reactors, _ = unpack_state(first.state, clarifier)
        scale = generation_scale(row[7:], reactors[-1], clarifier)
        difference = float(np.max(np.abs(first.state - second.state) / scale))
        branches_first = branch_classification(first.state, clarifier)
        branches_second = branch_classification(second.state, clarifier)
        branch_agreement = branches_first == branches_second
        reasons = []
        if not first.accepted:
            reasons.append("first_start_physical_or_stability_audit")
        if not second.accepted:
            reasons.append("second_start_physical_or_stability_audit")
        if difference > float(generation["two_start_scaled_tolerance"]):
            reasons.append("two_start_state_disagreement")
        if not branch_agreement:
            reasons.append("two_start_branch_disagreement")
        record.update({"accepted": not reasons, "rejection_reason": ";".join(reasons), "root_difference_inf": difference, "branch_agreement": branch_agreement, "branch_classification_json": json.dumps(branches_first, default=_json_value), "start_1_route": first.route, "start_2_route": second.route, "start_1_nfev": first.nfev, "start_2_nfev": second.nfev, "start_1_message": first.message, "start_2_message": second.message})
        for start_index, result in enumerate((first, second), start=1):
            record.update({f"start_{start_index}_{key}": value for key, value in result.diagnostics.items()})
        return {"record": record, "target": assemble_target(first.state, operating, row[7:], clarifier), "state_1": first.state, "state_2": second.state}
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
        record.update({"rejection_reason": "numerical_exception", "error": f"{type(error).__name__}: {error}"})
        return {"record": record, "target": None, "state_1": None, "state_2": None}
    finally:
        record["elapsed_seconds"] = perf_counter() - started


def generate_dataset(config: dict, workbook_path: str | Path | None = None, output_dir: str | Path | None = None, *, inputs=None, progress_callback=None, resume: bool = False) -> Dataset:
    """Attempt a fixed candidate block and retain its accepted subset.

    Failed rows are never replaced. Explicit inputs support separately generated
    OOD blocks, without fitting or changing the original training design.
    Every completed attempt, including rejected targets and states, is atomically
    checkpointed before appending its JSONL audit. ``resume=True`` reloads valid
    checkpoints and solves only missing or corrupt candidates. Its exact design,
    solver, physical and workbook contract must match. Legacy JSONL records alone
    cannot replace the missing states and must be solved again. All accepted and
    rejected candidates are archived together at completion.
    """
    settings = config.get("generation", config)
    generation = deepcopy(PLANT_PARAMETERS["mechanistic_generation"])
    generation.update(settings.get("mechanistic_generation", config.get("mechanistic_generation", {})))
    geometry = deepcopy(PLANT_PARAMETERS["clarifier"])
    geometry.update(settings.get("clarifier", config.get("clarifier", {})))
    if geometry != PLANT_PARAMETERS["clarifier"]:
        raise ValueError("Change clarifier geometry in config/plant.json so generator and learner share one physical contract")
    workbook = load_workbook(workbook_path)
    if workbook.audit["sha256"] != WORKBOOK_MODEL.audit["sha256"]:
        raise ValueError("Requested workbook differs from the workbook loaded by config/plant.json")
    audit = {**workbook.audit, **audit_mechanistic_matrices(), "rebuilt_vs_cached_stoichiometry_max": float(np.max(np.abs(STOICHIOMETRIC_MATRIX - workbook.stoichiometric_matrix))), "nitrogen_invariant_error": float(np.max(np.abs(INVARIANT_MATRIX[1] @ STOICHIOMETRIC_MATRIX.T))), "phosphorus_invariant_error": float(np.max(np.abs(INVARIANT_MATRIX[2] @ STOICHIOMETRIC_MATRIX.T)))}
    if not audit["passed"]:
        raise RuntimeError("ASM2d-TSN stoichiometric/invariant audit failed")
    candidates = latin_hypercube(int(settings["candidate_count"]), int(settings["seed"]), config) if inputs is None else np.asarray(inputs, dtype=float)
    if candidates.ndim != 2 or candidates.shape[1] != 27 or not np.isfinite(candidates).all() or len(candidates) == 0:
        raise ValueError("Candidate inputs must be a finite nonempty matrix with 27 columns")
    candidates = np.ascontiguousarray(candidates)
    full_size = 160 + int(geometry["layer_count"])
    state_size = 100 + int(geometry["layer_count"])
    results = [None] * len(candidates)
    directory = None if output_dir is None else Path(output_dir)
    fingerprint = None
    checkpoint_directory = None
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
        contract = _generation_contract(candidates, generation, geometry, audit)
        contract_path = directory / "generation_checkpoint.json"
        if resume and contract_path.exists():
            try:
                previous = json.loads(contract_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                raise ValueError(f"Cannot resume generation: unreadable contract at {contract_path}") from error
            if previous != contract:
                raise ValueError("Cannot resume generation: candidate design, solver, physical or workbook contract differs")
        serialized_contract = json.dumps(contract, indent=2, sort_keys=True, default=_json_value) + "\n"
        fingerprint = sha256(json.dumps(contract, sort_keys=True).encode("utf-8")).hexdigest()
        _atomic_text(contract_path, serialized_contract)
        checkpoint_directory = directory / "candidate_checkpoints"
        checkpoint_directory.mkdir(exist_ok=True)
        if resume:
            for index, row in enumerate(candidates):
                results[index] = _read_candidate_checkpoint(
                    checkpoint_directory / f"{index:08d}.npz", index, row, fingerprint,
                    full_size, state_size)
        else:
            for path in checkpoint_directory.glob("*.npz"):
                path.unlink()
        _atomic_text(directory / "README.md", "# Mechanistic generation\n\nFixed candidate inputs, accepted full and reduced responses, both converged starts, candidate acceptance/rejection audits and the workbook continuity contract. Rejected rows are excluded without replacement. Atomic candidate checkpoints retain completed solves for interrupted-run continuation.\n")
        _atomic_text(directory / "workbook_audit.json", json.dumps(audit, indent=2, default=_json_value) + "\n")
        # Candidate checkpoints are authoritative. Rebuild the ledger atomically
        # to recover a truncated last line or a crash between checkpoint and append.
        _atomic_text(directory / "attempts.jsonl", "".join(
            json.dumps(result["record"], default=_json_value) + "\n"
            for result in results if result is not None))
        if any(result is None for result in results):
            # Old aggregate files must not look like a complete current dataset.
            for name in ("dataset.npz", "attempts.csv"):
                (directory / name).unlink(missing_ok=True)
    payloads = [(index, row, generation, geometry) for index, row in enumerate(candidates)
                if results[index] is None]
    requested_workers = int(settings.get("workers", 1))
    workers = effective_workers(max(1, requested_workers), max(1, len(payloads)))
    workers = min(workers, effective_workers(config.get("execution", {}).get("workers", workers),
                                            max(1, len(payloads))))
    def retain(result):
        index = result["record"]["candidate_index"]
        if directory is not None:
            _write_candidate_checkpoint(checkpoint_directory / f"{index:08d}.npz", result,
                                        candidates[index], fingerprint)
        results[index] = result
        if directory is not None:
            with (directory / "attempts.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(result["record"], default=_json_value) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        if progress_callback is not None:
            progress_callback(result["record"])
    if workers <= 1:
        for payload in payloads:
            retain(_solve_candidate(payload))
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            # Keep only a bounded submission window; completed attempts are
            # retained immediately without constructing 10,000 pending Futures.
            pending = {}
            next_candidate = 0
            while next_candidate < len(payloads) or pending:
                while next_candidate < len(payloads) and len(pending) < 2 * workers:
                    future = executor.submit(_solve_candidate, payloads[next_candidate])
                    pending[future] = next_candidate
                    next_candidate += 1
                completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in sorted(completed, key=pending.__getitem__):
                    retain(future.result())
                    del pending[future]
    attempts = pd.DataFrame([result["record"] for result in results]).sort_values("candidate_index").reset_index(drop=True)
    accepted = np.flatnonzero(attempts["accepted"].to_numpy(dtype=bool))
    full = np.asarray([results[index]["target"] for index in accepted], dtype=float).reshape(-1, full_size)
    states_1 = np.asarray([results[index]["state_1"] for index in accepted], dtype=float).reshape(-1, state_size)
    states_2 = np.asarray([results[index]["state_2"] for index in accepted], dtype=float).reshape(-1, state_size)
    reduced = reduce_mechanistic_responses(full, int(geometry["layer_count"]), layer_volumes_m3=np.full(int(geometry["layer_count"]), float(geometry["layer_volume"])))
    candidate_full = np.full((len(candidates), full_size), np.nan)
    candidate_state_1 = np.full((len(candidates), state_size), np.nan)
    candidate_state_2 = np.full((len(candidates), state_size), np.nan)
    for index, result in enumerate(results):
        if result["target"] is not None:
            candidate_full[index] = result["target"]
            candidate_state_1[index] = result["state_1"]
            candidate_state_2[index] = result["state_2"]
    dataset = Dataset(candidates[accepted].copy(), reduced, full, attempts, candidates.copy(), accepted, states_1, states_2, audit, candidate_full, candidate_state_1, candidate_state_2)
    if directory is not None:
        _atomic_text(directory / "attempts.csv", attempts.to_csv(index=False))
        _atomic_write(directory / "dataset.npz", lambda handle: np.savez_compressed(
            handle, inputs=dataset.inputs, responses=dataset.responses, full_responses=full,
            candidate_inputs=candidates, accepted_indices=accepted, states_start_1=states_1,
            states_start_2=states_2, candidate_full_responses=candidate_full,
            candidate_states_start_1=candidate_state_1, candidate_states_start_2=candidate_state_2))
    return dataset


def load_dataset(path: str | Path) -> Dataset:
    source = Path(path)
    directory = source if source.is_dir() else source.parent
    with np.load(directory / "dataset.npz", allow_pickle=False) as arrays:
        values = {key: arrays[key].copy() for key in arrays.files}
    return Dataset(**values, attempts=pd.read_csv(directory / "attempts.csv"), workbook_audit=json.loads((directory / "workbook_audit.json").read_text(encoding="utf-8")))
