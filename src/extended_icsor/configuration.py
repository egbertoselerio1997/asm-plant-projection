"""Load, validate and freeze the benchmark's configuration."""
from __future__ import annotations

import copy
import json
from hashlib import sha256
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def deep_update(base: dict, overrides: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_study(path: str | Path | None = None, profile: str | None = None,
               *, optimize_hyperparameters: bool | None = None) -> dict:
    path = Path(path) if path else ROOT / "config" / "study.json"
    with path.open(encoding="utf-8") as stream:
        document = json.load(stream)
    if document.get("schema_version") != 1:
        raise ValueError("Unsupported study configuration schema.")
    profile = profile or document["default_profile"]
    if profile not in document["profiles"]:
        raise ValueError(f"Unknown profile {profile!r}.")
    result = deep_update(document["study"], document["profiles"][profile])
    result["profile"] = profile
    result["configuration_source"] = str(path.resolve())
    if result.get("reuse_run") is not None and not isinstance(result["reuse_run"], (str, Path)):
        raise ValueError("reuse_run must be a run-folder path or null.")
    selection_enabled = result["evaluation"].get("optimize_hyperparameters", True)
    if optimize_hyperparameters is not None:
        selection_enabled = optimize_hyperparameters
    if not isinstance(selection_enabled, bool):
        raise ValueError("optimize_hyperparameters must be true or false.")
    result["evaluation"]["optimize_hyperparameters"] = selection_enabled
    for key in ("outer_folds", "inner_folds"):
        if result["evaluation"][key] < 2:
            raise ValueError(f"{key} must be at least two.")
    if result["evaluation"]["n_trials"] < (1 if selection_enabled else 0):
        raise ValueError("Optuna requires at least one trial; reference mode permits a nonnegative budget.")
    fractions = result["evaluation"]["sample_fractions"]
    if fractions != sorted(set(fractions)) or not fractions or fractions[-1] != 1.0:
        raise ValueError("Nested sample fractions must be unique, increasing and end at one.")
    if not all(0 < value <= 1 for value in fractions):
        raise ValueError("Nested sample fractions must lie in (0,1].")
    names = result["enabled_models"]
    if len(names) != len(set(names)) or not names:
        raise ValueError("Enabled models must be a nonempty unique list.")
    missing = set(names) - set(result["models"]) - {"extended_icsor"}
    if missing:
        raise ValueError(f"Undefined model settings: {sorted(missing)}.")
    if not selection_enabled:
        reference_path = Path(result["evaluation"].get("reference_hyperparameters_file", "config/reference_hyperparameters.json"))
        if not reference_path.is_absolute():
            reference_path = ROOT / reference_path
        reference_bytes = reference_path.read_bytes()
        reference = json.loads(reference_bytes.decode("utf-8"))
        if reference.get("schema_version") != 1 or not isinstance(reference.get("models"), dict):
            raise ValueError("Unsupported reference-hyperparameter bundle.")
        for name in set(names) - {"extended_icsor"}:
            entry = reference["models"].get(name)
            if not isinstance(entry, dict) or not isinstance(entry.get("training_defaults"), dict) or not entry["training_defaults"]:
                raise ValueError(f"Reference settings are missing for {name}.")
            if not entry.get("parameter_source"):
                raise ValueError(f"Reference provenance is missing for {name}.")
        result["reference_hyperparameters"] = reference
        result["reference_hyperparameters_source"] = str(reference_path.resolve())
        result["reference_hyperparameters_sha256"] = sha256(reference_bytes).hexdigest()
    for section in ("generation", "ood"):
        if section == "generation":
            counts = [result[section]["candidate_count"]]
        else:
            counts = [item["candidate_count"] for item in result[section]["regimes"].values()]
        if any(value < 1 for value in counts):
            raise ValueError("Candidate counts must be positive.")
    from .parallel import configure_execution
    configure_execution(result)
    return result
