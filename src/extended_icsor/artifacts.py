"""Auditable, timestamped run artifacts and reproducibility records."""
from __future__ import annotations

from datetime import datetime
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import sys
from uuid import uuid4
from zoneinfo import ZoneInfo

import numpy as np


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}.")


def write_json(path: Path, document: dict | list) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(document, indent=2, default=json_value, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def create_run(root: Path, config: dict) -> Path:
    stamp = datetime.now(ZoneInfo("Asia/Manila")).strftime("%Y-%m-%d_%H-%M-%S_%f")
    destination = root / config["results_root"] / f"{stamp}_{config['profile']}"
    destination.mkdir(parents=True, exist_ok=False)
    descriptions = {
        "datasets": "Attempted designs, accepted mechanistic references and complete rejection ledgers.",
        "predictions": "Paired raw and projected predictions, targets, scales and immutable row IDs.",
        "models": "Fitted models, training-only contexts and named coefficient exports.",
        "tables": "Machine-readable metrics, fold summaries, selections, timings and failure records.",
        "figures": "Publication-ready PDF and PNG plots of the completed analysis.",
    }
    for name, description in descriptions.items():
        folder = destination / name
        folder.mkdir()
        (folder / "README.md").write_text(f"# {name.capitalize()}\n\n{description}\n", encoding="utf-8")
    (destination / "README.md").write_text(
        "# Study run\n\nTimes use Asia/Manila. See manifest.json for execution status, configuration, "
        "dependency versions and input hashes. A smoke run verifies execution and is not eligible "
        "for scientific conclusions. Dataset acceptance conditions the analyzed population.\n",
        encoding="utf-8",
    )
    write_json(destination / "configuration.json", config)
    packages = ["numpy", "scipy", "pandas", "scikit-learn", "osqp", "optuna", "xgboost", "lightgbm",
                "catboost", "torch", "pytorch-tabnet", "matplotlib", "openpyxl"]
    versions = {name: metadata.version(name) for name in packages}
    files = [*sorted((root / "src").rglob("*.py")), *sorted((root / "config").rglob("*.json")),
             root / "main.py", root / "pyproject.toml", root / "uv.lock", root / config["workbook"]]
    write_json(destination / "manifest.json", {
        "status": "running", "started": datetime.now(ZoneInfo("Asia/Manila")).isoformat(),
        "profile": config["profile"], "scientifically_eligible": config["scientifically_eligible"],
        "python": sys.version, "platform": platform.platform(), "dependencies": versions,
        "file_sha256": {str(path.relative_to(root)): file_hash(path) for path in files if path.is_file()},
    })
    return destination


def finish_run(folder: Path, *, status: str, details: dict) -> None:
    document = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    document.update(details)
    document.update(status=status, finished=datetime.now(ZoneInfo("Asia/Manila")).isoformat())
    write_json(folder / "manifest.json", document)
