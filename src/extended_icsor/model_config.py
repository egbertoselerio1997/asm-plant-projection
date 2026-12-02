"""Load the frozen mechanistic and physical learner contract."""
from __future__ import annotations

import json
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PLANT_CONFIG_PATH = REPOSITORY_ROOT / "config" / "plant.json"


def load_plant_parameters(path: str | Path = PLANT_CONFIG_PATH) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if value.get("schema_version") != 1:
        raise ValueError("Unsupported plant configuration schema.")
    return value


PLANT_PARAMETERS = load_plant_parameters()


def physical_balance_tolerance() -> float:
    return float(PLANT_PARAMETERS["mechanistic_generation"]["balance_tolerance"])


def engineering_parameters() -> dict:
    return dict(PLANT_PARAMETERS["engineering"])
