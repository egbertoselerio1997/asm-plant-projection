"""Read the supplied ASM2d-TSN XLSX contract using cached Excel values.

Only the Python standard library is needed to read this workbook. Formulas
are never executed; missing cached numerical values are an explicit error.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import posixpath
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

from .model_config import PLANT_PARAMETERS, REPOSITORY_ROOT

_NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


@dataclass(frozen=True)
class WorkbookModel:
    components: tuple[str, ...]
    parameters: dict[str, float]
    stoichiometric_matrix: np.ndarray
    composite_matrix: np.ndarray
    audit: dict


def _column_index(reference: str) -> int:
    match = re.match(r"([A-Z]+)[0-9]+$", reference)
    if match is None:
        raise ValueError(f"Invalid XLSX cell reference: {reference}")
    result = 0
    for letter in match.group(1):
        result = 26 * result + ord(letter) - ord("A") + 1
    return result - 1


def _read_sheets(path: Path) -> dict[str, list[list]]:
    with ZipFile(path) as archive:
        strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            strings = ["".join(cell.itertext()) for cell in root]
        rels = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        destinations = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        result = {}
        for sheet in workbook.findall("s:sheets/s:sheet", _NS):
            target = destinations[sheet.attrib[f"{{{_REL}}}id"]]
            target = target.lstrip("/") if target.startswith("/") else posixpath.normpath("xl/" + target)
            xml = ET.fromstring(archive.read(target))
            rows = []
            for row in xml.findall("s:sheetData/s:row", _NS):
                values = {}
                for cell in row:
                    column = _column_index(cell.attrib["r"])
                    value_node = cell.find("s:v", _NS)
                    if cell.attrib.get("t") == "inlineStr":
                        value = "".join(cell.find("s:is", _NS).itertext())
                    elif value_node is None:
                        if cell.find("s:f", _NS) is not None:
                            raise ValueError(f"Formula lacks a cached value in {sheet.attrib['name']}!{cell.attrib['r']}")
                        value = None
                    elif cell.attrib.get("t") == "s":
                        value = strings[int(value_node.text)]
                    else:
                        value = float(value_node.text)
                    values[column] = value
                rows.append([values.get(column) for column in range(max(values, default=-1) + 1)])
            result[sheet.attrib["name"]] = rows
    return result


def load_workbook(path: str | Path | None = None) -> WorkbookModel:
    """Load kinetics and composites; expose continuity corrections explicitly."""
    source = Path(path) if path is not None else REPOSITORY_ROOT / PLANT_PARAMETERS["workbook"]
    sheets = _read_sheets(source)
    required = {"parameter_table", "composition_matrix", "stoichiometric_matrix"}
    if not required.issubset(sheets):
        raise ValueError(f"ASM2d-TSN workbook requires sheets {sorted(required)}")
    parameter_rows = sheets["parameter_table"]
    if parameter_rows[0][:6] != ["category", "symbol", "excel_name", "description", "value", "unit"]:
        raise ValueError("Unexpected ASM2d-TSN parameter table schema")
    aliases = PLANT_PARAMETERS["workbook_parameter_aliases"]
    parameters = {}
    for row in parameter_rows[1:]:
        symbol = aliases.get(row[2], row[2])
        if symbol in parameters:
            raise ValueError(f"Duplicate workbook parameter {symbol}")
        parameters[symbol] = float(row[4])
    parameters.update(PLANT_PARAMETERS["workbook_parameter_supplements"])
    corrections = {}
    for key, corrected in PLANT_PARAMETERS["continuity_corrections"].items():
        corrections[key] = {"workbook_value": parameters.get(key), "used_value": float(corrected)}
        parameters[key] = float(corrected)
    stoichiometry = sheets["stoichiometric_matrix"]
    components = tuple(stoichiometry[0][2:])
    nu = np.zeros((len(stoichiometry) - 1, len(components)))
    for index, row in enumerate(stoichiometry[1:]):
        if row[0] != index + 1:
            raise ValueError("Workbook process indices must be contiguous and one-based")
        for column in range(len(components)):
            value = row[column + 2] if column + 2 < len(row) else None
            nu[index, column] = 0.0 if value is None else float(value)
    composition = sheets["composition_matrix"]
    matrix = np.zeros((4, len(components)))
    for column, row in enumerate(composition[1:]):
        if row[1] != components[column]:
            raise ValueError("Workbook composition and stoichiometry component orders differ")
        for quantity in range(4):
            value = row[quantity + 3] if quantity + 3 < len(row) else None
            matrix[quantity, column] = 0.0 if value is None else float(value)
    if nu.shape != (28, 20) or matrix.shape != (4, 20):
        raise ValueError("Expected 28 ASM2d-TSN processes and 20 components")
    # Match the exact precipitation conversion used to rebuild the Petersen matrix.
    matrix[2, components.index("X_MeP")] = parameters["i_PMeP"]
    if not np.isfinite(nu).all() or not np.isfinite(matrix).all():
        raise ValueError("Workbook matrices contain nonfinite entries")
    audit = {
        "source": str(source.resolve()), "sha256": sha256(source.read_bytes()).hexdigest(),
        "process_count": 28, "component_count": 20,
        "cached_stoichiometric_rank": int(np.linalg.matrix_rank(nu)),
        "parameter_count": len(parameters), "continuity_corrections": corrections,
        "supplemented_parameters": dict(PLANT_PARAMETERS["workbook_parameter_supplements"]),
        "continuity_correction_reason": PLANT_PARAMETERS["continuity_correction_reason"],
    }
    return WorkbookModel(components, parameters, nu, matrix, audit)
