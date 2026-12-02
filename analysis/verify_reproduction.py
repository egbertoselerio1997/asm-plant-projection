"""Compare regenerated tables, metadata, and plot files with the paper outputs."""

import argparse
import json
from pathlib import Path

import pandas as pd
from PIL import Image

from archive import ARCHIVE_DIR, ROOT, file_digest, read_manifest


def document(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "generated" / "analysis")
    parser.add_argument("--archive-dir", type=Path, default=ARCHIVE_DIR,
                        help="Local directory containing the original study archive.")
    parser.add_argument("--expected-dir", type=Path, default=ROOT / "expected",
                        help="Local directory containing the original manuscript outputs.")
    args = parser.parse_args()
    expected = args.expected_dir
    if not (expected / "analysis_manifest.json").is_file():
        parser.error(f"Original outputs missing at {expected}. Supply their directory with --expected-dir.")
    try:
        files = read_manifest(args.archive_dir)["files"]
    except FileNotFoundError as error:
        parser.error(str(error))

    tables = sorted(expected.glob("*.csv"))
    for table in tables:
        options = {"header": None} if table.name in {"invariant_matrix.csv", "composite_matrix.csv"} else {}
        actual = pd.read_csv(args.output / table.name, **options)
        wanted = pd.read_csv(table, **options)
        pd.testing.assert_frame_equal(actual, wanted, check_exact=False, rtol=1e-10, atol=1e-12)
    for name in ("learner_parameters.json", "physical_configuration.json"):
        if document(args.output / name) != document(expected / name):
            raise ValueError(f"Metadata differs in {name}")

    original = document(expected / "analysis_manifest.json")
    generated = document(args.output / "analysis_manifest.json")
    for name in ("run", "included_models", "excluded_model", "captions", "bootstrap"):
        if generated[name] != original[name]:
            raise ValueError(f"Analysis manifest differs in {name}")
    published_hashes = {name: files[name].get("original_sha256", files[name]["sha256"])
                        for name in generated["source_sha256"]}
    actual_hashes = {name: files[name]["sha256"] for name in published_hashes}
    if published_hashes != original["source_sha256"] or generated["source_sha256"] != actual_hashes:
        raise ValueError("Analysis inputs differ from the release or paper archive")

    plots = list(original["captions"])
    unchanged = 0
    for name in plots:
        path = args.output / name
        with Image.open(path) as image:
            image.verify()
        unchanged += file_digest(path) == file_digest(expected / name)
    print(f"Verified {len(tables)} tables, the paper's metadata and input hashes, and {len(plots)} plots.")
    print(f"{unchanged} of {len(plots)} regenerated PNG files are byte-identical to the reference outputs.")


if __name__ == "__main__":
    main()
