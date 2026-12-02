"""Verify and restore the reference datasets from a local study archive."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_DIR = ROOT / "archive"


def read_manifest(archive_dir: Path) -> dict:
    path = archive_dir / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Archive manifest missing at {path}. Provide the local archive with --archive-dir.")
    return json.loads(path.read_text(encoding="utf-8"))


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_file(path: Path, name: str, record: dict) -> str:
    digest = file_digest(path)
    if digest != record["sha256"] or path.stat().st_size != record["bytes"]:
        raise ValueError(f"Checksum or size differs from the archived input: {name}")
    return digest


def restore_file(archived_run: Path, name: str, record: dict, destination: Path) -> Path:
    """Copy or decompress one file, publishing it only after validation."""
    output = destination / name
    if output.is_file():
        check_file(output, name, record)
        return output

    output.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(dir=output.parent, delete=False)
    staged = Path(temp.name)
    try:
        with temp:
            if "gzip_parts" in record:
                for part in record["gzip_parts"]:
                    with gzip.open(archived_run / part, "rb") as stream:
                        shutil.copyfileobj(stream, temp, length=1024 * 1024)
            else:
                with (archived_run / name).open("rb") as stream:
                    shutil.copyfileobj(stream, temp, length=1024 * 1024)
        check_file(staged, name, record)
        staged.replace(output)
    finally:
        staged.unlink(missing_ok=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", type=Path, default=ARCHIVE_DIR,
                        help="Local directory containing the study archive manifest and run.")
    parser.add_argument("--output", type=Path, default=ROOT / "generated" / "reference",
                        help="Output directory for the reusable reference run.")
    args = parser.parse_args()
    archive_dir = args.archive_dir.resolve()
    output = args.output.resolve()
    if output.is_relative_to(archive_dir):
        parser.error("Choose an output directory outside the archive.")
    try:
        manifest = read_manifest(archive_dir)
    except FileNotFoundError as error:
        parser.error(str(error))
    archived_run = archive_dir / manifest["run"]
    for name, record in manifest["files"].items():
        if name in {"configuration.json", "manifest.json"} or name.startswith("datasets/"):
            restore_file(archived_run, name, record, output)
    print(f"Restored and verified the ID, mild, and severe reference datasets in {output}")


if __name__ == "__main__":
    main()
