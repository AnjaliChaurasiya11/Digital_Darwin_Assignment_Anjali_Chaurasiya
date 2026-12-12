"""Build the private T4 notebook input ZIP from verified, frozen Section B data."""

import argparse
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from validate_dataset import MIN_ROWS, digest, read_jsonl


ROOT = Path(__file__).parent
PIPELINE = ("model_io.py", "predict.py", "evaluate.py", "train.py", "run_t4.py", "requirements.txt")


def checked_inputs(frozen):
    summary = json.loads((frozen / "REVIEW_SUMMARY.json").read_text(encoding="utf-8"))
    review = read_jsonl(frozen / "REVIEW_AUDIT.jsonl")
    decided = [row["id"] for row in review if row["status"] in {"Approved", "Corrected"}]
    counts = summary["statuses"]
    if len(set(decided)) != len(decided) or len(decided) < 100 or (
        len(decided) != counts.get("Approved", 0) + counts.get("Corrected", 0)
    ):
        raise ValueError("The freeze evidence does not contain 100 distinct, explicitly reviewed rows.")
    expected = {f"{split}.jsonl" for split in MIN_ROWS}
    checksums = {}
    for line in (frozen / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        checksum, name = line.split(maxsplit=1)
        if re.fullmatch(r"[0-9a-f]{64}", checksum) is None or name not in expected or name in checksums:
            raise ValueError("Invalid split entry in SHA256SUMS.")
        checksums[name] = checksum
    if set(checksums) != expected:
        raise ValueError("SHA256SUMS is missing a split.")
    files = {frozen / "SHA256SUMS": "data/SHA256SUMS"}
    for name, checksum in checksums.items():
        path = frozen / name
        if digest(path) != checksum:
            raise ValueError(f"Frozen split hash does not match its manifest: {name}")
        files[path] = f"data/{name}"
    for name in PIPELINE:
        files[ROOT / name] = name
    files[ROOT / "review" / "dataset_metadata.json"] = "review/dataset_metadata.json"
    missing = [path for path in files if not path.is_file()]
    if missing:
        raise ValueError(f"Missing pipeline inputs: {missing}")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "section_b_t4_inputs.zip")
    args = parser.parse_args()
    try:
        files = checked_inputs(args.frozen)
        with ZipFile(args.output, "x", compression=ZIP_DEFLATED) as archive:
            for path, member in files.items():
                archive.write(path, f"section_b/{member}")
        with ZipFile(args.output) as archive:
            bad_entry = archive.testzip()
            if bad_entry is not None:
                raise ValueError(f"Could not verify archive member {bad_entry}")
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Cannot package T4 inputs: {error}\n")
    print(f"Verified notebook input ZIP: {args.output} ({len(files)} files)")


if __name__ == "__main__":
    main()
