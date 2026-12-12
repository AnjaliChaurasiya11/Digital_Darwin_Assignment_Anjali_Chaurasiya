"""Verify a candidate's Excel review, apply confirmed corrections and freeze new splits."""

import argparse
import json
import posixpath
import re
import tempfile
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

from validate_dataset import FIELDS, MIN_ROWS, audit, check_output, digest, read_jsonl, write_jsonl


MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
OFFICE_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
STATUSES = {"Approved", "Corrected", "Needs discussion"}
NULL_MARKER = "<NULL>"


def worksheet_rows(workbook):
    """Read literal review cells, including the number/string types Excel stores."""
    with ZipFile(workbook) as archive:
        index = ElementTree.fromstring(archive.read("xl/workbook.xml"))
        target_sheet = next((sheet for sheet in index.iter(f"{MAIN}sheet")
                             if sheet.get("name") == "Review"), None)
        if target_sheet is None:
            raise ValueError("Review worksheet not found")
        relationships = ElementTree.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        sheet_id = target_sheet.get(f"{OFFICE_REL}id")
        target = next((entry.get("Target") for entry in relationships
                       if entry.get("Id") == sheet_id and entry.get("TargetMode") != "External"), None)
        if not target:
            raise ValueError("Review sheet relationship missing")
        sheet_path = target.lstrip("/") if target.startswith("/") else posixpath.normpath(f"xl/{target}")
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            strings = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
            shared = ["".join(text.text or "" for text in item.iter(f"{MAIN}t")) for item in strings]
        worksheet = ElementTree.fromstring(archive.read(sheet_path))
    for row in worksheet.iter(f"{MAIN}row"):
        if int(row.attrib["r"]) < 6:
            continue
        values = {}
        for cell in row.iter(f"{MAIN}c"):
            ref = cell.attrib["r"]
            col = re.match(r"[A-Z]+", ref).group()
            if col not in "BCDEFGHIJKLMNOPQRS" or len(col) != 1:
                continue
            if cell.find(f"{MAIN}f") is not None:
                raise ValueError(f"Review cell {ref} contains a formula")
            raw = cell.findtext(f"{MAIN}v")
            kind = cell.get("t", "n")
            if kind == "inlineStr":
                value = "".join(chunk.text or "" for chunk in cell.iter(f"{MAIN}t"))
            elif raw is None:
                continue
            elif kind == "s":
                value = shared[int(raw)]
            elif kind == "n":
                value = Decimal(raw)
            elif kind == "str":
                value = raw
            else:
                raise ValueError(f"Review cell {ref} has unsupported type {kind}")
            values[col] = value
        if any(value is not None and value != "" for value in values.values()):
            yield values


def corrected_labels(original, cells, message):
    result = original.copy()
    for field, cell in zip(FIELDS, cells):
        if cell is None or (isinstance(cell, str) and not cell.strip()):
            continue
        if isinstance(cell, str):
            cell = cell.strip()
        if cell == NULL_MARKER:
            result[field] = None
        elif field == "amount_inr":
            try:
                amount = Decimal(cell)
                if not amount.is_finite() or amount != amount.quantize(Decimal("0.01")):
                    raise ValueError("Expected a finite amount in rupees with up to two decimal places")
                result[field] = int(amount) if amount == amount.to_integral_value() else float(amount)
            except (InvalidOperation, TypeError) as error:
                raise ValueError("Expected a numeric correction for amount_inr") from error
        else:
            result[field] = cell
    check_output(result, message)
    return result


def verify(workbook, samples, template):
    expected = {sample["row"]["id"]: sample for sample in samples}
    revisions, counts, seen = {}, Counter(), set()
    for cells in worksheet_rows(workbook):
        row_id = cells.get("B")
        if row_id not in expected or row_id in seen:
            raise ValueError(f"Unexpected or duplicate review row: {row_id!r}")
        seen.add(row_id)
        sample = expected[row_id]
        row = sample["row"]
        original = row["output"]
        source = [sample["split"], "Hinglish" if sample["hinglish"] else "English", row["input"]]
        labels = [NULL_MARKER if original[key] is None else original[key] for key in FIELDS]
        for column, value in zip("CDEHIJKLM", source + labels):
            if isinstance(value, float):
                value = Decimal(str(value))
            if cells.get(column) != value:
                raise ValueError(f"{row_id} source cell {column} differs from the issued packet")
        status = cells.get("F", "")
        comment = cells.get("G", "")
        corrections = [cells.get(col) for col in "NOPQRS"]
        has_corrections = any(cell is not None and cell != "" for cell in corrections)
        if not isinstance(comment, str) or not isinstance(status, str):
            raise ValueError(f"{row_id} review status and comment must be text")
        status, comment = status.strip(), comment.strip()
        if template:
            if status or comment or has_corrections:
                raise ValueError(f"Candidate cells are already filled for {row_id}")
            counts["Unreviewed"] += 1
            continue
        if status and status not in STATUSES:
            raise ValueError(f"{row_id} invalid review status {status!r}")
        if not status and (comment or has_corrections):
            raise ValueError(f"{row_id} has review edits without an explicit status")
        if status == "Approved" and has_corrections:
            raise ValueError(f"{row_id} has corrections but is marked Approved")
        if status == "Needs discussion" and not comment:
            raise ValueError(f"{row_id} requires a reviewer comment")
        revised = original
        if status == "Corrected":
            try:
                revised = corrected_labels(original, corrections, row["input"])
            except ValueError as error:
                raise ValueError(f"{row_id}: {error}") from error
            if revised == original:
                raise ValueError(f"{row_id} is marked Corrected without an effective change")
        counts[status or "Unreviewed"] += 1
        revisions[row_id] = {
            "id": row_id, "status": status or "Unreviewed", "comment": comment,
            "output_before": original, "output_after": revised,
        }
    if seen != set(expected):
        raise ValueError(f"Workbook missing {len(set(expected) - seen)} issued rows")
    if not template and counts["Approved"] + counts["Corrected"] < 100:
        raise ValueError("Fewer than 100 rows are explicitly Approved or Corrected")
    return revisions, counts


def create_frozen(args, samples, revisions, counts):
    if args.output.exists():
        raise ValueError("The frozen output folder already exists. Choose a new location.")
    expected = {sample["row"]["id"]: sample["row"] for sample in samples}
    splits = {split: read_jsonl(args.data / f"{split}.jsonl") for split in MIN_ROWS}
    matched = set()
    for rows in splits.values():
        for row in rows:
            row_id = row["id"]
            if row_id in expected:
                if row != expected[row_id]:
                    raise ValueError(f"Current candidate data differs from the issued packet for {row_id}")
                row["output"] = revisions[row_id]["output_after"]
                matched.add(row_id)
    if matched != set(expected):
        raise ValueError("Review and draft datasets have different sample IDs")
    metadata = json.loads(args.samples.with_name("dataset_metadata.json").read_text(encoding="utf-8"))
    stats = audit(splits, metadata)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="freeze-", dir=args.output.parent) as temp:
        staging = Path(temp) / "dataset"
        staging.mkdir()
        checksums = []
        for split, records in splits.items():
            path = staging / f"{split}.jsonl"
            write_jsonl(path, records)
            checksums.append(f"{digest(path)}  {path.name}")
        (staging / "SHA256SUMS").write_text("\n".join(checksums) + "\n", encoding="utf-8")
        write_jsonl(staging / "REVIEW_AUDIT.jsonl", revisions.values())
        summary = {"statuses": dict(counts), "workbook_sha256": digest(args.workbook), "data": stats}
        (staging / "REVIEW_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        staging.rename(args.output)


def main():
    root = Path(__file__).parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--samples", type=Path, default=root / "review" / "review_samples.jsonl")
    parser.add_argument("--data", type=Path, default=root / "data")
    parser.add_argument("--check-template", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.check_template and args.output is None:
        parser.error("Specify a new --output folder for the frozen data")
    try:
        samples = read_jsonl(args.samples)
        revisions, counts = verify(args.workbook, samples, args.check_template)
        if not args.check_template:
            create_frozen(args, samples, revisions, counts)
    except (ValueError, OSError, KeyError, ElementTree.ParseError, InvalidOperation) as error:
        parser.exit(1, f"Review verification failed: {error}\n")
    print(json.dumps(dict(counts), indent=2))


if __name__ == "__main__":
    main()
