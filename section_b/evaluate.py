"""Score raw model responses against a labeled Section B test set."""

import argparse
import json
import unicodedata
from decimal import Decimal
from itertools import zip_longest
from pathlib import Path

from model_io import FIELDS, INTENTS, iter_jsonl, parse_prediction, schema_errors


def normalized_value(field, value):
    if value is None:
        return None
    if field == "amount_inr":
        return Decimal(str(value))
    text = " ".join(unicodedata.normalize("NFC", value).split())
    return text if field == "order_id" else text.casefold()


def rate(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def prf(tp, fp, fn):
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": rate(tp, tp + fp),
        "recall": rate(tp, tp + fn),
        "f1": rate(2 * tp, 2 * tp + fp + fn),
    }


def error_hypothesis(parsed, incorrect):
    if not parsed.raw_json_valid:
        return (
            "The returned text is not one parseable JSON value. Check format adherence or a truncated response.",
            "Add completion-boundary examples and compare JSON-constrained decoding in a separate validation experiment.",
        )
    if parsed.schema_errors:
        return (
            "The JSON shape or value types violate the contract. Inspect the reported schema errors.",
            "Add examples for the invalid types and required null keys, then reevaluate strict schema validity.",
        )
    if "amount_inr" in incorrect:
        return (
            "The predicted amount differs from the labeled claim. Check which number and currency the message describes.",
            "Add scenarios contrasting timestamps, quantities, order IDs and alternative monetary amounts.",
        )
    if "intent" in incorrect:
        return (
            "The selected intent differs from the labeled primary request. Check which event the customer is asking about.",
            "Add validation examples contrasting the predicted and expected intents on similar wording.",
        )
    if "sentiment" in incorrect:
        return (
            "The sentiment label differs. Check whether the overall tone is mixed, emphatic or purely informational.",
            "Cover polite complaints and gratitude paired with unresolved requests in the training data.",
        )
    return (
        "An entity differs from the reference. Inspect the message for the expected span and whether it was stated.",
        "Add paired examples distinguishing the target span from nearby locations, products, or identifiers.",
    )


def evaluate(test_path, predictions_path, raw_path, metadata_path=None):
    totals = {field: [0, 0, 0] for field in FIELDS}
    field_matches = dict.fromkeys(FIELDS, 0)
    intent_counts = {intent: [0, 0, 0] for intent in INTENTS}
    language_counts = {}
    language_metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8")) if metadata_path else {}
    total_rows = json_valid = schema_valid = output_schema_valid = exact = 0
    hallucinated = predicted_entities = null_correct = null_total = 0
    sample_errors = []
    first_missing = object()
    rows = zip_longest(
        iter_jsonl(test_path), iter_jsonl(predictions_path), iter_jsonl(raw_path), fillvalue=first_missing,
    )
    for gold, prediction, raw in rows:
        total_rows += 1
        if any(row is first_missing for row in (gold, prediction, raw)):
            raise ValueError("Test, prediction, and raw files have different numbers of rows.")
        if not isinstance(gold.get("id"), str) or not (gold["id"] == prediction.get("id") == raw.get("id")):
            raise ValueError(f"Row {total_rows}: missing or mismatched IDs.")
        if schema_errors(gold.get("output")) or not isinstance(raw.get("raw_text"), str):
            raise ValueError(f"Row {total_rows}: malformed ground truth or raw prediction evidence.")
        parsed = parse_prediction(raw["raw_text"])
        if parsed.output != prediction.get("output"):
            raise ValueError(f"Row {total_rows}: normalized prediction differs from its raw evidence.")
        json_valid += parsed.raw_json_valid
        schema_valid += parsed.raw_schema_valid
        output_schema_valid += not schema_errors(prediction["output"])
        incorrect = []
        for field in FIELDS:
            expected = normalized_value(field, gold["output"][field])
            observed = normalized_value(field, parsed.output[field]) if parsed.raw_schema_valid else None
            match = parsed.raw_schema_valid and expected == observed
            field_matches[field] += match
            if not match:
                incorrect.append(field)
            counter = totals[field]
            counter[0] += observed is not None and match
            counter[1] += observed is not None and not match
            counter[2] += expected is not None and not match
            if field not in {"intent", "sentiment"}:
                predicted_entities += observed is not None
                hallucinated += observed is not None and expected is None
                null_total += expected is None
                null_correct += expected is None and match
        exact += not incorrect
        expected_intent = gold["output"]["intent"]
        actual_intent = parsed.output["intent"] if parsed.raw_schema_valid else None
        if actual_intent == expected_intent:
            intent_counts[expected_intent][0] += 1
        else:
            intent_counts[expected_intent][2] += 1
            if actual_intent is not None:
                intent_counts[actual_intent][1] += 1
        is_hinglish = language_metadata.get(gold["id"], {}).get("hinglish")
        if isinstance(is_hinglish, bool):
            language = "hinglish" if is_hinglish else "english"
            counts = language_counts.setdefault(language, [0, 0, 0])
            counts[0] += 1
            counts[1] += parsed.raw_json_valid
            counts[2] += not incorrect
        if incorrect and len(sample_errors) < 5:
            hypothesis, improvement = error_hypothesis(parsed, incorrect)
            sample_errors.append({
                "id": gold["id"],
                "input": gold.get("input"),
                "expected": gold["output"],
                "normalized_prediction": parsed.output,
                "raw_text": raw["raw_text"],
                "raw_schema_errors": parsed.schema_errors,
                "incorrect_fields": incorrect,
                "hypothesis_to_check": hypothesis,
                "proposed_improvement": improvement,
            })

    if not total_rows:
        raise ValueError("The evaluation set contains no rows.")
    total_pairs = list(map(sum, zip(*totals.values(), strict=True)))
    overall = prf(*total_pairs)
    per_intent = {intent: prf(*counts) for intent, counts in intent_counts.items()}
    present_intents = [result["f1"] for result in per_intent.values() if result["tp"] + result["fn"] > 0]
    return {
        "rows": total_rows,
        "valid_json_rows": json_valid,
        "valid_json_share": rate(json_valid, total_rows),
        "strict_schema_rows": schema_valid,
        "strict_schema_share": rate(schema_valid, total_rows),
        "normalized_schema_share": rate(output_schema_valid, total_rows),
        "exact_match_rows": exact,
        "exact_match": rate(exact, total_rows),
        "field_f1": overall["f1"],
        "field_micro": overall,
        "per_field": {
            field: {**prf(*totals[field]), "accuracy": rate(field_matches[field], total_rows)} for field in FIELDS
        },
        "intent_macro_f1": rate(sum(present_intents), len(present_intents)),
        "intent_per_class": per_intent,
        "by_language": {
            lang: {"rows": counts[0], "valid_json_share": rate(counts[1], counts[0]),
                   "exact_match": rate(counts[2], counts[0])}
            for lang, counts in language_counts.items()
        },
        "entity_hallucination_rate": rate(hallucinated, predicted_entities),
        "entity_hallucination_count": hallucinated,
        "predicted_entity_count": predicted_entities,
        "missing_entity_accuracy": rate(null_correct, null_total),
        "missing_entity_slots": null_total,
        "error_examples": sample_errors,
    }


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--raw-predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metadata", help="Optional dataset metadata JSON carrying review-independent language tags.")
    args = parser.parse_args()
    report = evaluate(args.test, args.predictions, args.raw_predictions, args.metadata)
    write_json(args.output, report)
    print(f"Scored {report['rows']} predictions and wrote {args.output}.")


if __name__ == "__main__":
    main()
