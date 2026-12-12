"""Check the Section B data contract and report cross-split leakage diagnostics."""

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path


FIELDS = ("intent", "sentiment", "order_id", "product_name", "city", "amount_inr")
INTENTS = ("late_delivery", "missing_item", "damaged_item", "wrong_item",
           "refund_status", "payment_issue", "cancel_order", "other")
SENTIMENTS = ("positive", "neutral", "negative")
MIN_ROWS = {"train": 1500, "validation": 200, "test": 200}
WORD = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", re.UNICODE)
INR = re.compile(r"(?:₹|\bINR\s+|\bRs\.\s*)([0-9][\d,]*(?:\.\d{1,2})?)", re.I)
HINDI_WORDS = frozenset(
    "ab abhi acha achha aage aap aapki aaya aayi agle andar apne aur baad baar "
    "bata bakii baaki bas bahar bilkul bolo chahiye chakkar chala chhota daal de "
    "dekh dekha der dikh dikha dikhega diya do doosra doosri dopahar gaya gili "
    "gayi galti gayab hai hain hand ho hoon hua hui idhar isliye iska ise isko "
    "itna itni jaake jahan jo kab kabhi kaafi kaha kahan kam kar karna karwana "
    "karwa karu kaunsa ke ki kharab khatam khol khula khush kiya koi kona kuch "
    "kya laga le lena li liya likh main maine mangayi me mera mere meri mein "
    "mila mili mujhe nahi nazar neeche ne nikal nikla paane pade pada pahucha "
    "pahuchi pareshaan par pas paas pe pehle phata phati phir poora puche raha "
    "rahega raha rahi rakhna rok ruka sahi sakta sakte saman sab shaam shukriya "
    "sirf toh tab tak tha theek thi thoda tumko tuta tute unki us uska uske "
    "usko wala wali wale wahan wapas wahi woh yahin yeh zarurat".split()
)


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def check_output(labels, message):
    if not isinstance(labels, dict) or set(labels) != set(FIELDS):
        raise ValueError("Output must have exactly the six extraction fields")
    if labels["intent"] not in INTENTS or labels["sentiment"] not in SENTIMENTS:
        raise ValueError("Unknown intent or sentiment")
    for field in FIELDS[2:5]:
        value = labels[field]
        if value is not None and (
            not isinstance(value, str) or not value.strip()
            or re.search(rf"(?<!\w){re.escape(value)}(?!\w)", message, re.I) is None
        ):
            raise ValueError(f"{field} has no matching text span")
    amounts = {Decimal(raw.replace(",", "")) for raw in INR.findall(message)}
    amount = labels["amount_inr"]
    if amount is not None and (
        type(amount) not in (int, float) or not math.isfinite(amount)
        or Decimal(str(amount)) not in amounts
    ):
        raise ValueError("amount_inr fails the numeric source-span check")
    # An incidental price in a general app or store inquiry need not be extracted.
    if amount is None and amounts and labels["intent"] != "other":
        raise ValueError("Message contains an explicit INR amount with a null label")


def normalized_tokens(row):
    message = row["input"].casefold()
    for field in FIELDS[2:5]:
        value = row["output"][field]
        if value:
            # The boundary test avoids replacing a city or product inside another word.
            message = re.sub(rf"(?<!\w){re.escape(value.casefold())}(?!\w)", f" entity{field} ", message)
    return WORD.findall(INR.sub(" amountentity ", message))


def near_duplicate_check(tokens_by_split):
    """Compare cross-split 4-gram sets after masking labeled entity values."""
    prior = defaultdict(set)
    signatures = {}
    maximum = (0.0, None, None)
    for split, tokens in tokens_by_split.items():
        current = {}
        for row_id, row_tokens in tokens.items():
            grams = set(zip(row_tokens, row_tokens[1:], row_tokens[2:], row_tokens[3:]))
            current[row_id] = grams
            candidates = set().union(*(prior[gram] for gram in grams))
            for other in sorted(candidates):
                common = signatures[other] & grams
                score = len(common) / (len(grams) + len(signatures[other]) - len(common))
                if score > maximum[0]:
                    maximum = (score, row_id, other)
        for row_id, grams in current.items():
            signatures[row_id] = grams
            for gram in grams:
                prior[gram].add(row_id)
    score, row_id, other = maximum
    if score >= .80:
        raise ValueError(f"Potential cross-split near duplicate {row_id}/{other} ({score:.3f})")
    return {"threshold": .80, "max_jaccard": round(score, 4), "max_pair": [row_id, other]}


def audit(splits, metadata=None):
    ids, seen_messages, families = set(), {}, {}
    stats, tokens_by_split = {}, {}
    for split, minimum in MIN_ROWS.items():
        rows = splits[split]
        if len(rows) < minimum:
            raise ValueError(f"{split} has {len(rows)} rows. Expected at least {minimum}.")
        lengths, detected_mixed, token_mix = [], 0, []
        declared_mixed, intents, sentiments, nulls = 0, Counter(), Counter(), Counter()
        tokens_by_split[split] = {}
        for row in rows:
            if not isinstance(row, dict) or set(row) != {"id", "input", "output"}:
                raise ValueError(f"Bad row keys in {split}")
            row_id, message, labels = row["id"], row["input"], row["output"]
            if not isinstance(row_id, str) or not row_id.strip() or row_id in ids:
                raise ValueError(f"Invalid/duplicate ID: {row_id!r}")
            ids.add(row_id)
            if not isinstance(message, str):
                raise ValueError(f"Invalid input for {row_id}")
            words = WORD.findall(message.casefold())
            if not 30 <= len(words) <= 120:
                raise ValueError(f"{row_id} length outside 30–120")
            canonical = " ".join(words)
            if canonical in seen_messages:
                raise ValueError(f"Exact duplicated messages: {seen_messages[canonical]}, {row_id}")
            seen_messages[canonical] = row_id
            check_output(labels, message)
            lengths.append(len(words))
            intents[labels["intent"]] += 1
            sentiments[labels["sentiment"]] += 1
            nulls.update(key for key, value in labels.items() if value is None)
            hindi_matches = sum(word in HINDI_WORDS for word in words)
            detected_mixed += hindi_matches >= 3
            if metadata is not None:
                record = metadata[row_id]
                if record["split"] != split or families.setdefault(record["family"], split) != split:
                    raise ValueError(f"Scenario leakage for {row_id}")
                declared_mixed += record["hinglish"]
                if record["hinglish"]:
                    token_mix.append(hindi_matches / len(words))
            tokens_by_split[split][row_id] = normalized_tokens(row)
        mix = detected_mixed / len(rows)
        if not .35 <= mix <= .45:
            raise ValueError(f"{split} measured code-mix share {mix:.1%} outside 35–45%")
        stats[split] = {
            "rows": len(rows), "min_words": min(lengths), "max_words": max(lengths),
            "intents": dict(sorted(intents.items())), "sentiments": dict(sorted(sentiments.items())),
            "null_fields": dict(sorted(nulls.items())), "detected_hinglish": detected_mixed,
            "detected_hinglish_share": round(mix, 4),
        }
        if metadata is not None:
            if not .35 <= declared_mixed / len(rows) <= .45:
                raise ValueError(f"{split} generator language proportions out of range")
            stats[split]["declared_hinglish"] = declared_mixed
            stats[split]["mean_hindi_lexicon_token_share_in_mixed_messages"] = round(sum(token_mix) / len(token_mix), 4)
    if metadata is not None and set(metadata) != ids:
        raise ValueError("Metadata and dataset IDs differ")
    stats["cross_split"] = near_duplicate_check(tokens_by_split)
    return stats


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--metadata", type=Path)
    args = parser.parse_args()
    rows = {split: read_jsonl(args.data / f"{split}.jsonl") for split in MIN_ROWS}
    metadata = json.loads(args.metadata.read_text(encoding="utf-8")) if args.metadata else None
    print(json.dumps(audit(rows, metadata), indent=2))


if __name__ == "__main__":
    main()
