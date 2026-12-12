"""Run the Colab/Kaggle workflow or independently verify its returned evidence."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from evaluate import evaluate, write_json
from model_io import BASE_MODEL, BASE_REVISION, MAX_NEW_TOKENS, iter_jsonl, schema_errors
from predict import predict
from train import CONFIG, train


SPLIT_MINIMUM = {"train.jsonl": 1500, "validation.jsonl": 200, "test.jsonl": 200}
PREDICTION_BATCH = 8


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def runtime_check():
    import torch

    provider = "Kaggle" if Path("/kaggle/working").is_dir() else "Colab" if Path("/content").is_dir() else None
    if provider is None or sys.version_info[:2] != (3, 11):
        raise RuntimeError("Use a Colab or Kaggle runtime and run this from Python 3.11.")
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("CUDA on a Tesla T4 is required.")
    device = torch.device("cuda:0")
    value = torch.ones(8, 8, device=device, dtype=torch.float16)
    result = (value @ value).sum().item()
    if result != 512.0:
        raise RuntimeError("The FP16 CUDA smoke calculation returned an unexpected value.")
    free, total = torch.cuda.mem_get_info(device)
    nvidia = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free", "--format=csv,noheader"],
        text=True,
    ).strip()
    report = {
        "provider": provider, "python": platform.python_version(), "platform": platform.platform(),
        "gpu": torch.cuda.get_device_name(device), "cuda_build": torch.version.cuda,
        "compute_capability": torch.cuda.get_device_capability(device),
        "free_vram_bytes": free, "total_vram_bytes": total, "fp16_cuda_test": result,
        "nvidia_smi": nvidia,
        "versions": {
            package: importlib.metadata.version(package)
            for package in ("torch", "transformers", "peft", "accelerate", "huggingface-hub", "matplotlib")
        },
    }
    print(json.dumps(report, indent=2))
    return report


def frozen_dataset(data):
    hashes = {}
    for line in (data / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if line.strip():
            checksum, filename = line.split(maxsplit=1)
            hashes[filename.lstrip("*")] = checksum
    identity = {}
    ids = set()
    for filename, minimum in SPLIT_MINIMUM.items():
        path = data / filename
        checksum = sha256(path)
        if checksum != hashes.get(filename):
            raise ValueError(f"{path} does not match SHA256SUMS.")
        count = 0
        for row in iter_jsonl(path):
            row_id, message = row.get("id"), row.get("input")
            if not isinstance(row_id, str) or row_id in ids or not isinstance(message, str):
                raise ValueError(f"{path} contains an invalid or duplicate ID or an invalid message: {row_id!r}.")
            if schema_errors(row.get("output")) or not 30 <= len(message.split()) <= 120:
                raise ValueError(f"{path} contains invalid labels or word count: {row_id!r}.")
            ids.add(row_id)
            count += 1
        if count < minimum:
            raise ValueError(f"{path} has {count} rows. At least {minimum} are required.")
        identity[filename] = {"sha256": checksum, "rows": count}
    return identity


def prediction_paths(results, stage):
    return (
        results / f"{stage}_predictions.jsonl",
        results / f"{stage}_raw_predictions.jsonl",
        results / f"{stage}_metrics.json",
    )


def score_model(results, test, model, stage):
    predictions, raw, metrics = prediction_paths(results, stage)
    start = time.time()
    count = predict(model, test, predictions, raw, revision=BASE_REVISION if stage == "base" else None,
                    batch_size=PREDICTION_BATCH, device="cuda:0")
    metadata = test.parent.parent / "review" / "dataset_metadata.json"
    report = evaluate(test, predictions, raw, metadata if metadata.is_file() else None)
    if report["rows"] != count:
        raise RuntimeError("Predicted and scored row counts differ.")
    report["wall_seconds"] = time.time() - start
    write_json(metrics, report)
    return report


def read_or_none(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def file_hashes(paths):
    return {path.name: sha256(path) for path in paths}


def check_baseline(results, identity):
    baseline = read_or_none(results / "baseline_manifest.json")
    if baseline is None or baseline["identity"] != identity:
        return None
    paths = prediction_paths(results, "base")
    if any(not path.is_file() for path in paths) or file_hashes(paths) != baseline["files"]:
        return None
    if read_or_none(paths[-1])["rows"] != identity["data"]["test.jsonl"]["rows"]:
        return None
    return baseline


def write_comparison(results, base_report, tuned, identity):
    names = ("valid_json_share", "strict_schema_share", "field_f1", "exact_match")
    comparison = {
        "base_model": BASE_MODEL, "base_revision": BASE_REVISION, "data": identity["data"],
        "base": {name: base_report[name] for name in names},
        "finetuned": {name: tuned[name] for name in names},
        "delta_finetuned_minus_base": {name: tuned[name] - base_report[name] for name in names},
    }
    write_json(results / "comparison.json", comparison)
    headings = {
        "valid_json_share": "Valid raw JSON",
        "strict_schema_share": "Strict raw schema",
        "field_f1": "Micro field F1",
        "exact_match": "Exact match",
    }
    table = [
        "| Metric | Original Qwen3-0.6B | FP16 LoRA |",
        "|---|---:|---:|",
    ]
    table.extend(f"| {headings[name]} | {base_report[name]:.2%} | {tuned[name]:.2%} |" for name in names)
    failures = [{"model": "finetuned", **row} for row in tuned["error_examples"]]
    seen = {row["id"] for row in failures}
    failures.extend({"model": "base", **row} for row in base_report["error_examples"] if row["id"] not in seen)
    write_json(results / "error_analysis.json", {"examples": failures[:5]})
    train_rows = identity["data"]["train.jsonl"]["rows"]
    validation_rows = identity["data"]["validation.jsonl"]["rows"]
    test_rows = identity["data"]["test.jsonl"]["rows"]
    card = [
        "---", f"base_model: {BASE_MODEL}", "library_name: peft", "pipeline_tag: text-generation",
        "license: apache-2.0", "---", "", "# Hinglish grocery-support extraction",
        "", "FP16 LoRA adapter for a six-field structured extraction task using synthetic grocery-support messages.",
        f"The tokenizer and base weights use revision `{BASE_REVISION}`.",
        "", "## Training and data", "",
        f"Synthetic English and Hinglish messages span eight complaint intents and three sentiments. "
        f"The splits contain {train_rows:,} training, {validation_rows:,} validation and {test_rows:,} test rows.",
        f"Training uses one T4 with FP16, standard LoRA rank {CONFIG['rank']}, alpha {CONFIG['alpha']}, "
        f"dropout {CONFIG['dropout']}, and {CONFIG['epochs']} epochs of assistant-only loss.",
        "", "## Evaluation", "", *table, "",
        "The scores use one frozen synthetic test set with identical generation settings.",
        "", "## Use", "",
        "", "Load with the Digital Darwin Section B prediction command.",
        "", "```bash",
        "python predict.py --model-dir path/to/adapter --input test.jsonl --output preds.jsonl",
        "```", "", "## Limitations", "",
        "These synthetic scenarios approximate real messages. Entity boundaries, ambiguous intents, "
        "informal Romanization and numeric formatting may differ in live customer data.",
    ]
    (results / "adapter" / "README.md").write_text("\n".join(card) + "\n", encoding="utf-8")
    (results / "comparison.md").write_text("\n".join(table) + "\n", encoding="utf-8")


def verify_results(results, data, identity, baseline, trained, completed):
    """Recompute mandatory metrics and check provenance, model format and run order."""
    if baseline is None or not completed:
        raise ValueError("The baseline or trained artifacts failed checksum verification.")
    evidence = read_or_none(results / "training_evidence.json")
    history = read_or_none(results / "training_history.json")
    adapter = read_or_none(results / "adapter" / "adapter_config.json")
    final = read_or_none(results / "evaluation_manifest.json")
    if not all((evidence, history, adapter, final)):
        raise ValueError("The returned bundle is missing training or evaluation evidence.")
    if not baseline["completed_unix"] <= evidence["started_unix"] < evidence["finished_unix"] <= final["completed_unix"]:
        raise ValueError("Baseline, training and evaluation timestamps are out of order.")
    if evidence["steps"] <= 0 or not any(
        isinstance(point.get("loss"), (int, float)) and math.isfinite(point["loss"]) for point in history
    ):
        raise ValueError("No finite training loss and positive optimizer step count were recorded.")
    if evidence["config"] != CONFIG or "T4" not in evidence["gpu"]:
        raise ValueError("The training configuration or GPU differs from the expected run.")
    if (adapter.get("base_model_name_or_path"), adapter.get("revision"), adapter.get("r")) != (
        BASE_MODEL, BASE_REVISION, CONFIG["rank"]
    ):
        raise ValueError("Adapter metadata differs from the selected base revision or LoRA rank.")
    for stage in ("baseline", "train", "evaluate"):
        runtime = read_or_none(results / f"runtime_{stage}.json")
        if not runtime or runtime["provider"] not in {"Colab", "Kaggle"} or "T4" not in runtime["gpu"]:
            raise ValueError(f"Missing or inconsistent T4 runtime evidence for {stage}.")
        if not runtime["python"].startswith("3.11.") or runtime["fp16_cuda_test"] != 512.0:
            raise ValueError(f"Missing Python 3.11 or FP16 evidence for {stage}.")
    if final["identity"] != trained or final["files"] != file_hashes(prediction_paths(results, "finetuned")):
        raise ValueError("Adapter evaluation evidence does not match the training manifest.")
    recorded_comparison = read_or_none(results / "comparison.json")
    if recorded_comparison is None or recorded_comparison["data"] != identity["data"]:
        raise ValueError("Comparison evidence is missing or uses another dataset.")
    for stage in ("base", "finetuned"):
        predictions, raw, metrics = prediction_paths(results, stage)
        scores = evaluate(data / "test.jsonl", predictions, raw)
        reported = read_or_none(metrics)
        for name in ("valid_json_share", "strict_schema_share", "field_f1", "exact_match"):
            if scores[name] != reported[name] or scores[name] != recorded_comparison[stage][name]:
                raise ValueError(f"Recomputed {stage} value differs for {name}.")
    if (results / "loss_curve.png").read_bytes()[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("The loss curve is missing a valid PNG header.")
    print("Verified the test hashes, run sequence, frozen adapter and evidence, and recomputed metrics.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "baseline", "train", "evaluate", "verify"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    results, data = args.results_dir, args.data_dir
    if args.stage != "verify":
        os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        runtime = runtime_check()
        write_json(results / f"runtime_{args.stage}.json", runtime)
    if args.stage == "preflight":
        return

    source = Path(__file__).resolve().parent
    identity = {
        "data": frozen_dataset(data), "config": CONFIG,
        "generation": {"batch_size": PREDICTION_BATCH, "max_new_tokens": MAX_NEW_TOKENS, "sampling": False},
        "code": file_hashes([
            source / module for module in ("model_io.py", "predict.py", "evaluate.py", "train.py", "run_t4.py")
        ]),
    }
    baseline = check_baseline(results, identity)
    test = data / "test.jsonl"
    if args.stage == "baseline":
        if baseline is None:
            score_model(results, test, BASE_MODEL, "base")
            write_json(results / "baseline_manifest.json", {
                "identity": identity, "files": file_hashes(prediction_paths(results, "base")),
                "completed_unix": time.time(),
            })
        else:
            print("Verified existing full baseline against the frozen inputs.")
        return
    if baseline is None:
        raise RuntimeError("Complete and score the full original-model baseline first.")

    train_manifest = results / "training_manifest.json"
    training_started = results / "training_started.json"
    train_identity = {"identity": identity, "baseline": sha256(results / "baseline_manifest.json")}
    training_artifacts = [
        results / "adapter" / "adapter_model.safetensors", results / "adapter" / "adapter_config.json",
        results / "training_evidence.json", results / "training_history.json", results / "loss_curve.png",
    ]
    completed = read_or_none(train_manifest)
    complete = (
        completed is not None and completed["identity"] == train_identity
        and all(path.is_file() for path in training_artifacts)
        and file_hashes(training_artifacts) == completed["files"]
    )
    if args.stage == "verify":
        verify_results(results, data, identity, baseline, train_identity, complete)
        return
    if args.stage == "train":
        if complete:
            print("Verified existing FP16 LoRA adapter and training artifacts.")
            return
        prior = read_or_none(training_started)
        if prior is not None and prior != train_identity:
            raise RuntimeError("Existing checkpoints belong to another baseline or dataset. Select a fresh results directory.")
        if prior is None and any((results / "checkpoints").glob("checkpoint-*")):
            raise RuntimeError("Existing checkpoints have no matching training manifest. Select a fresh results directory.")
        write_json(training_started, train_identity)
        train(data / "train.jsonl", data / "validation.jsonl", results, resume=prior is not None)
        write_json(train_manifest, {"identity": train_identity, "files": file_hashes(training_artifacts)})
        return

    if not complete:
        raise RuntimeError("Complete and verify the FP16 LoRA run before adapter evaluation.")
    tuned = score_model(results, test, str(results / "adapter"), "finetuned")
    write_comparison(results, read_or_none(prediction_paths(results, "base")[-1]), tuned, identity)
    write_json(results / "evaluation_manifest.json", {
        "identity": train_identity, "files": file_hashes(prediction_paths(results, "finetuned")),
        "completed_unix": time.time(),
    })
    print(f"Saved adapter scores, comparison, and example failures under {results}.")


if __name__ == "__main__":
    main()
