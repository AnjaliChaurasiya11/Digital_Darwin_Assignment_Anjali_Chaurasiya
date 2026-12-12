"""Train Qwen3-0.6B with supervised FP16 LoRA on one CUDA device."""

import argparse
import json
import time
from pathlib import Path

from evaluate import write_json
from model_io import BASE_MODEL, BASE_REVISION, FIELDS, iter_jsonl, prompt_for, schema_errors


MAX_TOKENS = 768
SEED = 42
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
CONFIG = {
    "base_model": BASE_MODEL, "base_revision": BASE_REVISION,
    "sequence_limit": MAX_TOKENS, "seed": SEED, "rank": 16, "alpha": 32, "dropout": 0.05,
    "epochs": 2, "train_micro_batch": 2, "eval_micro_batch": 4,
    "gradient_accumulation": 8, "learning_rate": 1e-4,
    "gradient_checkpointing": True, "fp16": True, "bf16": False,
}


def training_example(tokenizer, row, max_tokens=MAX_TOKENS):
    answer = row.get("output")
    if not isinstance(row.get("input"), str) or schema_errors(answer):
        raise ValueError(f"Invalid training row {row.get('id')!r}.")
    target = json.dumps({field: answer[field] for field in FIELDS}, ensure_ascii=False, allow_nan=False)
    target = target.replace("<", "\\u003c")
    prompt_tokens = tokenizer.encode(prompt_for(tokenizer, row["input"]), add_special_tokens=False)
    target_tokens = tokenizer.encode(target, add_special_tokens=False) + [tokenizer.eos_token_id]
    token_count = len(prompt_tokens) + len(target_tokens)
    if token_count > max_tokens:
        raise ValueError(f"{row.get('id')!r} requires {token_count} tokens, above {max_tokens}.")
    return {
        "input_ids": prompt_tokens + target_tokens,
        "labels": [-100] * len(prompt_tokens) + target_tokens,
    }


def collate_examples(rows, padding_id):
    import torch

    target_width = ((max(len(row["input_ids"]) for row in rows) + 7) // 8) * 8
    features = {"input_ids": [], "attention_mask": [], "labels": []}
    for row in rows:
        width = len(row["input_ids"])
        padding = target_width - width
        features["input_ids"].append(row["input_ids"] + [padding_id] * padding)
        features["attention_mask"].append([1] * width + [0] * padding)
        features["labels"].append(row["labels"] + [-100] * padding)
    return {name: torch.tensor(values, dtype=torch.long) for name, values in features.items()}


def save_loss_curve(history, output):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4))
    for key, label, marker in (("loss", "Train", ""), ("eval_loss", "Validation", "o")):
        points = [(entry["step"], entry[key]) for entry in history if key in entry]
        if points:
            steps, losses = zip(*points)
            axis.plot(steps, losses, label=label, marker=marker, linewidth=1.6)
    axis.set(xlabel="Optimizer step", ylabel="Token cross-entropy loss", title="Qwen3-0.6B LoRA training")
    axis.grid(alpha=0.2)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)


def usable_checkpoint(directory):
    required = ("adapter_model.safetensors", "adapter_config.json", "optimizer.pt", "scheduler.pt", "trainer_state.json")
    checkpoints = [
        path for path in directory.glob("checkpoint-*")
        if path.is_dir() and path.name.removeprefix("checkpoint-").isdigit()
    ]
    for path in sorted(checkpoints, key=lambda item: int(item.name.split("-")[-1]), reverse=True):
        files = [path / name for name in required]
        if all(file.is_file() and file.stat().st_size for file in files):
            try:
                metadata = json.loads(files[-1].read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(metadata, dict) and metadata.get("global_step") == int(path.name.split("-")[-1]):
                return str(path)
    return None


def train(train_path, validation_path, results_dir, resume=False):
    from functools import partial

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Training requires the Colab or Kaggle Tesla T4 session.")
    set_seed(SEED)
    results = Path(results_dir)
    results.mkdir(parents=True, exist_ok=True)
    checkpoints = results / "checkpoints"
    last_checkpoint = usable_checkpoint(checkpoints) if resume else None
    torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION, padding_side="right")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    training = [training_example(tokenizer, row) for row in iter_jsonl(train_path)]
    validation = [training_example(tokenizer, row) for row in iter_jsonl(validation_path)]
    if not training or not validation:
        raise ValueError("Training and validation splits must both contain examples.")
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, revision=BASE_REVISION, dtype=torch.float16)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=CONFIG["rank"], lora_alpha=CONFIG["alpha"],
        lora_dropout=CONFIG["dropout"], target_modules=list(LORA_TARGETS), bias="none",
    ), revision=BASE_REVISION)
    trainable, total = model.get_nb_trainable_parameters()
    trainer = Trainer(
        model=model, processing_class=tokenizer, train_dataset=training, eval_dataset=validation,
        data_collator=partial(collate_examples, padding_id=tokenizer.pad_token_id),
        args=TrainingArguments(
            output_dir=str(checkpoints), num_train_epochs=CONFIG["epochs"],
            per_device_train_batch_size=CONFIG["train_micro_batch"],
            per_device_eval_batch_size=CONFIG["eval_micro_batch"],
            gradient_accumulation_steps=CONFIG["gradient_accumulation"],
            learning_rate=CONFIG["learning_rate"], fp16=True, bf16=False, tf32=False,
            gradient_checkpointing=CONFIG["gradient_checkpointing"],
            gradient_checkpointing_kwargs={"use_reentrant": False},
            warmup_ratio=0.03, eval_strategy="steps", eval_steps=25,
            save_strategy="steps", save_steps=25, save_total_limit=2, logging_steps=5,
            load_best_model_at_end=True, metric_for_best_model="eval_loss",
            prediction_loss_only=True, seed=SEED, data_seed=SEED, report_to="none",
        ),
    )
    started_at = time.time()
    result = trainer.train(resume_from_checkpoint=last_checkpoint)
    if not trainer.state.log_history or not any("loss" in item for item in trainer.state.log_history):
        raise RuntimeError("Training finished without a recorded loss series.")
    adapter = results / "adapter"
    trainer.model.config.use_cache = True
    trainer.save_model(str(adapter))
    tokenizer.save_pretrained(adapter)
    write_json(results / "training_history.json", trainer.state.log_history)
    save_loss_curve(trainer.state.log_history, results / "loss_curve.png")
    evidence = {
        "config": CONFIG, "train_examples": len(training), "validation_examples": len(validation),
        "maximum_training_tokens": max(len(row["input_ids"]) for row in training),
        "trainable_parameters": trainable, "model_parameters": total,
        "gpu": torch.cuda.get_device_name(0), "cuda_build": torch.version.cuda,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "steps": trainer.state.global_step, "trainer_summary": result.metrics,
        "resumed_from": Path(last_checkpoint).name if last_checkpoint else None,
        "started_unix": started_at, "finished_unix": time.time(),
    }
    write_json(results / "training_evidence.json", evidence)
    print(f"Saved adapter and actual loss evidence under {results}.")
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    train(args.train, args.validation, args.results_dir, args.resume)


if __name__ == "__main__":
    main()
