"""Predict one six-field extraction for each input, in source order."""

import argparse
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

from model_io import MAX_NEW_TOKENS, iter_jsonl, json_line, parse_prediction, prompt_for


def load_model(model_dir, revision, device):
    import torch
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError
    from peft import PeftConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    local_path = Path(model_dir)
    if local_path.is_dir():
        adapter = (local_path / "adapter_config.json").is_file()
    else:
        try:
            hf_hub_download(model_dir, "adapter_config.json", revision=revision)
        except EntryNotFoundError:
            adapter = False
        else:
            adapter = True

    config = PeftConfig.from_pretrained(model_dir, revision=revision) if adapter else None
    base_model = config.base_model_name_or_path if config else model_dir
    base_revision = config.revision if config else revision
    tokenizer = AutoTokenizer.from_pretrained(base_model, revision=base_revision, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(base_model, revision=base_revision, dtype=dtype)
    if adapter:
        model = PeftModel.from_pretrained(model, model_dir, revision=revision)
    return model.to(device).eval(), tokenizer


def generate(model, tokenizer, rows, device):
    import torch
    from transformers import GenerationConfig

    prompts = [prompt_for(tokenizer, row["input"]) for row in rows]
    prompts = tokenizer(
        prompts, return_tensors="pt", padding=True, add_special_tokens=False,
        return_attention_mask=True, return_token_type_ids=False,
    ).to(device)
    source_width = prompts["input_ids"].shape[1]
    settings = GenerationConfig(
        do_sample=False,
        max_new_tokens=MAX_NEW_TOKENS,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=model.generation_config.eos_token_id or tokenizer.eos_token_id,
        bos_token_id=model.generation_config.bos_token_id,
    )
    with torch.inference_mode():
        sequences = model.generate(**prompts, generation_config=settings, use_model_defaults=False)
    return tokenizer.batch_decode(sequences[:, source_width:], skip_special_tokens=True)


def predict(model_dir, input_path, output_path, raw_output_path=None, *, revision=None, batch_size=8, device=None):
    import torch

    output_path = Path(output_path)
    raw_output_path = Path(raw_output_path) if raw_output_path else output_path.with_suffix(".raw.jsonl")
    input_path = Path(input_path)
    distinct_paths = {path.resolve() for path in (input_path, output_path, raw_output_path)}
    if len(distinct_paths) != 3 or batch_size < 1:
        raise ValueError("Use three distinct files and a positive batch size.")
    device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    model, tokenizer = load_model(model_dir, revision, device)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = iter_jsonl(input_path)
    temp_paths = []
    count = 0
    try:
        with NamedTemporaryFile(dir=output_path.parent, mode="w", encoding="utf-8", delete=False) as normalized:
            temp_paths.append(Path(normalized.name))
            with NamedTemporaryFile(dir=raw_output_path.parent, mode="w", encoding="utf-8", delete=False) as raw:
                temp_paths.append(Path(raw.name))
                while batch := list(islice(rows, batch_size)):
                    for row in batch:
                        if not isinstance(row.get("id"), str) or not isinstance(row.get("input"), str):
                            raise ValueError(f"Input row {count + 1} in {input_path} requires string id and input.")
                    completions = generate(model, tokenizer, batch, device)
                    for row, text in zip(batch, completions, strict=True):
                        parsed = parse_prediction(text)
                        normalized.write(json_line({"id": row["id"], "output": parsed.output}))
                        raw.write(json_line({
                            "id": row["id"],
                            "raw_text": text,
                            "raw_json_valid": parsed.raw_json_valid,
                            "raw_schema_valid": parsed.raw_schema_valid,
                            "schema_errors": parsed.schema_errors,
                        }))
                        count += 1
        temp_paths[1].replace(raw_output_path)
        temp_paths[0].replace(output_path)
    finally:
        for path in temp_paths:
            path.unlink(missing_ok=True)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, help="Model or LoRA adapter folder or Hugging Face repository.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--raw-output")
    parser.add_argument("--revision")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda:0"))
    args = parser.parse_args()
    count = predict(
        args.model_dir, args.input, args.output, args.raw_output, revision=args.revision,
        batch_size=args.batch_size, device=args.device,
    )
    print(f"Wrote {count} predictions to {args.output}.")


if __name__ == "__main__":
    main()
