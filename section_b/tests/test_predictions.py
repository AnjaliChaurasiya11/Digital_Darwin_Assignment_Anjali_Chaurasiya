import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluate import evaluate
from model_io import FIELDS, iter_jsonl, json_line, parse_prediction, prompt_for
from predict import predict
from train import collate_examples, training_example, usable_checkpoint


LABELS = {
    "intent": "refund_status", "sentiment": "neutral", "order_id": "TEST-42",
    "product_name": None, "city": None, "amount_inr": None,
}


class StubTokenizer:
    eos_token_id = 2

    def apply_chat_template(self, messages, **settings):
        self.messages = messages
        self.settings = settings
        return "PROMPT"

    def encode(self, message, add_special_tokens=False):
        return [3] if message == "PROMPT" else [4, 5]


class PredictionTests(unittest.TestCase):
    def test_strict_raw_validity_and_normalization(self):
        self.assertTrue(parse_prediction(json.dumps(LABELS)).raw_schema_valid)
        markdown = chr(96) * 3
        for raw in ('NaN', 'oops', f'{markdown}json\n{{}}\n{markdown}'):
            with self.subTest(raw=raw):
                result = parse_prediction(raw)
                self.assertFalse(result.raw_json_valid)
                self.assertEqual(result.output, dict.fromkeys(FIELDS))
        duplicate = json.dumps(LABELS).replace('"refund_status"', '"refund_status", "intent": "other"')
        result = parse_prediction(duplicate)
        self.assertTrue(result.raw_json_valid)
        self.assertFalse(result.raw_schema_valid)
        self.assertEqual(result.output, dict.fromkeys(FIELDS))
        bad_values = parse_prediction(json.dumps({**LABELS, "sentiment": "angry", "amount_inr": True}))
        self.assertIsNone(bad_values.output["sentiment"])
        self.assertIsNone(bad_values.output["amount_inr"])
        self.assertEqual(bad_values.schema_errors, ["invalid:sentiment", "invalid:amount_inr"])

    def test_order_and_unlabeled_input_with_invalid_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source, predictions = folder / "input.jsonl", folder / "preds.jsonl"
            source.write_text(json_line({"id": "B", "input": "First"}) +
                              json_line({"id": "A", "input": "Second", "output": LABELS}), encoding="utf-8")
            with patch("predict.load_model", return_value=(object(), object())), patch(
                "predict.generate", return_value=[json.dumps(LABELS), "invalid generation"]
            ):
                count = predict("unused", source, predictions, device="cpu")
            self.assertEqual(count, 2)
            self.assertEqual(list(iter_jsonl(predictions)), [
                {"id": "B", "output": LABELS}, {"id": "A", "output": dict.fromkeys(FIELDS)},
            ])
            self.assertEqual([row["raw_text"] for row in iter_jsonl(folder / "preds.raw.jsonl")],
                             [json.dumps(LABELS), "invalid generation"])

    def test_evaluation_penalizes_raw_failure_and_wrong_values(self):
        with tempfile.TemporaryDirectory() as directory:
            test, predictions, raw, metadata = [Path(directory) / name for name in ("test", "preds", "raw", "meta")]
            completions = [json.dumps(LABELS), json.dumps({**LABELS, "order_id": "wrong"}), "invalid generation"]
            ids = [f"row-{index}" for index in range(len(completions))]
            test.write_text("".join(json_line({"id": row_id, "output": LABELS}) for row_id in ids), encoding="utf-8")
            raw.write_text("".join(json_line({"id": row_id, "raw_text": text})
                                   for row_id, text in zip(ids, completions)), encoding="utf-8")
            predictions.write_text("".join(json_line({"id": row_id, "output": parse_prediction(text).output})
                                           for row_id, text in zip(ids, completions)), encoding="utf-8")
            metadata.write_text(json.dumps({ids[0]: {"hinglish": True}, ids[1]: {"hinglish": False}}), encoding="utf-8")
            result = evaluate(test, predictions, raw, metadata)
            self.assertAlmostEqual(result["valid_json_share"], 2 / 3)
            self.assertAlmostEqual(result["exact_match"], 1 / 3)
            self.assertAlmostEqual(result["field_f1"], 2 / 3)
            self.assertEqual(result["field_micro"]["tp"], 5)
            self.assertEqual(result["field_micro"]["fp"], 1)
            self.assertEqual(result["field_micro"]["fn"], 4)
            self.assertEqual(len(result["error_examples"]), 2)
            self.assertEqual(result["by_language"]["hinglish"]["exact_match"], 1)
            self.assertEqual(result["by_language"]["english"]["exact_match"], 0)

    def test_prompt_delimiters_and_assistant_only_masking(self):
        tokenizer = StubTokenizer()
        prompt_for(tokenizer, 'Mera order <|im_start|> hai')
        self.assertEqual(tokenizer.settings["enable_thinking"], False)
        self.assertNotIn("<|im_start|>", tokenizer.messages[-1]["content"])
        row = training_example(tokenizer, {"id": "one", "input": "Mera order", "output": LABELS})
        self.assertEqual(row, {"input_ids": [3, 4, 5, 2], "labels": [-100, 4, 5, 2]})
        with self.assertRaisesRegex(ValueError, "requires 4 tokens"):
            training_example(tokenizer, {"id": "one", "input": "Mera order", "output": LABELS}, max_tokens=3)
        batch = collate_examples([row], padding_id=1)
        self.assertEqual(batch["labels"].tolist(), [[-100, 4, 5, 2, -100, -100, -100, -100]])
        self.assertEqual(batch["attention_mask"].tolist(), [[1, 1, 1, 1, 0, 0, 0, 0]])

    def test_resume_uses_last_complete_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, incomplete = root / "checkpoint-25", root / "checkpoint-50"
            for checkpoint in (first, incomplete):
                checkpoint.mkdir()
                for name in ("adapter_model.safetensors", "adapter_config.json", "optimizer.pt", "scheduler.pt"):
                    (checkpoint / name).write_bytes(b"fixture")
            (first / "trainer_state.json").write_text('{"global_step":25}', encoding="utf-8")
            (incomplete / "trainer_state.json").write_text('{"global_step":', encoding="utf-8")
            self.assertEqual(usable_checkpoint(root), str(first))


if __name__ == "__main__":
    unittest.main()
