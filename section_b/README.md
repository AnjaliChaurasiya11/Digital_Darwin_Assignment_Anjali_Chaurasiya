# Section B · Hinglish extraction

This pipeline extracts a complaint intent, sentiment, order ID, product, city and INR amount. It uses Qwen3-0.6B for the original-model run and trains a separate FP16 LoRA adapter on a free Colab or Kaggle T4. The [dataset guide](DATASET.md) describes generation, held-out scenario families, the candidate review and the split freeze.

## Install and test

Run these from `section_b/` with Python 3.11. The first command selects the CPU-only wheel for local verification. The [T4 notebook](notebooks/Digital_Darwin_T4.ipynb) installs the CUDA 12.6 wheel of the same PyTorch release inside its isolated Python 3.11 environment.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
```

Masked attention lives in [scratch.py](scratch.py). The implementation accumulates FP16/BF16 dot products in FP32 for stability and gives zero output to fully masked queries. Unit tests compare masking and outputs with the PyTorch reference, check gradients and exercise the evaluation contract. The four numerical questions are in [answers.md](answers.md). The selected model revision and compatibility references are the [Qwen model card](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca), [Transformers release](https://pypi.org/project/transformers/4.57.6/), [PEFT release](https://pypi.org/project/peft/0.18.1/) and [PyTorch wheels](https://pytorch.org/get-started/previous-versions/#v280).

## Train and transfer evidence

1. Sign in to [Colab](https://colab.research.google.com/) or [Kaggle](https://www.kaggle.com/code), open the notebook and select a free T4. Run Cells 1–2 and confirm that the output identifies a T4 and **Training Python: 3.11.x**. Cell 1 also shows the CUDA availability reported by the notebook kernel and available/total VRAM. Cell 4 verifies CUDA and FP16 using the pinned Python 3.11 environment.
2. After the review verifier accepts at least 100 candidate dispositions, create `section_b_t4_inputs.zip` as described in [DATASET.md](DATASET.md). Upload this ZIP through Cell 3 in Colab. On Kaggle, attach it to the notebook as a private input. Check the three `Verified <split>` SHA256 lines. Use a persistent work folder if training must survive runtime disconnects.
3. Run Cell 4 to install pins and check dependencies, CUDA and FP16. Run Cell 5 and keep its original-model predictions, metrics and baseline manifest. Cell 6 requires the complete baseline for the same frozen dataset and code. It trains on the train split and uses the validation split to select the best-loss checkpoint. After a disconnect, reconnect to the same T4 runtime type and work folder, rerun setup, rerun Cell 5 to verify the saved baseline, and rerun Cell 6 to resume.
4. Run Cell 7 to generate predictions from the saved adapter and download the private `section_b_t4_results.zip`. It includes genuine metrics and examples, raw generations, the adapter, the measured loss curve, and runtime/training evidence. Resumable checkpoints remain in the runtime work folder. If the run stops, report the cell number and last visible error and keep the available output directory for recovery.
5. Extract the returned ZIP into a separate folder and independently recompute the test metrics against the reviewed data.

```bash
python run_t4.py verify --data-dir data_frozen --results-dir extracted_results
```

The same cloud stages are available through `run_t4.py preflight`, `baseline`, `train` and `evaluate`. Training uses rank 16, alpha 32, dropout 0.05, learning rate 1e-4 and two epochs. Prompt and padding labels are masked, and the answer and EOS contribute to the loss. Training fails clearly if any complete example exceeds the 768-token limit. The model chat template disables thinking mode. Results include real trainer history and configuration.

## Predict

```bash
python predict.py --model-dir MODEL_PATH --input test.jsonl --output preds.jsonl
```

`MODEL_PATH` accepts a local model, a local LoRA adapter, or a Hugging Face repo. The adapter configuration identifies the base model and revision. The script preserves IDs and ordering and accepts rows with or without ground-truth `output`. It records original text separately in `preds.raw.jsonl`. Invalid JSON and duplicate keys produce six null fields in the normalized row. For a JSON object with individually invalid or missing fields, valid values are preserved and invalid or missing fields become null. Extra fields are dropped from the normalized row. The raw record keeps the original response and exact reasons for validity failures.

The two model runs use the identical prompt, greedy decoding, FP16, 128 generated tokens and frozen test checksums. Raw syntax validity counts JSON objects and other syntactically valid JSON values. Strict validity additionally requires exactly the six fields, legal category values and types, finite numeric amounts, and no duplicate keys. Invalid raw schema submissions receive zero correct fields and zero exact match. Micro F1 pools non-null `(row, field, value)` pairs across fields. A wrong non-null value adds one false positive and one false negative. A null/null match adds no F1 pair. Exact match requires all six fields, including nulls, to match. Comparison normalizes Unicode NFC and whitespace, folds case outside of order IDs, and compares numeric amounts as decimals. Language diagnostics use the independent synthetic generation tags when they are available.

Reproduce an individual score from its predictions and raw sidecar.

```bash
python evaluate.py --test data/test.jsonl --predictions preds.jsonl --raw-predictions preds.raw.jsonl --output metrics.json
```

## Evaluation results

| Metric | Original Qwen3-0.6B | FP16 LoRA adapter |
|---|---:|---:|
| Valid raw JSON | 3.50% | 100.00% |
| Strict raw schema | 3.50% | 99.50% |
| Micro field F1 | 7.09% | 97.27% |
| Exact match | 0.50% | 87.00% |

All metrics were recomputed from both models' predictions and raw outputs on the same frozen 200-row test set. Training reached 188 optimizer steps and two epochs on a Colab Tesla T4 with FP16 and Python 3.11.14. The checkpoint history contains 37 training-loss and seven validation-loss entries. The final export resumed from checkpoint 188 after a plotting-backend error. Its zero-new-step summary is export evidence. The [loss curve](results/loss_curve.png) uses the original checkpoint history.

| Held-out example | Expected | Prediction | Observed error |
|---|---|---|---|
| TE-0166 | neutral sentiment | null | Invalid sentiment value for an otherwise structured cancellation. |
| TE-0063 | missing_item | late_delivery | The text says both bags arrived but a billed item was absent. |
| TE-0019 | positive sentiment | negative | The cancellation request includes praise and thanks. |
| TE-0062 | missing_item | other | The model missed the specific missing-item intent. |
| TE-0080 | missing_item | other | The model used the generic intent for a missing item. |

[Raw examples and expected labels](results/error_analysis.json) contain the full rows. The holdout is synthetic with grouped scenario families. These metrics measure performance on that holdout. After the authorized Hugging Face publication, repeat the prediction command with the published adapter ID to verify remote loading.
