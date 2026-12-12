# Section B dataset

The generator uses seeded scenario families and explicit slots for four optional entities. It builds exactly 1,500 training, 200 validation and 200 test rows. The eight intents, three sentiments, optional fields and language styles are represented in all splits. No customer records or personal information were used.

## Reproduce draft data

From `section_b/` in Python 3.11, use a fresh output directory so the candidate’s reviewed release remains intact.

```powershell
python generate_dataset.py --seed 42 --data generated_data --review generated_review
python validate_dataset.py --data generated_data --metadata generated_review/dataset_metadata.json
```

Each row has exactly `id`, `input` and `output`. The six labels come from the scenario’s primary complaint, the chosen tone, and any order ID, product, city or INR amount actually placed in the text. Missing entities are JSON null. Approximate Hinglish coverage means 40% code-mixed messages per split at generation. The independent Romanized Hindi lexicon estimated 40.6%, 42.0% and 40.0% respectively. The mixed messages contain both English and Romanized Hindi, with estimated mean Hindi lexicon-token shares of 54.9%, 47.3% and 46.6%. These heuristics measure surface tokens and can misclassify shared words.

The split key is complaint intent plus distinct scenario variant. Introductory complaint, sentiment and context wording are held out by split. Validation checks exact duplicates, masked cross-split 4-gram similarity, repeated scenario-family IDs, message length, output shape, enums and whether labeled entity strings or numeric amounts appear in the original text. The draft has no exact duplicates and maximum cross-split masked Jaccard of 0.2816. The deliberately templated data remain an approximation of natural conversations. Real traffic can contain more varied discourse, multiple intents, implicit amounts and irregular Romanization.

## Verify candidate review and freeze

The workbook draws 80 training, 16 validation and 16 test samples. Sampling stratifies by intent, language and split, and covers all sentiments and optional-entity nulls. A candidate reviews the issued workbook against the messages. The verifier reconciles every ID, source cell and disposition, accepts corrected labels only with evidence in the message, and requires at least 100 rows explicitly approved or corrected.

```powershell
python review_dataset.py review/outputs/candidate/Section_B_Manual_Review.xlsx --check-template
python review_dataset.py review/returned/Section_B_Manual_Review_Returned.xlsx --output data_frozen
python validate_dataset.py --data data_frozen --metadata review/dataset_metadata.json
python package_t4_inputs.py --frozen data_frozen
```

The first command validates the issued packet and should report `Unreviewed` for all 112 rows. The second uses the actual returned workbook, regenerates the three datasets to a separate directory and saves `SHA256SUMS`, `REVIEW_SUMMARY.json` and `REVIEW_AUDIT.jsonl`. Blank and unresolved rows contribute no approval. The final command checks that the dataset has been frozen with at least 100 verified decisions and builds the private notebook input ZIP. The ZIP contains datasets and runnable code. Candidate comments and the returned workbook remain internal working evidence.
