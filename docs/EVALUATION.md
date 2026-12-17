# Reproducible evaluation protocol

The README distinguishes reproducible classical-classifier studies from historical neural/explanation claims. The source-family holdout and template-grouped nine-class studies publish their own protocols, hashes and reports; their scopes differ and neither validates the bundled neural checkpoints. Those historical checkpoint-specific accuracy and explanation claims still lack equivalent frozen held-out evidence. See the README for the current study commands and results.

## Required evidence for a model result

1. Record the dataset version and SHA-256, source licenses, label mapping, and the exact train/validation/test membership. Keep duplicate or near-duplicate messages and all variants from one source in the same split.
2. Choose the checkpoint using training and validation data only. Freeze the model, tokenizer, threshold, and generation settings before examining the test split.
3. Save one prediction per test item as UTF-8 CSV with `true_label,predicted_label` columns. Keep stable item IDs in an additional column so the predictions can be audited. Do not publish personal messages without permission.
4. Score the frozen file with:

   ```bash
   python evaluation/evaluate_predictions.py held_out_predictions.csv --output evaluation.json
   ```

   The script reports accuracy, macro F1, per-class precision/recall/F1 and a confusion matrix. The default label universe is `evaluation/labels.json`; use `--labels your_labels.json` for another task (for example a binary export). Supply an ordered JSON array of unique, nonempty label strings; absent classes remain in the macro-F1 denominator. CSV rows must match the header width, including any metadata columns, and malformed quoting is rejected. Invalid input does not replace an existing report. Reports record SHA-256 hashes of the exact prediction and label-file snapshots used for scoring, even if the paths change during evaluation. Record the command, Python/package versions, model checkpoint hash, and date alongside `evaluation.json`.

   To verify exact test-set coverage, save the frozen split's IDs as a nonempty JSON array of unique strings (for example `["item-1", "item-2"]`) and include a `sample_id` column in the predictions CSV.

   ```bash
   python evaluation/evaluate_predictions.py held_out_predictions.csv --expected-ids test-ids.json --output evaluation.json
   ```

   Coverage is order-independent. Missing, repeated, blank or unexpected IDs cause validation to fail before publication. The report includes `expected_ids_sha256` for the exact ID file used. This checks membership only. Use `--reference` instead to check labels as well. With neither flag the scorer accepts the existing two-column format.
5. Review explanation quality separately with a blinded human rubric for factual grounding, label consistency, and unsupported claims. Classification accuracy alone does not establish explanation faithfulness.

The checked-in BERT `config.json` contains generic `LABEL_0` through `LABEL_8`; the demo's class mapping must be retained with any exported predictions. The short examples in the demo are a smoke check, not a test set.

## Paired prediction audit

Freeze a UTF-8 CSV containing only `sample_id,true_label` from the reviewed split
before inference. Record its SHA-256 separately. Avoid deriving truth from either
prediction export. A hash identifies the bytes used, but cannot establish that
the reference is trustworthy. Keep holdout results separate from model selection.

Use `--reference truth.csv` for one export or add `--baseline baseline.csv`
for two. Both prediction files need `sample_id,true_label,predicted_label`.
Extra metadata columns are allowed in predictions. IDs and labels match exactly,
including case and whitespace. Each export must cover every reference ID once
and agree with its label. Rows may be shuffled. A mismatch aborts before the
report is replaced. The reference already defines membership, so the CLI rejects
combining it with `--expected-ids`.

### Synthetic check

Run from the repository root with a POSIX shell. This two-row example exercises
reporting only and contains no model results.

```bash
trial=$(mktemp -d)
printf 'sample_id,true_label\na,fraud\nb,legitimate\n' > "$trial/truth.csv"
printf 'sample_id,true_label,predicted_label\na,fraud,legitimate\nb,legitimate,legitimate\n' > "$trial/baseline.csv"
printf 'sample_id,true_label,predicted_label\nb,legitimate,fraud\na,fraud,fraud\n' > "$trial/candidate.csv"
python evaluation/evaluate_predictions.py "$trial/candidate.csv" \
  --reference "$trial/truth.csv" --baseline "$trial/baseline.csv" \
  --labels evaluation/binary_labels.json --output "$trial/paired.json"
```

Both runs score 1/2 on accuracy. The candidate fixes the fraud example but
introduces a false positive on the legitimate one. Check the candidate metrics
at the top level and the earlier scores under `comparison.baseline`.
`comparison.delta` reports candidate minus baseline for accuracy and macro F1.
For each true class, `comparison.by_true_label` partitions its support into
`both_correct`, `fixed`, `regressed` and `both_wrong`. The last category includes
changes between two different wrong predictions. Zero-support classes remain in
macro F1. The report includes `reference_sha256` and, in paired mode,
`baseline_sha256`, without exporting sample IDs or messages.

The scorer joins by ID with dictionaries. For N samples, K labels and B total
input bytes, expected time is O(B + K²) and memory is O(B + N + K²), including
snapshots and confusion matrices. The counts describe this split only. They
do not measure statistical significance or performance on unseen sources.
