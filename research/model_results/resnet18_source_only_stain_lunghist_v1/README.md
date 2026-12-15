# Frozen source-only models: LungHist700 external comparison

**All four declared variants completed and numerically verified, 15 December 2026.** Each
variant retains all 691 images from 45 patients, with 280 adenocarcinoma, 151 normal and
260 squamous-cell examples. Prediction is unrestricted across all 26 original model classes.

| Input protocol | Original accuracy | Control accuracy | Stain accuracy |
|---|---:|---:|---:|
| Full-image resize | 10.2750% | 6.6570% | 13.0246% |
| Central square | 16.0637% | 15.0507% | 23.0101% |
| Five fixed crops, mean logits | 27.7858% | 24.4573% | 37.6266% |
| Full image plus five crops, mean logits | 25.6151% | 21.5630% | 34.5876% |

![All four primary native26 protocols](external_before_after_comparison.png)

The x-axis positions 0–3 correspond to the four table rows in order. All protocols are shown;
the most favorable one is not substituted for the full-image protocol. Stain augmentation
improves both primary accuracy and macro-F1 over the matched control and historical model
under all four protocols. Absolute accuracy remains limited: the five-crop result is 260/691
correct, versus 169/691 for the control and 192/691 historically. The data do not establish
successful generalization across laboratories or a 70% external result.

The historical model is context; the paired matched comparison evaluates the intervention.
Restricted lung3 diagnostics remain secondary, not headline model performance. The source
cohort was already inspected previously, making this follow-up exploratory.

## Verification

[verification_summary.json](verification_summary.json) records all 93 source artifact hashes,
5,528 new prediction rows, eight model/variant results, 12 comparison-table rows, 45-patient
coverage and 48 independently reproduced patient-cluster bootstrap intervals (1,000 replicates
per variant). Chunk contents, native26 probability argmax/confidence, frozen patient/image
identities, per-class and subgroup metrics, and native paired correctness counts were checked.

The comparison plot was visually inspected. All image bytes and model weights were not
re-inferred locally; hashes and state invariance are runtime evidence from the pinned evaluator.
The source ZIP and [source_hash_manifest.json](source_hash_manifest.json) retain the original
artifact boundary. All imported prediction/chunk evidence is preserved here.

[Overall interpretation](../../SOURCE_ONLY_STAIN_COMPARISON_V1_RESULT_TR.md).
