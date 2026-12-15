# Frozen source-only models: CRC external comparison

**Complete and numerically verified, 15 December 2026.** The package is correct and contains
the entire declared cohort: 1,974 images, comprising 1,233 adenocarcinoma and 741 normal mucosa.
Other 5,206 source categories remain excluded by the previously frozen ground-truth inventory.
All 26 model outputs remain active; no organ is supplied.

| Primary native26 metric | Original historical | Matched control | Stain augmentation |
|---|---:|---:|---:|
| Accuracy | 20.5674% | 10.1317% | 16.8693% |
| Macro-F1, two supported true leaves | 29.3846% | 16.1921% | 25.3622% |
| Balanced accuracy | 18.0794% | 8.9988% | 15.0384% |
| Correct / 1,974 | 406 | 200 | 333 |
| Predictions outside colon labels | 1,566 | 1,774 | 1,633 |

![Primary unrestricted predictions](primary_native26_comparison.png)

Stain augmentation improves the matched additional-training control by 6.7376 percentage
points, but remains 3.6981 points below the original model. It does not resolve source shift.
The paired table has 158 stain-only correct versus 25 control-only correct images, with
175 both correct and 1,616 both wrong. Patient IDs were not validated, so no patient-wise
uncertainty estimate or population-level causal claim is made from these paired counts.

The conditional colon2 diagnostic is stored separately in the raw metrics. Its 87.3354%
stain-arm accuracy is **not** unrestricted-model performance and does not replace the primary
16.8693% result. The eligible truth labels are known training labels; out-of-colon model
predictions remain errors rather than evidence of unknown-label input.

## Verification

[verification_summary.json](verification_summary.json) records 37 artifact hashes, all 3,948
new native probability vectors/CSV rows, 16 arm-bound chunks, original image identities,
all primary/conditional per-class metrics and paired correctness counts. The eight review paths
match the pre-inference sample manifest. A representative image card was visually inspected;
this is not an expert pathology review of all images.

![Frozen review sample 01, including the new models' errors](review_panels/sample_01.png)

Raw model weights and source images were not re-executed locally. Their identities are bound
by the pinned runtime contract and recorded checkpoint hashes. Model-state invariance is a
runtime assertion, not a local replay. Imported source files are byte-preserved; their original
manifest is [source_hash_manifest.json](source_hash_manifest.json).

[Overall interpretation](../../SOURCE_ONLY_STAIN_COMPARISON_V1_RESULT_TR.md).
