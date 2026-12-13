# Controlled robustness training — verified validation evidence

Both matched arms completed 12 epochs. The frozen validation rule selected control epoch 7
and robust epoch 12. All 15 packaged artifacts passed size/SHA-256 checks; both histories,
the 3,900-row validation-only proxy, aggregate metric arithmetic and epoch selection were
independently checked. Both learning-curve figures were visually reviewed.

| Validation macro-F1 | Control | Robust |
|---|---:|---:|
| Full clean validation | 99.3273% | 99.4625% |
| Five-corruption proxy mean | 93.6607% | 99.0466% |

The corrupted-validation gain is 5.3859 percentage points; clean validation also increases
by 0.1352 points. Every one of the five corrupted conditions improves on validation.
These are validation findings; internal test and external comparisons are still pending.

Package SHA-256: `59dce134e9ec69bea6e59495ef9114f7c1b5b0dba8fdb64d0f66b525efdbd1fd`.
`review_artifact_hashes.json` describes the original 15 source artifacts; the additional
verification, interpretation and visual-review files were created locally afterward.
Checkpoint bytes and raw per-image validation predictions are intentionally absent. The
comparison runner verifies the selected Drive checkpoint hashes before inference.

- `control/`, `robust/`: histories, learning curves, selected validation metrics and summaries.
- `training_summary.json`: both selected checkpoint hashes and completed training status.
- `validation_proxy.csv`: deterministic validation-only sample.
- `verification_summary.json`: scope and findings of independent local verification.

Next: notebook cell 6, `RUN_INTERNAL_COMPARISON = True`; then cell 7 downloads the internal
review package. Cell 8 separately evaluates all four LungHist700 preprocessing variants.
See [the full result interpretation](../../CONTROLLED_ROBUSTNESS_TRAINING_V1_RESULT_TR.md).
