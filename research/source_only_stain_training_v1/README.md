# Source-only stain training v1: preparation evidence

Date: 14 December 2026. **Preparation only: the real experiment has not trained.**

The local Python 3.10 run opened one deterministic **training** image from each of the 26
classes. It produced seven contact sheets covering four fixed color variants and one sampled
style. The 12 H&E examples receive the color policy; the other 14 examples have exactly zero
mean RGB change under the stain-only policy. No test or external image was opened.

The preview shows intensity/color changes at the same spatial coordinates. Existing stretched
border artifacts visible in some source images are already present in the originals; this
operation does not remove them. Visual inspection is implementation quality control, not a
pathologist's confirmation of label preservation, segmentation or model performance.

The full seven-sheet preview remains in `artifacts/source_only_stain_preview_v1/` locally and
will be regenerated in Drive by notebook cell 3. Three representative sheets are retained here;
the CSV records all 26 preview paths and the JSON binds the configuration, split and source bytes.

![MRI unchanged; breast histology color variations](stain_preview_02.png)

![Pap unchanged; colon histology color variations](stain_preview_04.png)

![Lung and lymphoma color variations](stain_preview_06.png)

Infrastructure tests use synthetic tiny-model fixtures and intentionally absent test images to
verify train/validation isolation and bitwise-equal interrupted/resumed training. A separate
real ResNet18 construction test checks the 8,407,066-parameter trainable scope and frozen early
BatchNorm behavior. These are software checks, not new accuracy results.

**Verification:** 7 new focused tests and 7 historical controlled-robustness regression tests
passed under local Python 3.10. All five notebook code cells compile; all 12 dependency pins
match the current files. The real Drive checkpoint/GPU preflight remains a Colab action.

[Design, selection rule and Colab instructions](../../docs/SOURCE_ONLY_STAIN_TRAINING.md).

Next: real T4 preflight, inspect previews, run both 6-epoch training arms, return the evidence ZIP.
Only then freeze the selected checkpoints and prepare the separate test/external comparison.
