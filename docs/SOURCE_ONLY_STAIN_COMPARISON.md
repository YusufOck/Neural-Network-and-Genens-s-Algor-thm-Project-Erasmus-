# Frozen source-only stain models: comparison workflow

Prepared 15 December 2026. **All three actual Colab comparisons are now complete and their
returned packages were numerically verified.** See the [complete outcome record](../research/SOURCE_ONLY_STAIN_COMPARISON_V1_RESULT_TR.md).
The instructions below document the completed workflow; no repeat run is needed.

[Open the comparison notebook in Colab](https://colab.research.google.com/github/YusufOck/Neural-Network-and-Genens-s-Algor-thm-Project-Erasmus-/blob/main/notebooks/resnet18_source_only_stain_comparison_colab.ipynb).

## Why another high validation score is insufficient

The recorded 99.74% validation accuracy concerns the same Multi Cancer source distribution
used to develop the model. The downloaded source was already augmented. Known-family grouping
reduces identified duplication across partitions, but missing patient/slide IDs prevent a
guarantee of complete patient/source independence. Heterogeneous acquisition and modality
features can also simplify classification within the collection. A high score is a measured
benchmark result; it is not evidence that the model works equally well on another laboratory's
images, identifies disease for the right reason, or establishes a general diagnostic advance.

The next evidence is a matched evaluation under independent-source shift. It is not a procedure
for lowering a score to look plausible, choosing a convenient cohort, or replacing unrestricted
prediction with a supplied organ. All declared eligible images and input protocols are retained.

## Frozen weights and common inference

The [verified training record](../research/model_results/resnet18_source_only_stain_training_v1/README.md)
fixes control epoch 2 and stain epoch 5 before comparison. The actual Drive files must match:

| Arm | SHA-256 |
|---|---|
| Control | `03adad9e0fa961e897486377ddcf59ae38562606727091a198166f2654fc892e` |
| Stain | `900ba8305e0583c6ca200e9946bda45d0ae659ef46d6a8e72a763625f396157e` |

Both use the same 26-label order, RGB/ImageNet transform and unrestricted argmax. No training,
organ input, new architecture, new training data or validation/test-driven reselection occurs.
The original model is descriptive context; causal interpretation concerns the matched arms.
Model tensor digests are checked before/after each arm's inference. Checkpoint hashes and the
original training-evidence manifest are verified again on resume.

## Preserved scope and resumable stages

| Stage | Full declared scope | Progress boundary |
|---|---|---|
| CRC | All 1,974 known-label external images: 1,233 adenocarcinoma and 741 normal mucosa | 256 images per arm |
| LungHist700 | All 691 images / 45 patients; all four previously declared input variants | 128 images per arm/variant |
| Internal | All 19,500 fixed test images under all 16 previously declared corruption conditions | 1,500 images per arm/condition |

CRC retains only the original ground-truth-compatible TUM/NORM subset; 5,206 incompatible
categories stay excluded by the frozen inventory. Prediction still compares all 26 logits.
Lung inputs likewise use the same three known true labels, without restricting model output.
External macro-F1 averages supported true leaves; predicted labels outside them remain errors.

Lung variants are full-image resize, central square, five fixed crops with mean logits, and
full-image plus five fixed crops with mean logits. Report all four; do not select whichever
looks best as the sole result. Conditional colon2/lung3 diagnostics are retained in secondary
data for continuity, clearly marked; the new headline tables, plots and CRC image cards show
**primary native26** predictions. They do not use supplied-organ results as a repair.

The internal comparison reuses the already completed historical audit in Drive after verifying
its manifest and image-content digest. It does not rerun the original model. It generates
624,000 new condition/image predictions across the two new checkpoints, plus per-class metrics,
confusion matrices, paired correctness counts and deterministic image panels. The external
stages preserve the earlier image inventories, labels, archive integrity checks and review paths.
Lung results also retain the existing patient-cluster bootstrap protocol. CRC has no verified
patient IDs, so it does not claim patient-wise confidence intervals.

## Exactly what to run

1. Open the **new comparison notebook** and select T4 using the account containing the project Drive.
2. Run code cells **1–3**. They connect Drive, verify pinned project files, original training
   evidence and both selected model files, then load the models without image inference.
   No Multi Cancer extraction or external download is required for this preflight.
3. If preflight succeeds, set `RUN_CRC_COMPARISON=True` in code cell **4** and run it.
   It reuses/downloads the verified CRC ZIP, extracts/verifies the complete eligible subset,
   and evaluates both models. Cell **5** downloads the CRC review ZIP.
4. Cell **6**, enabled with `RUN_LUNG_COMPARISON=True`, downloads/reuses the official LungHist700
   archive and uses the previously verified SHA-pinned RAR extractor. It runs all four variants.
   Cell **7** downloads the LungHist700 review ZIP.
5. Cell **8**, enabled with `RUN_INTERNAL_COMPARISON=True`, extracts/reuses the original Multi
   Cancer ZIP and compares all 16 internal conditions. Cell **9** downloads the internal review ZIP.

The stage flags are separate; an incomplete external run does not require restarting a completed
internal run or vice versa. After runtime loss, run **1–3**, then only the interrupted stage.
Downloads/extraction may take minutes, and the full internal comparison is substantially larger.
Use observed progress times rather than assuming a fixed GPU completion time.

All outputs are under
`MyDrive/NNGA_OUTPUTS/resnet18_source_only_stain_training_v1/comparison/source_only_stain_v1/`:
`preflight/`, `crc/`, `external/` and `internal/`. Stage review ZIPs are saved alongside the
training folder and exclude `.pth` weights. Send each downloaded stage package for verification.

## Verification and interpretation limits

The new code reuses the frozen historical inference/data helpers, with a separate comparison
configuration and output directory. Resume contracts bind selected weights, code/configuration,
input bytes, label order and the comparison environment. Completed chunks and final manifests
are checked; mismatched evidence causes an explicit stop. Brief Windows pointer-file locks
receive bounded retries without altering cached predictions or the frozen historical helpers.

Local verification: **9 focused comparison tests and 7 source-only training regression tests
passed under Python 3.10**. These exercise tiny synthetic cohorts, checkpoint/cache guards,
interruption recovery, all four lung variants, all 16 internal conditions, and notebook compilation.
They are software checks, not model scores. The subsequently returned real packages now provide
the actual evaluation evidence, checked separately for artifact integrity, cohort membership,
recorded 26-way probabilities and recomputed metrics. Local auditing did not re-execute weights.

Training-evidence ZIP generation now excludes the comparison directory so later evaluation
files cannot change the original training-evidence boundary. The trainer itself and the verified
training configuration remain byte-stable.

These are already-observed shared benchmarks, so follow-up is exploratory. Validation-only
checkpoint selection avoids choosing weights from the new scores, but does not turn previously
inspected cohorts into untouched prospective validation. No accuracy threshold is promised.
Report per-class recall, macro-F1, balanced accuracy and source limitations alongside accuracy.
Internal corruption robustness and independent-source generalization answer different questions.
