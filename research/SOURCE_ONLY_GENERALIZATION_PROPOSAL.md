# Source-only external-generalization follow-up: proposal

**Latest status, 15 December 2026:** both source-only training arms completed six epochs and
their returned evidence was verified. See the [training result](model_results/resnet18_source_only_stain_training_v1/README.md).
Selected weights are frozen by the validation rule; test/external comparisons are still pending.
The earlier proposal and preparation notes below are historical design records.

**Implementation update,14 December2026:** the approved training preparation is now available in
[SOURCE_ONLY_STAIN_TRAINING](../docs/SOURCE_ONLY_STAIN_TRAINING.md), with a separate frozen
configuration, trainer, source-image previews and five-cell Colab notebook. The historical design
discussion below is retained. The implemented v1 omits crops, starts both arms at the original
last-block checkpoint, and fixes6 epochs per arm. Real training/evaluation results are still pending.

Date: 14 December 2026. Status: **design proposal only**, not an implemented,
frozen or executed experiment. No new training, external-data download, checkpoint
replacement or result deletion occurred in preparing this document.

## Corrected requirement

Train only with the existing Multi Cancer dataset. Keep the 26-leaf prediction task
and all output choices at inference, without a user-supplied organ or a true-label
dependent preprocessing branch. The organ-specified prototype did not address this
requirement and is inactive. Do not add NCT-CRC-HE-100K or another external source to
training without a later explicit scope change.

The user's desired external accuracy above70% is an objective, not an achievable
guarantee under these constraints. An accuracy-only threshold is insufficient:
macro-F1, balanced accuracy and per-class recall must also be assessed. The CRC
majority baseline already achieves62.46% by always predicting adenocarcinoma.

## What is already established

- Original last-block native CRC accuracy20.57%, macro-F1 29.38%;1,566/1,974 inputs
  are assigned outside the colon leaves. No untrained target category was added
  to the eligible cohort. Appearance/source shift is plausible, but its precise
  cause was not isolated by the experiment.
- The completed two-arm corruption-training experiment improved internal robustness:
  historical/robust accuracy at resolution64 is67.55%/94.70%, and at grayscale
  55.01%/84.55%. These are synthetic corruptions of the existing held-out images,
  not a new independent hospital cohort.
- That corruption recipe did not demonstrate independent-source generalization:
  the robustness-trained model underperformed its matched control on all four
  LungHist700 input variants. Repeating the same recipe is not a new hypothesis.
- Generic brightness/saturation corruption was tested. Histology-specific stain-space
  augmentation and explicit training-time field/scale variation were not established
  as the controlled intervention in that experiment.

Evidence: [internal comparison](CONTROLLED_ROBUSTNESS_INTERNAL_V1_RESULT_TR.md),
[external comparison](CONTROLLED_ROBUSTNESS_EXTERNAL_V1_RESULT_TR.md),
[CRC verification](model_results/resnet18_external_crc7k_v1/README.md).

## Proposed hypothesis and intervention

Hypothesis: reliance on source-specific H&E staining/appearance and field context
contributes to the native26 failure. Test whether simulated variability generated
from the original training images can reduce that reliance. This is a hypothesis,
not an explanation already proven by visual inspection or a promise to reach70%.

The preferred candidate is **training-only H&E stain-space perturbation**, with a
bounded training-time scale/field-of-view component if source-image quality checks
support it. This is more specific than changing only brightness and saturation.

Apply stain operations only to the existing H&E training leaves: breast2,
lung/colon5, lymphoma3 and oral2 (12 leaves). Do not apply a histology color model
indiscriminately to MRI, CT, blood smear or Pap images. Training-label knowledge
may route training augmentation; inference must receive neither true leaf nor organ.

Any stain templates/distributions/donors must come exclusively from the91,000
training paths. Do not fit them to CRC/LungHist pixels, validation, test or the
desired external score. Perturbation magnitudes and any crop range must be selected
from published methodology and training-image checks, then frozen before training.
Do not assume arbitrary small crops retain image-level diagnosis: inspect modest
candidate crops and discard the crop component if label-preserving scope cannot
be defended. Keep the same RGB/224/ImageNet inference path for every input.

Methodological basis: Tellez et al. (2019),
[Quantifying data augmentation and stain color normalization](https://arxiv.org/abs/1902.06543),
Medical Image Analysis58,101544, DOI10.1016/j.media.2019.101544. The authors study
color augmentation/normalization across several organs and laboratories. Their
reported results justify investigating stain-aware augmentation, not projecting
their success onto this project. Proposed code would be a cited adaptation, not
an already reproduced implementation.

Other inspected methods are not automatically compatible. In particular, do not
call a method source-only if it uses external/target stain examples, even without
target labels. No Stain Mix-up or Fourier method is claimed implemented here.

## Bounded comparison design, to freeze before implementation/run

1. Retain the current fixed manifest:91,000 train,19,500 validation,19,500 test.
   No split regeneration or movement of evaluated images into training.
2. Compare a source-only intervention arm against a matched additional-training
   control, both from the same existing checkpoint. The original model is a
   descriptive reference; extra training alone must not be mistaken for an effect
   of stain augmentation.
3. Keep the same architecture/output order, trainable scope, source-image sampling,
   optimizer, update budget and selection rule across arms. Specify the exact
   starting checkpoint, parameters, seed and finite budget in a separate frozen
   configuration before execution. These values are not silently decided here.
4. Choose checkpoints with original validation and a fixed source-derived validation
   stress protocol only. Any style references remain training-derived. Monitor
   clean validation and other modalities for loss of previously learned behavior.
5. After checkpoint selection is closed, evaluate native26 on the original test and
   the complete eligible external cohorts using the already documented input
   protocols. Retain all declared variants; never pick a favorable subset or input
   method as if it were the sole prespecified experiment.
6. This is an exploratory follow-up motivated by observed external failures. Those
   datasets have already been examined, so a rerun is a reused external benchmark,
   not a newly untouched prospective test. Do not use its scores to keep changing
   ranges, epochs or models until a target percentage appears.

One bounded comparison is proposed, not another open-ended architecture or
hyperparameter search. Runtime, memory and checkpoint frequency must be estimated
from the concrete implementation before launching a paid Colab run. A result below
the objective remains a result; no source-only method can be promised to make every
independent acquisition compatible.

## Reporting route if time limits further training

The completed internal-corruption study is valid and may be the main contribution
in a report focused on robustness. Call it a **synthetic corruption benchmark of
the held-out source images**. Do not call it successful validation on a new independent
dataset. Include the external check as a concise limitation or appendix, and ensure
the abstract/conclusion do not claim independent-source generalization that failed.

Do not delete failed external results to make the experiment appear unperformed,
describe them as deliberate synthetic degradation, or present the conditional81.91%
as the unrestricted26-way result. Existing raw records and checkpoint identities
remain preserved. No English DOCX edit occurred in this planning step.
