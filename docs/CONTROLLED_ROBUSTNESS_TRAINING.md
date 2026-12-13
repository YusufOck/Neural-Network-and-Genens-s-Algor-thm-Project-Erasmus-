# Controlled ResNet18 robustness training

Status: both training arms and the internal comparison completed and were independently verified.
Clean validation macro-F1 is 99.3273% control versus 99.4625% robust; the five-corruption
proxy mean is 93.6607% versus 99.0466%. Robust exceeds matched control in all 16 internal
conditions; clean test accuracy is 99.5282%, resolution64 94.6974% and grayscale 84.5487%.
External comparison is now complete and verified: five-crop native accuracy is 30.9696% control
versus 18.3792% robust (27.7858% historical). Internal robustness gains did not transfer to this
external source. All four variants remain reported.
[Verified training evidence](../research/model_results/resnet18_controlled_robustness_training_v1/README.md).
[Verified internal comparison](../research/model_results/resnet18_controlled_robustness_internal_v1/README.md).
[Verified external comparison](../research/model_results/resnet18_controlled_robustness_external_v1/README.md).

[Open the complete Colab notebook](https://colab.research.google.com/github/YusufOck/Neural-Network-and-Genens-s-Algor-thm-Project-Erasmus-/blob/main/notebooks/resnet18_controlled_robustness_training_colab.ipynb)

The completed image-corruption audit identified substantial sensitivity, including MCL recall
of 0.8% under JPEG quality 70. This follow-up tests whether controlled train-only corruption
augmentation improves robustness while preserving clean-image performance.

## Why two new arms?

The **control** and **robust** arms share architecture, initial weights, train/validation membership,
image order, orientation augmentation, optimizer, budget and selection rule. Only the extra
training corruptions differ. Both start from the original frozen-head epoch-9 checkpoint, rather
than giving one arm additional training on top of the final model. The historical 99.6462% model
is retained as descriptive context; its original checkpoint-selection rule differs from this
follow-up, so the matched new arms provide the controlled augmentation comparison.

## Frozen settings

| Setting | Value |
|---|---|
| Network / trainable scope | ResNet18 / `layer4 + fc`, 8,407,066 parameters |
| Initialization | Head-only epoch-9 checkpoint, SHA-256 `20613069…285177` |
| Split | Frozen 91,000 train / 19,500 validation; test used only after selection |
| Input / dropout | 224px, ImageNet normalization / 0.30 |
| Optimizer | AdamW, learning rate 0.0001, weight decay 0.0001 |
| Batch / seed | 32 / 42 |
| Budget | Exactly 12 epochs per arm; no early stopping |
| Scheduler | Same ReduceLROnPlateau rule in both arms, factor 0.5, patience 2 |
| Common orientation augmentation | Horizontal flip and rotation within ±5° |
| Robust extra augmentation | 50% unchanged by extra corruption; otherwise one of five equally likely axes |

Extra corruption ranges are blur 0.3–1.2, downsampled side 96–192, JPEG quality 35–90,
brightness multiplier 0.6–1.2 and saturation multiplier 0.35–1.0. They are applied to the resized
input before tensor conversion and normalization. This custom implementation does not implement
the AugMix mixing or consistency loss; [AugMix](https://arxiv.org/abs/1912.02781) is related
background on augmentation for corruption robustness.

## Validation selection

Every epoch evaluates all 19,500 clean validation images and the same deterministic proxy of
150 validation images per leaf (3,900 total) under five fixed conditions: blur1, resolution112,
JPEG40, brightness0.65 and saturation0.4. The proxy contains validation rows only.

The score is half clean full-validation macro-F1 and half mean corrupted-proxy macro-F1.
Only epochs with clean validation macro-F1 **at least 0.985** are eligible. Highest score wins;
ties keep the earlier epoch. The same rule applies to both arms. If a model never satisfies the
floor, the failure is recorded and comparison remains blocked. Test results cannot lower the
floor or change checkpoint selection.

## Nine code cells

| Cell | Purpose |
|---|---|
| 1 | Connect the original Drive |
| 2 | Verify code/input hashes and extract/reuse the original dataset ZIP |
| 3 | Preflight: 91,000 train, 19,500 validation, 3,900 proxy, zero test images opened |
| 4 | Set `RUN_CONTROLLED_TRAINING = True` to train/resume both arms |
| 5 | Download the training review ZIP; checkpoints stay in Drive |
| 6 | Set `RUN_INTERNAL_COMPARISON = True` to evaluate both selected models on all 16 internal conditions |
| 7 | Download internal comparison evidence |
| 8 | Set `RUN_EXTERNAL_COMPARISON = True` for automatic LungHist700 download/extraction and four-variant evaluation |
| 9 | Download external comparison evidence |

Required Drive inputs are the original `NNGA_DATA/Multi Cancer.zip`,
`NNGA_OUTPUTS/resnet18_26leaf_baseline_v1/best_model.pth`, the unchanged final-model folder,
and the complete historical `NNGA_OUTPUTS/resnet18_internal_robustness_v1/` audit directory.
No additional dataset upload is needed for the external stage.

## Interruption recovery and resource cost

The root is `MyDrive/NNGA_OUTPUTS/resnet18_controlled_robustness_training_v1/`.
Each arm stores `best_model.pth`, two alternating batch checkpoints and an atomic
`last_checkpoint.json` pointer with a SHA-256. A new checkpoint is fully written and hashed
before it replaces the pointer, retaining the previous slot if saving is interrupted.
Progress is committed every 250 batches and at epoch boundaries. The same image order,
per-image augmentation and restored model RNG support within-epoch continuation.

After reconnecting to T4, rerun cells 1–3, then the interrupted stage. Completed arms and
probability shards are verified and skipped. A changed software/device/data/code contract is
rejected for review. Keep the output directories; do not delete checkpoints to fix a mismatch.

The total budget includes 24 training epochs, validation passes and 624,000 new internal test
predictions. It can take several hours on T4; observed epoch/chunk times give the useful estimate.
Review ZIPs omit `.pth` files; the full checkpoints remain in Drive. About half a gigabyte is
needed for the two arms' retained model/optimizer checkpoint slots, plus evaluation artifacts.

## Comparison evidence and interpretation

Training folders contain `history.csv`, `learning_curves.png`, `best_validation_metrics.json`
and `training_summary.json`. The root `training_summary.json` freezes the selected checkpoint
hashes. Internal results live in `comparison/internal/`: three-model metric tables,
`before_after_comparison.png`, per-condition matrices/predictions, probability shards,
130 before/after panels and paired correctness counts. External results live in
`comparison/external/`: all four variants for all three models, native 26-output and secondary
restricted lung-3 metrics, subgroup results and patient-cluster bootstrap intervals.

Training macro-F1 is measured while dropout and train augmentation are active. Clean validation
uses evaluation mode and uncorrupted images; corrupted validation uses the fixed proxy. These
curves measure different conditions. Validation can therefore exceed the training curve without
an axis reversal or implementation error.

The experiment was motivated by already observed failures. Improvements are exploratory,
single-seed evidence; these are not newly untouched test sets. All conditions and negative
results remain reportable. Synthetic robustness improvement does not guarantee independent-source
improvement. There is no automatic new model or hyperparameter search after these comparisons.

Implementation: [`train_controlled_robustness.py`](../src/train_controlled_robustness.py) and
[`compare_controlled_robustness.py`](../src/compare_controlled_robustness.py).
Frozen configuration: [`robustness_training_resnet18_v1.json`](../config/robustness_training_resnet18_v1.json).
