# Source-only stain augmentation: controlled training preparation

Prepared 14 December 2026; **training completed and its evidence was verified on 15 December**.
Both arms completed six epochs. The [training result and frozen checkpoint references](../research/model_results/resnet18_source_only_stain_training_v1/README.md)
are available. Test/external comparisons for these new weights remain pending. The instructions
below document the completed training workflow; do not start a duplicate run.

Use the [separate comparison workflow](SOURCE_ONLY_STAIN_COMPARISON.md) for the next step;
its preflight does not train or require the original dataset ZIP.

[Open the training notebook in Colab](https://colab.research.google.com/github/YusufOck/Neural-Network-and-Genens-s-Algor-thm-Project-Erasmus-/blob/main/notebooks/resnet18_source_only_stain_colab.ipynb).

## Question and scope

Can histology-specific color diversity generated only from existing training images
improve unrestricted 26-class classification under source shift? Earlier generic corruption
training improved synthetic degradation robustness but did not demonstrate independent-source
generalization. This intervention tests a different hypothesis. It cannot guarantee 70% accuracy.

The model always emits 26 scores. No user-supplied organ or class restriction is part of this
experiment. No external images, labels, target statistics or target stain templates enter training
or checkpoint selection. Existing negative external evidence remains valid and is retained.

## Frozen design

| Component | Both arms |
|---|---|
| Source data | Original fixed 91,000 train / 19,500 validation; 19,500 test excluded from training/selection |
| Starting weights | Original last-block epoch 11 model; SHA-256 538f2891…759d54d |
| Architecture | ResNet18, 26 outputs, dropout 0.3 |
| Trainable weights | layer4+fc only; 8,407,066 parameters |
| Budget | 6 epochs per arm; batch 32; AdamW, LR 3e-5, weight decay 1e-4 |
| Schedule | ReduceLROnPlateau, factor 0.5, patience 2, monitored validation selection score |
| Shared augmentation | 224px bilinear resize, deterministic keyed flip and rotation±5° |
| Pairing | Identical initial weights, per-epoch sample order, orientation draws, seed 42 and selection rule |
| Inference | RGB224/ImageNet normalization,26-way argmax, no organ input |
| Recovery | Two alternating checkpoint slots, hash-verified pointer, committed every250 batches |

The **control** receives only the shared augmentation. The **stain** arm additionally applies
the following color policy with probability 0.75 to the 12 H&E leaves: breast 2, lung/colon 5,
lymphoma 3 and oral 2. These comprise 42,000 of the 91,000 training paths. MRI, CT, blood-smear
and Pap examples retain the shared policy. Training labels route augmentation; prediction
never receives the true label. The crop component from the earlier proposal was omitted:
image-level diagnostic labels do not establish that arbitrary crops preserve the target.

## Color operation and methodological source

For RGB channel values in 0–255, optical density is `OD=-log((RGB+1)/256)`.
A fixed approximate 3×3 basis separates H/E and a residual coordinate. Independent H/E
coordinates receive gains uniformly sampled from 0.8–1.2 and offsets from −0.02 to0.02.
The residual coordinate is retained; inverse transformation reconstructs RGB at identical
pixel coordinates. Near-white and near-black background pixels are retained using an intensity
mask (`sum(OD)>.15` and `max(RGB)>20`). This is a background heuristic, not a medical segmentation.
Signed intermediate concentrations are preserved, and final reconstructed RGB is clipped to
its valid range. There is no spatial crop or warp in the stain operation.

The basis and ranges are constants, not fitted measurements from the external cohorts.
This is a project adaptation motivated by Tellez et al., *Quantifying the effects of data
augmentation and stain color normalization in convolutional neural networks for computational
pathology*, Medical Image Analysis 58 (2019), 101544.
[Paper](https://arxiv.org/abs/1902.06543), [DOI](https://doi.org/10.1016/j.media.2019.101544).
The paper supports investigating stain variation; its reported performance is not a forecast
for this project. The code is not an exact reproduction of its experiments.

## Selection uses original validation only

The [local training-only preview record](../research/source_only_stain_training_v1/README.md)
contains representative image sheets, all 26 source paths and the configuration/content hashes.

Each epoch evaluates all 19,500 clean validation images and four fixed stain variants on a
deterministic proxy of 100 validation images per H&E leaf (1,200 images per variant).
All 26 output scores remain active even on this proxy. Predictions outside the supported 12
leaves are errors. Proxy macro-F1 averages the 12 supported true classes, rather than diluting
the score with 14 absent classes. Clean validation macro-F1 averages all 26 classes.

Selection score = 0.5×clean full-validation macro-F1 + 0.5×mean four stain-proxy macro-F1.
Clean validation macro-F1 must be at least 0.985. Ties retain the earliest epoch. Both arms use
this same rule. If no epoch passes the floor, the arm is recorded as ineligible; the code does
not silently lower the floor or choose a checkpoint from test/external performance.

## What to run

1. Select **T4 GPU** and use the Google account containing the original project Drive.
2. Run code cells 1–2: mount Drive, clone/update code, verify source/config/split/checkpoint
   hashes, extract/reuse `NNGA_DATA/Multi Cancer.zip` on the temporary Colab disk.
3. Run code cell 3: hash the 110,500 train/validation images, validate the model/class order and
   produce 26 training-only color previews. It does not update weights or run test/external inference.
4. Inspect the preflight and previews. Then set `AUTHORIZE_SOURCE_ONLY_TRAINING=True` in cell 4.
   This starts or resumes both arms. Training may take several hours on T4; 6 epochs×2 arms is
   the hard update budget, not a promised wall time. Read the actual first-epoch time for an estimate.
5. After completion run cell 5. Send the downloaded
   `resnet18_source_only_stain_training_v1_review_package.zip` back for verification.

After a runtime reset, rerun 1–3 then 4. The original weights and all progress are stored in Drive.
Only work after the last committed checkpoint may repeat. Completed arms are hash-verified and
skipped. A changed image, code, configuration or environment causes an explicit resume-contract
error. Preserve the folder and send that error instead of deleting progress or bypassing checks.

## Outputs and next controlled step

Drive folder: `MyDrive/NNGA_OUTPUTS/resnet18_source_only_stain_training_v1/`.

| Output | Purpose |
|---|---|
| `training_contract.json`, `config_snapshot.json` | Frozen code, data-content, environment and design record |
| `preflight_report.json` | Counts, model scope, zero test/external images used |
| `validation_proxy.csv` | Exact validation-only proxy membership |
| `preview/` |26 training examples, seven contact sheets, paths and preview audit |
| `control/`, `stain/` | Separate progress slots, selected epoch files and best_model.pth |
| `*/history.csv`, `*/learning_curves.png` | Training/validation metrics and learning dynamics |
| `*/best_validation_metrics.json` | Clean/per-variant per-class validation metrics |
| `training_summary.json` | Both eligibility decisions and selected checkpoint hashes |
| Review ZIP | Evidence and previews; excludes model/progress `.pth` files |

**This five-cell notebook completes the training stage only.** After reviewing its returned
evidence, freeze both selected checkpoint hashes and prepare the separate matched evaluation:
all 19,500 test images and all 16 existing internal conditions, all 691 LungHist700 images under
all four declared input variants, and all 1,974 eligible CRC images under the native26 protocol.
Keep the original model as descriptive context and report both arms, per-class recall, macro-F1,
balanced accuracy and image examples regardless of improvement. The external cohorts have
already been inspected, so this is exploratory follow-up rather than a new blinded validation.

The linked training result reports validation outcomes only. Existing report files and
historical result packages are not replaced by this follow-up experiment.
