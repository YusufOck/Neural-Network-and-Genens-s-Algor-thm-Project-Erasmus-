# Source-only H&E augmentation: training evidence

**Verified 15 December 2026. Both arms completed six epochs. Test and external comparisons
have not run for these checkpoints.**

The returned package contains 24 manifest-listed artifacts plus its hash manifest. All listed
sizes and SHA-256 values match. The local code/configuration dependencies, fixed split,
validation-proxy membership, six-epoch histories, selection arithmetic and selected epochs
were independently checked. See [verification_summary.json](verification_summary.json).

## Validation results at the frozen selected checkpoints

| Measure | Matched control | H&E stain augmentation |
|---|---:|---:|
| Epochs trained | 6 | 6 |
| Selected epoch | 2 | 5 |
| Clean validation accuracy, 19,500 images | 99.7641% | 99.7385% |
| Clean validation macro-F1, 26 leaves | 99.7641% | 99.7384% |
| Clean validation errors | 46 | 51 |
| Mean four stain-proxy macro-F1 values | 98.8336% | 99.1457% |
| Prespecified combined validation score | 99.2988% | 99.4421% |

Stain augmentation increases mean proxy macro-F1 by **0.3121 percentage points**, with
**0.0256 percentage points lower clean validation accuracy** (five additional errors).
Both selected checkpoints exceed the clean validation macro-F1 floor of 98.5%.

![Validation dynamics and four stain variants](validation_comparison.png)

The four proxy variants apply fixed H/E changes to the same 1,200 original validation images
(100 per histology leaf); they are not 4,800 independent patients or external images.
The model always compares all 26 logits, with no supplied organ. Proxy macro-F1 averages the
12 supported true classes, while clean macro-F1 averages all 26. The plot uses explicitly
labelled expanded vertical ranges to show the small differences; rings mark selected epochs.

| Stain variant | Control macro-F1 | Stain-arm macro-F1 |
|---|---:|---:|
| Lower H coordinate | 98.0848% | 98.9998% |
| Higher H coordinate | 98.9998% | 99.0833% |
| Lower E coordinate | 99.1665% | 99.2499% |
| Higher E coordinate | 99.0833% | 99.2499% |

All four aggregate variant scores improve. This is not a uniform per-class gain: averaged
across variants, MCL and CLL F1 increase by approximately 1.56 and 1.43 percentage points,
while breast-benign and breast-malignant F1 decrease by approximately 0.39 and 0.36 points.
No paired significance test is claimed from aggregate-only validation summaries.

## Why epochs 2 and 5 were selected

Selection uses `0.5 × full clean validation macro-F1 + 0.5 × mean four stain-proxy macro-F1`,
subject to the clean floor. The verifier reproduced the maximum eligible score and earliest
tie rule from all six rows. Control epoch 6 has higher clean validation F1 than epoch 2 but
a lower combined score. Choosing epoch 6 afterward would change the declared rule.

## Frozen model references for the next comparison

Both arms started from original last-block checkpoint
`538f2891075f0870e450cd6aa7eda0a5e06ecb73eefd14a4f6a0cd869759d54d`.
The exact fixed manifest and source-only training design are unchanged.

| Arm | Selected model SHA-256 |
|---|---|
| Control, epoch 2 | `03adad9e0fa961e897486377ddcf59ae38562606727091a198166f2654fc892e` |
| Stain, epoch 5 | `900ba8305e0583c6ca200e9946bda45d0ae659ef46d6a8e72a763625f396157e` |

These are the hashes **reported by training**, frozen in
[selected_checkpoints_frozen.json](selected_checkpoints_frozen.json). The ZIP intentionally
excludes model/progress `.pth` files; the next Colab stage must verify actual Drive checkpoint
bytes against these hashes before inference. No checkpoint byte verification or model replay
is claimed by this package-only audit. Individual validation predictions were not included;
per-class/aggregate arithmetic was checked, not recomputed from per-image logits. The original
train/validation content digest was recorded in the verified contract but not recomputed here.

Drive directory: `MyDrive/NNGA_OUTPUTS/resnet18_source_only_stain_training_v1/`.
Keep `control/best_model.pth`, `stain/best_model.pth`, selected epoch files and progress slots.

## Interpretation and pending work

Training completed and the fixed validation stress protocol shows a small favorable tradeoff.
It does **not** establish better performance on CRC or LungHist700, or repair the previously
observed unrestricted 26-class external failures. Those historical results remain unchanged.

The [separate inference-only workflow](../../../docs/SOURCE_ONLY_STAIN_COMPARISON.md) has now
completed; its [verified outcomes](../../SOURCE_ONLY_STAIN_COMPARISON_V1_RESULT_TR.md) are available.
It compares both frozen checkpoints: all 19,500 original test
images under all 16 internal conditions, all 691 LungHist700 images under all four declared
input variants, and all 1,974 eligible CRC images under the native26 protocol. Report both
arms and all declared variants, without reselecting weights from those outcomes. These
already-observed benchmarks make this an exploratory follow-up rather than a new blinded test.

Sources: [training design](../../../docs/SOURCE_ONLY_STAIN_TRAINING.md),
[read-only package verifier](../../../scripts/verify_source_only_stain_training_package.py).
