# Recorded model results

**Current report scope (17 December):** dataset/split audit, baseline classification,
error analysis, Grad-CAM and GA/random evaluation. Additional robustness/external records
are retained as historical investigations, outside the current report. Use the
[main repository README](../../README.md) for current run instructions.


Start with the [English examiner guide](../../docs/EXAMINER_GUIDE.md) or
[final report](../../deliverables/README.md). These folders contain compact, verified experiment
evidence: metrics, histories, confusion matrices, image sheets and provenance.

| Course-report experiment | Evidence |
|---|---|
| Frozen-head ResNet18 | [resnet18_26leaf_baseline_v1](resnet18_26leaf_baseline_v1/) |
| From-scratch SmallCNN | [smallcnn_26leaf_baseline_v1](smallcnn_26leaf_baseline_v1/) |
| Last-block ResNet18 | [resnet18_lastblock_finetune_v1](resnet18_lastblock_finetune_v1/) |
| Error and confidence audit | [error_analysis_v1](resnet18_lastblock_finetune_v1/error_analysis_v1/) |
| Grad-CAM audit | [gradcam_v1](resnet18_lastblock_finetune_v1/gradcam_v1/) |
| Equal-budget proxy search | [ga_resnet18_lastblock_search_v1](ga_resnet18_lastblock_search_v1/) |
| Full train/validation confirmation | [ga_random_full_confirmation_v1](ga_random_full_confirmation_v1/) |
| Frozen candidates' shared test | [ga_random_shared_test_v1](ga_random_shared_test_v1/) |
| Initial corruption audit | [resnet18_internal_robustness_v1](resnet18_internal_robustness_v1/) |
| Matched control/robust training | [resnet18_controlled_robustness_training_v1](resnet18_controlled_robustness_training_v1/) |
| Matched internal comparison | [resnet18_controlled_robustness_internal_v1](resnet18_controlled_robustness_internal_v1/) |

Other folders retain additional historical investigations outside the current report scope.
Their results have not been deleted or relabelled. Read each experiment's own contract before
comparing scores across different checkpoints, preprocessing protocols or datasets.

Large checkpoint files and full prediction shards remain in the original Drive outputs or local
installation. A compact evidence directory does not imply that every original ZIP member is
committed; verification summaries identify the retained evidence and verification scope.
