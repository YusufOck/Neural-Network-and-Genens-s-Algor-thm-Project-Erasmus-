# Completion and delivery status

**Current report scope (17 December):** dataset/split audit, baseline classification,
error analysis, Grad-CAM and GA/random evaluation. Additional robustness/external records
are retained as historical investigations, outside the current report. Use the
[main repository README](README.md) for current run instructions.


**Mehmet Yusuf Ocak — Erasmus. Updated 17 December 2026.**

## Completed course-report work

- Dataset integrity and label-semantics audit: 130,000 images, 26 leaves, eight parents.
- Exact/perceptual/geometric duplicate investigation and fixed known-family-grouped split.
- Frozen-head ResNet18, from-scratch SmallCNN and last-block fine-tuning baselines.
- Test metrics, class-wise reports, histories, confusion matrices and error/calibration audit.
- Frozen-sample Grad-CAM and local offline image-picker demonstration.
- Equal-budget GA/random proxy search, full confirmation and shared-test comparison.
- Final English report, examiner guide, source/evidence map and English demo instructions.
- Obsolete report drafts and delivery archives removed from the current tree.

## Review entrypoints

[Final submission](docs/SUBMISSION_README_EN.md), [examiner guide](docs/EXAMINER_GUIDE.md),
[offline demonstration](NNGA_Demo/README.md), [reproduction instructions](docs/REPRODUCIBILITY.md).

Historical experiments remain in research records. Weights and the full dataset remain local
or in the original Drive account and are not included in Git. Native Word pagination could
not be checked by the unavailable headless renderer; the final PDF was exported by the user.

## Remaining administrative work

Submit the report and repository link and attend the final discussion. No training or new
experiment is pending for the approved presentation scope. Multiple-seed studies and verified
patient-level splitting remain future research, not unfinished claims of this delivery.
