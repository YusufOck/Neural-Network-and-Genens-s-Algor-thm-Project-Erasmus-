# Examiner guide: report, evidence and implementation

**Mehmet Yusuf Ocak — Erasmus, Neural Networks and Genetic Algorithms**

This English index maps the final report to the files needed for examination. Experiments
have completed; opening a result or notebook does not require retraining.

## Final report

- [Final PDF](../deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.pdf)
- [Editable DOCX](../deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.docx)
- [Submission index](SUBMISSION_README_EN.md)

The DOCX has 29 figures, 19 numbered data tables and 18 references. Cover identity, contents,
figure/table lists and appendices are included. Historical development notes are retained
separately; the report focuses on source classification and controlled-corruption robustness.

## Questions and evidence to open

| Question | English or machine-readable evidence |
|---|---|
| What are the eight parents and 26 leaves? | [Taxonomy](DATASET_TAXONOMY.md) |
| How were duplicates and split leakage addressed? | [Methods](METHODS_AND_VALIDATION.md), [split report](../research/splits/practical_leakage_reduced_split_v1_report.json) |
| Which images belong to each partition? | [Fixed manifest](../research/splits/practical_leakage_reduced_split_v1.csv) |
| What are the three baseline results? | [Experiment summary](EXPERIMENTS_AND_RESULTS.md), [comparison figure](../research/final_report/figures/09_model_comparison.png) |
| What are the original last-block metrics? | [test_metrics.json](../research/model_results/resnet18_lastblock_finetune_v1/test_metrics.json) |
| Where are training curves and their raw values? | [Curves](../research/model_results/resnet18_lastblock_finetune_v1/learning_curves.png), [history.csv](../research/model_results/resnet18_lastblock_finetune_v1/history.csv) |
| Which classes are confused? | [Leaf matrix](../research/model_results/resnet18_lastblock_finetune_v1/leaf_confusion_matrix.png), [parent matrix](../research/model_results/resnet18_lastblock_finetune_v1/parent_confusion_matrix.png) |
| Per-class precision, recall and F1? | [Classification reports](../research/model_results/resnet18_lastblock_finetune_v1/classification_reports.json) |
| Can we see actual correct and incorrect images? | [Prediction examples](../research/final_report/figures/17_prediction_examples.png), [all error sheets](../research/model_results/resnet18_lastblock_finetune_v1/error_analysis_v1/contact_sheets/) |
| Where is Grad-CAM? | [Contact sheets](../research/model_results/resnet18_lastblock_finetune_v1/gradcam_v1/contact_sheets/), [audit summary](../research/model_results/resnet18_lastblock_finetune_v1/gradcam_v1/summary.json) |
| Did GA outperform random search? | [Shared-test records](../research/model_results/ga_random_shared_test_v1/), [comparison plot](../research/final_report/figures/20_ga_shared_test.png) |
| How much did corruption hurt? | [All-condition plot](../research/final_report/source_scope_figures/23_degradation_and_recovery.png) |
| How much did robust training improve? | [Full comparison CSV](../research/model_results/resnet18_controlled_robustness_internal_v1/comparison_metrics.csv), [training protocol](CONTROLLED_ROBUSTNESS_TRAINING.md) |
| Can we see corrupted inputs and predictions? | [Before/after panels](../research/model_results/resnet18_controlled_robustness_internal_v1/before_after_panels/) |
| Can the model run live? | [English offline demo guide](../NNGA_Demo/README.md) |

## Interpreting the main figures

**Figure 10, learning curves:** training scores are accumulated online under augmentation
and dropout; validation uses the final epoch weights with deterministic preprocessing and
dropout disabled. The resulting scores use different conditions. Validation loss rises at
epochs 6, 10 and 12. Twelve epoch averages and plot scale explain the appearance; no smoothing
was applied. Equal class support makes accuracy equal balanced accuracy, not macro-F1.

**Figures 11–13, confusion:** rows are truth, columns prediction. Diagonal cells are correct.
Oral normal/SCC has 18 and 16 errors in opposite directions, 34 of all 69 leaf errors.
For SCC, precision = 734/752 = 97.61%, recall = 734/750 = 97.87%, F1 = 97.74%.
Only two errors cross parent groups, explaining 99.9897% parent accuracy.

**Figures 18–20, GA/random:** 12 candidates per method, four proxy epochs each; selection
uses validation. Shared test has 52 GA-only versus 51 random-only correct cases; p = 1.0.
The one-image net difference does not establish general GA superiority.

**Figures 21–28, robustness:** the matched control and robust arms share the head-only epoch-9
initialization and 12-epoch budget. Robust training adds one random corruption to half of
training inputs. The selected epochs are control 7 and robust 12. Both are evaluated on
the same 19,500 test images under 16 conditions. Robust exceeds control in accuracy and
macro-F1 in all 16; resolution-64 accuracy improves 74.7949% to 94.6974%, grayscale 65.5282%
to 84.5487%. The original clean baseline remains slightly higher than robust on clean images.
Conditions are named transformations, not an equally spaced severity axis. Selected visual
examples explain outcomes; full-cohort records establish the scores. The follow-up is exploratory.

## Source code and notebooks

The desktop demo now defaults to **Robust ResNet18** and offers **Original ResNet18** in its
model dropdown. Switching recomputes the same selected images, Grad-CAM and metrics. The
recorded full-test panel is model-specific; the original benchmark score is not reused as
the robust model's score. See [checkpoint download and setup](../NNGA_Demo/README.md).

| Experiment | Python implementation | Colab notebook |
|---|---|---|
| Frozen-head baseline | [train.py](../src/train.py) | [Baseline](../notebooks/resnet18_26leaf_baseline_colab.ipynb) |
| SmallCNN | [training_support.py](../src/training_support.py) | [SmallCNN](../notebooks/smallcnn_26leaf_baseline_colab.ipynb) |
| Last-block fine-tuning | [train.py](../src/train.py) | [Fine-tuning](../notebooks/resnet18_lastblock_finetune_colab.ipynb) |
| GA/random proxy search | [Search](../src/run_ga_random_search.py) | [Proxy search](../notebooks/ga_resnet18_lastblock_search_colab.ipynb) |
| Full confirmation | [Confirmation](../src/run_ga_random_full_confirmation.py) | [Full confirmation](../notebooks/ga_random_full_confirmation_colab.ipynb) |
| Shared test | [Evaluation](../src/evaluate_ga_random_shared_test.py) | [Shared test](../notebooks/ga_random_shared_test_colab.ipynb) |
| Grad-CAM | [Audit](../src/run_gradcam_audit.py) | [Grad-CAM](../notebooks/resnet18_lastblock_gradcam_colab.ipynb) |
| Initial corruption audit | [Evaluation](../src/evaluate_internal_robustness.py) | [Corruption audit](../notebooks/resnet18_internal_robustness_colab.ipynb) |
| Robustness training | [Training](../src/train_controlled_robustness.py), [comparison](../src/compare_controlled_robustness.py) | [Matched experiment](../notebooks/resnet18_controlled_robustness_training_colab.ipynb) |
| Fixed split | [Builder](../src/build_practical_leakage_reduced_split.py) | Use the saved manifest for every comparison |

See [reproducibility](REPRODUCIBILITY.md) for environments and data placement. Model weights,
the full dataset and runtime outputs are excluded from Git. Compact metrics, figures,
histories, manifests and provenance are committed. Original development logs may be in Turkish;
this guide, the README, the final report and linked review instructions are in English.
