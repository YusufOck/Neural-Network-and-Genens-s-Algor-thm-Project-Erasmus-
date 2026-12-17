# Multi-Cancer Image Classification
### Neural Networks, Transfer Learning and Genetic Algorithms

**MEHMET YUSUF OCAK — ERASMUS**<br>
Neural Networks and Genetic Algorithms<br>
National University of Science and Technology POLITEHNICA Bucharest

An end-to-end image-classification project that combines **26-class prediction**, an
**interactive desktop demo**, **Grad-CAM visual explanations**, **genetic-algorithm
hyperparameter search** and **robustness training**. The complete workflow connects dataset
preparation, reproducible training, numerical evaluation and visual demonstration.

| Project highlight | Recorded result |
|---|---:|
| Dataset | **130,000 images · 26 leaf classes · 8 parent groups** |
| Last-block ResNet18 test accuracy | **99.6462%** |
| Last-block ResNet18 test macro-F1 | **99.6462%** |
| Matched robustness comparison | **Higher accuracy and macro-F1 in all 16 conditions** |
| Resolution-64 accuracy: control → robust | **74.7949% → 94.6974%** |
| Local demonstration | **Image picker · 130-image bank · Grad-CAM · Keyboard navigation** |

The classification scores above use the fixed **19,500-image source test set**.

**[Read the final PDF](deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.pdf)**
· **[Editable Word report](deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.docx)**
· **[Run the demo](#quick-start-run-the-desktop-demo)**
· **[Examiner guide](docs/EXAMINER_GUIDE.md)**

## Contents

- [What the application does](#what-the-application-does)
- [Quick start: run the desktop demo](#quick-start-run-the-desktop-demo)
- [Dataset and labels](#dataset-and-labels)
- [Methods and implementation](#methods-and-implementation)
- [Model development and results](#model-development-and-results)
- [Robustness training](#robustness-training)
- [Genetic algorithm experiment](#genetic-algorithm-experiment)
- [Project structure](#project-structure)
- [Training and reproduction](#training-and-reproduction)
- [Results and visual evidence](#results-and-visual-evidence)
- [Documentation and report](#documentation-and-report)
- [Evaluation scope](#evaluation-scope)

## What the application does

The system accepts an image and predicts one of **26 dataset-defined leaf classes**. It then
maps that prediction to one of eight parent groups. For example, `brain_glioma` maps to
`Brain Cancer`, while `colon_aca` maps to `Lung and Colon Cancer`.

The desktop application brings the main outputs together:

- Original image and predicted class, alongside the known label when available.
- Prediction confidence, top-three class probabilities and image loss.
- Grad-CAM maps showing regions influencing the predicted class score.
- A model dropdown: **Robust ResNet18 by default**, with Original ResNet18 for same-image comparison.
- Accuracy, macro-F1, precision and recall for the loaded labelled selection.
- A confusion matrix for selections involving multiple classes.
- Separate recorded metrics from the complete 19,500-image test evaluation.

![Prediction examples from the completed model](research/final_report/figures/17_prediction_examples.png)

## Quick start: run the desktop demo

### On the prepared project computer

Double-click **`NNGA_Demo/Demo_Ac.vbs`**, or run this command from the repository root:

```powershell
py -3.10 NNGA_Demo/demo.py
```

Choose **Select images...**, open a class folder in `bank/`, select one or more images and
press Open. Use the **left/right arrow keys** or Previous/Next buttons to navigate.

### On a new computer

**Requirements:** Python 3.10 and the trained checkpoint. CPU inference is supported;
the recorded training experiments used a Tesla T4 GPU on Colab.

```powershell
git clone https://github.com/YusufOck/Neural-Network-and-Genens-s-Algor-thm-Project-Erasmus-.git
cd Neural-Network-and-Genens-s-Algor-thm-Project-Erasmus-
py -3.10 -m pip install -r NNGA_Demo/requirements.txt
```

Place the trained checkpoints at:

```text
NNGA_Demo/model/best_model.pth
NNGA_Demo/model/best_model_robust.pth
```

The original Drive location is `MyDrive/NNGA_OUTPUTS/resnet18_lastblock_finetune_v1/best_model.pth`.
For the default robust model, download
`MyDrive/NNGA_OUTPUTS/resnet18_controlled_robustness_training_v1/robust/best_model.pth`
and save it locally as `best_model_robust.pth`.
Weights are supplied separately from Git; the application checks the expected SHA-256.
Then launch:

```powershell
py -3.10 NNGA_Demo/demo.py
```

Examples for loading selected bank images:

```powershell
py -3.10 NNGA_Demo/demo.py --class brain_glioma --count 3
py -3.10 NNGA_Demo/demo.py --images "NNGA_Demo/bank/brain_glioma/01.jpg"
```

The bank contains **five test images per class, 130 in total**. The default twelve-image
illustration was selected as ten correct and two incorrect original-model predictions;
robust predictions can differ. Switching the model preserves the input images and recomputes
predictions, Grad-CAM and metrics. Folder selection chooses
input files; the network still predicts across all 26 outputs. Selection metrics describe
the currently loaded labelled images, while the full-test panel shows the recorded benchmark.

See the **[English demo guide](NNGA_Demo/README.md)** for controls, label lookup, checkpoint
verification, Grad-CAM interpretation and troubleshooting.

## Dataset and labels

The project uses the [Multi Cancer Dataset by Obuli Sai Naren](https://www.kaggle.com/datasets/obulisainaren/multi-cancer).
Each of the 26 leaf classes contains 5,000 images. The collection includes microscopy,
histopathology, MRI and CT images.

| Parent group | Leaf classes | Images |
|---|---|---:|
| ALL | `all_benign`, `all_early`, `all_pre`, `all_pro` | 20,000 |
| Brain Cancer | `brain_glioma`, `brain_menin`, `brain_tumor` | 15,000 |
| Breast Cancer | `breast_benign`, `breast_malignant` | 10,000 |
| Cervical Cancer | `cervix_dyk`, `cervix_koc`, `cervix_mep`, `cervix_pab`, `cervix_sfi` | 25,000 |
| Kidney Cancer | `kidney_normal`, `kidney_tumor` | 10,000 |
| Lung and Colon Cancer | `colon_aca`, `colon_bnt`, `lung_aca`, `lung_bnt`, `lung_scc` | 25,000 |
| Lymphoma | `lymph_cll`, `lymph_fl`, `lymph_mcl` | 15,000 |
| Oral Cancer | `oral_normal`, `oral_scc` | 10,000 |

![Examples of the dataset's imaging modalities](research/final_report/figures/02_dataset_modalities.png)

The **26-leaf prediction is the main task**; the eight-parent result is derived from the
same prediction. [Complete taxonomy and label definitions](docs/DATASET_TAXONOMY.md).

## Methods and implementation

![End-to-end experimental workflow](research/final_report/figures/01_project_workflow.png)

| Stage | Methods | Implementation purpose |
|---|---|---|
| Dataset audit | Image decoding, metadata inspection, SHA-256 | Verify inputs and identify byte-identical copies |
| Similarity investigation | pHash, ResNet18 descriptors, ORB/RANSAC | Retrieve and investigate potentially related images |
| Alignment and comparison | Phase correlation, ECC, SSIM, NMI, correlation | Measure geometric and appearance agreement |
| Fixed split | Connected image families, leaf stratification, seed 42 | Keep known related images together and reuse one evaluation split |
| Classification | SmallCNN, pretrained ResNet18, last-block fine-tuning | Compare learning from scratch with transfer learning |
| Optimization | AdamW, weight decay, dropout, validation checkpoint selection | Train and select models consistently |
| Search | Genetic algorithm and equal-budget random search | Explore learning rate, weight decay and dropout |
| Explainability | Grad-CAM, probability and error analysis | Connect numerical results to image-level behaviour |
| Robustness | Controlled image corruptions and matched augmentation training | Improve recognition under reduced image quality |

### Reproducible, known-family-grouped split

The audit identified **1,318 exact-duplicate groups** containing 2,673 files. These groups
and **85 reviewed links** were combined into connected components before partition assignment.
Every known family stays in one partition, with **zero cross-partition known components**.

| Partition | Images | Images per leaf |
|---|---:|---:|
| Train | 91,000 | 3,500 |
| Validation | 19,500 | 750 |
| Test | 19,500 | 750 |

All comparisons reuse the saved [split manifest](research/splits/practical_leakage_reduced_split_v1.csv).
The [verification report](research/splits/practical_leakage_reduced_split_v1_report.json)
records counts, component containment and integrity checks.

## Model development and results

The baseline progression evaluates three training strategies on the same held-out images:

1. **Frozen-head ResNet18:** reuse ImageNet features and train a new 26-output classifier.
2. **SmallCNN:** train a compact, three-block, 97,050-parameter network from scratch.
3. **Last-block ResNet18:** adapt `layer4 + fc`, starting from the trained frozen-head checkpoint.

| Model / strategy | Selected epoch | Leaf accuracy | Macro-F1 | Parent accuracy |
|---|---:|---:|---:|---:|
| ResNet18 — frozen features | 9 | 91.3026% | 91.2455% | 99.7744% |
| SmallCNN — trained from scratch | 25 | 95.5846% | 95.5916% | 99.9231% |
| **ResNet18 — last-block fine-tuning** | **11** | **99.6462%** | **99.6462%** | **99.9897%** |

![Comparison of the three baseline training strategies](research/final_report/figures/09_model_comparison.png)

Last-block fine-tuning improves accuracy by **8.3436 percentage points** over the frozen-head
baseline. It adapts 8,407,066 parameters using AdamW, learning rate `1e-4`, weight decay `1e-4`
and dropout `0.30`. The best epoch is selected by validation macro-F1.

![Last-block model training and validation curves](research/model_results/resnet18_lastblock_finetune_v1/learning_curves.png)

The result folders include raw histories, class-wise precision/recall/F1, leaf and parent
confusion matrices, calibration measurements and image-level examples. The report's Section 7
and Appendix D explain the learning curves and metric interpretation.

## Robustness training

The robustness study evaluates recognition under **16 input conditions**: clean images and
three levels each of blur, resolution reduction, JPEG compression, darkening and desaturation.
The same 19,500 test images and labels are used in each condition.

To improve resilience, two matched ResNet18 arms share the same initialization, training split,
12-epoch budget and clean/stress-validation selection rule. The **robust arm** additionally
receives one random corruption on 50% of training inputs.

| Condition | Matched control accuracy | Robust accuracy | Gain |
|---|---:|---:|---:|
| Clean | 99.2615% | **99.5282%** | +0.2667 pp |
| Blur sigma 2 | 77.8821% | **95.2974%** | +17.4153 pp |
| Resolution 64 | 74.7949% | **94.6974%** | +19.9026 pp |
| JPEG quality 15 | 82.2462% | **93.3692%** | +11.1230 pp |
| Brightness 0.45 | 86.4000% | **98.1436%** | +11.7436 pp |
| Grayscale | 65.5282% | **84.5487%** | +19.0205 pp |

**The robust model exceeds its matched control in both accuracy and macro-F1 in all 16 conditions.**

![Complete robustness comparison](research/final_report/source_scope_figures/23_degradation_and_recovery.png)

The original last-block baseline and the new matched control/robust pair are separate
checkpoints. The original clean accuracy is 99.6462%; robust training prioritizes resilience
across clean and transformed inputs. Both original and matched results are available in the
[complete comparison CSV](research/model_results/resnet18_controlled_robustness_internal_v1/comparison_metrics.csv).
[Before/after image panels](research/model_results/resnet18_controlled_robustness_internal_v1/before_after_panels/)
show how predictions change on actual transformed examples.

## Genetic algorithm experiment

The GA represents **learning rate, weight decay and dropout** as three genes. It is compared
with random search under the same architecture, initialization and compute budget:

- 12 candidates per method, four proxy epochs per candidate.
- 9,100 training and 3,900 validation proxy images.
- Full train/validation confirmation of the two winners, followed by shared-test evaluation.

| Stage | GA macro-F1 | Random macro-F1 |
|---|---:|---:|
| Proxy validation | **95.2281%** | 94.9612% |
| Full validation | **99.6104%** | 99.5640% |
| Shared test | **99.5794%** | 99.5745% |

The experiment demonstrates the complete search–confirmation–evaluation workflow. The final
paired difference is one net test image, with exact McNemar `p = 1.0`; this run does not
establish a statistically distinguishable advantage between the search methods.
[Search and paired-comparison evidence](research/model_results/ga_random_shared_test_v1/).

## Project structure

```text
NNGA/
├── README.md                   Project overview and quick start
├── NNGA_Demo/
│   ├── demo.py                 Interactive local inference and Grad-CAM
│   ├── Demo_Ac.vbs             Windows launcher
│   ├── README.md               English demo instructions
│   ├── bank/                   Five test images per class
│   ├── config/                 Model, sample and metric contracts
│   └── model/                  Original and robust checkpoints, supplied separately
├── src/                        Training, evaluation, search, split and audit code
├── notebooks/                  Colab experiment entrypoints
├── config/                     Taxonomy and frozen experiment settings
├── research/
│   ├── splits/                 Fixed train/validation/test manifests
│   ├── model_results/          Metrics, histories, matrices and visual evidence
│   └── final_report/           Report figures and supporting assets
├── docs/                       English methods, reproduction and examiner guides
├── tests/                      Pipeline and contract tests
└── deliverables/               Final English PDF and DOCX report
```

The full source dataset is placed locally under `archive/Multi Cancer/Multi Cancer/`.
Large data, model weights and generated runtime outputs are kept outside Git.

### Main implementation files

| File | Responsibility |
|---|---|
| [src/train.py](src/train.py) | Baseline training, fine-tuning and evaluation |
| [src/training_support.py](src/training_support.py) | Architectures, transforms, metrics and checkpoints |
| [src/build_practical_leakage_reduced_split.py](src/build_practical_leakage_reduced_split.py) | Known-family grouping and split construction |
| [src/run_ga_random_search.py](src/run_ga_random_search.py) | GA/random hyperparameter search |
| [src/run_gradcam_audit.py](src/run_gradcam_audit.py) | Frozen-sample Grad-CAM analysis |
| [src/evaluate_internal_robustness.py](src/evaluate_internal_robustness.py) | Fixed-model corruption evaluation |
| [src/train_controlled_robustness.py](src/train_controlled_robustness.py) | Matched control and robustness training |
| [src/compare_controlled_robustness.py](src/compare_controlled_robustness.py) | Before/after robustness comparison |
| [NNGA_Demo/demo.py](NNGA_Demo/demo.py) | Interactive application |

## Training and reproduction

Local development uses **Python 3.10**. Recorded Colab runs include their actual Python,
package versions and Tesla T4 environment in the experiment artifacts.

For the full development environment, from the repository root:

```powershell
py -3.10 -m pip install -r requirements.txt
py -3.10 src/train.py --help
py -3.10 -m pytest -q
```

The experiment notebooks contain the exact training commands, setup steps, integrity checks
and resume logic. Use the matching notebook to reproduce a reported experiment:

| Experiment | Notebook |
|---|---|
| Frozen-head ResNet18 | [resnet18_26leaf_baseline_colab.ipynb](notebooks/resnet18_26leaf_baseline_colab.ipynb) |
| SmallCNN | [smallcnn_26leaf_baseline_colab.ipynb](notebooks/smallcnn_26leaf_baseline_colab.ipynb) |
| Last-block fine-tuning | [resnet18_lastblock_finetune_colab.ipynb](notebooks/resnet18_lastblock_finetune_colab.ipynb) |
| Grad-CAM | [resnet18_lastblock_gradcam_colab.ipynb](notebooks/resnet18_lastblock_gradcam_colab.ipynb) |
| GA/random search | [ga_resnet18_lastblock_search_colab.ipynb](notebooks/ga_resnet18_lastblock_search_colab.ipynb) |
| Full-data confirmation | [ga_random_full_confirmation_colab.ipynb](notebooks/ga_random_full_confirmation_colab.ipynb) |
| Shared-test comparison | [ga_random_shared_test_colab.ipynb](notebooks/ga_random_shared_test_colab.ipynb) |
| Initial corruption evaluation | [resnet18_internal_robustness_colab.ipynb](notebooks/resnet18_internal_robustness_colab.ipynb) |
| Matched robustness training | [resnet18_controlled_robustness_training_colab.ipynb](notebooks/resnet18_controlled_robustness_training_colab.ipynb) |

Last-block and robustness experiments require their specified initialization checkpoints.
Resume a completed or interrupted run only through its recorded contract. The
[reproducibility guide](docs/REPRODUCIBILITY.md) explains data placement and dependencies.

## Results and visual evidence

| Evidence | Open |
|---|---|
| Baseline scores, histories and confusion matrices | [Model results index](research/model_results/README.md) |
| Original last-block accuracy, macro-F1 and loss | [test_metrics.json](research/model_results/resnet18_lastblock_finetune_v1/test_metrics.json) |
| Class-wise precision, recall and F1 | [classification_reports.json](research/model_results/resnet18_lastblock_finetune_v1/classification_reports.json) |
| Correct and incorrect image examples | [Prediction panel](research/final_report/figures/17_prediction_examples.png) |
| Detailed confusion matrix | [Leaf matrix](research/model_results/resnet18_lastblock_finetune_v1/leaf_confusion_matrix.png) |
| Grad-CAM examples | [Seven contact sheets](research/model_results/resnet18_lastblock_finetune_v1/gradcam_v1/contact_sheets/) |
| Confidence and error analysis | [Audit folder](research/model_results/resnet18_lastblock_finetune_v1/error_analysis_v1/) |
| All 16 robustness conditions | [Comparison CSV](research/model_results/resnet18_controlled_robustness_internal_v1/comparison_metrics.csv) |
| Corrupted inputs and model predictions | [Before/after panels](research/model_results/resnet18_controlled_robustness_internal_v1/before_after_panels/) |

![Grad-CAM examples](research/final_report/figures/15_gradcam_examples.jpg)

## Documentation and report

The English report contains **29 figures, 19 numbered data tables and 18 references**.

- [Final PDF](deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.pdf)
- [Editable DOCX](deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.docx)
- [Examiner guide: questions and evidence locations](docs/EXAMINER_GUIDE.md)
- [Offline demo setup and controls](NNGA_Demo/README.md)
- [Methods and validation](docs/METHODS_AND_VALIDATION.md)
- [Experiments and results](docs/EXPERIMENTS_AND_RESULTS.md)
- [Repository and evidence guide](docs/REPOSITORY_GUIDE.md)
- [Graphics catalogue](docs/MODEL_EVALUATION_GRAPHICS.md)
- [Submission index](docs/SUBMISSION_README_EN.md)

## Evaluation scope

Results describe the fixed Multi Cancer source benchmark and the declared synthetic-corruption
conditions. The dataset has no patient/slide IDs; grouping controls known image families, while
unknown relationships may remain. The robustness follow-up is exploratory and uses the previously
observed source test set. Parent scores summarize dataset groups, and Grad-CAM visualizes
class-score influence. The system is an educational classification project rather than a
clinically validated diagnostic tool. Historical experiment records are preserved in `research/`.

## References

The report provides the full bibliography, including the dataset, ResNet/ImageNet, Grad-CAM,
AdamW, perceptual hashing and genetic algorithms. Related implementation review includes
[RoupB/cancer-app](https://github.com/RoupB/cancer-app); published third-party scores are
distinguished from the locally recorded experiments.
