# Multi-Cancer Image Classification
### Neural Networks, Transfer Learning and Genetic Algorithms

**MEHMET YUSUF OCAK — ERASMUS**<br>
Neural Networks and Genetic Algorithms<br>
National University of Science and Technology POLITEHNICA Bucharest

An end-to-end image-classification project that combines **26-class prediction**, an
**interactive desktop demo**, **Grad-CAM visual explanations** and **genetic-algorithm
hyperparameter search**. The complete workflow connects dataset
preparation, reproducible training, numerical evaluation and visual demonstration.

| Project highlight | Recorded result |
|---|---:|
| Dataset | **130,000 images · 26 leaf classes · 8 parent groups** |
| Last-block ResNet18 test accuracy | **99.6462%** |
| Last-block ResNet18 test macro-F1 | **99.6462%** |
| Local demonstration | **Image picker · 130-image bank · Grad-CAM · Keyboard navigation** |

The classification scores above use the fixed **19,500-image source test set**.

**[Read the final PDF](deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.pdf)**
· **[Editable Word report](deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.docx)**
· **[Run the demo](#quick-start-run-the-desktop-demo)**
· **[Examiner guide](docs/EXAMINER_GUIDE.md)**

## Find what you need

| I want to… | Go directly to |
|---|---|
| Read the submitted project | [Final PDF](deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.pdf) |
| Run predictions on the included images | [Demo quick start](#quick-start-run-the-desktop-demo) |
| Find the dataset download and local folder | [Dataset placement](#where-to-download-the-dataset-and-where-to-put-it) |
| Find the required model weights | [New-computer setup](#on-a-new-computer) |
| Locate the Python implementation | [Main implementation files](#main-implementation-files) |
| Repeat a training experiment | [Training and reproduction](#training-and-reproduction) |
| Inspect numerical scores and plots | [Results and visual evidence](#results-and-visual-evidence) |
| Find a file by purpose or report section | [English examiner guide](docs/EXAMINER_GUIDE.md) |

## Contents

- [What the application does](#what-the-application-does)
- [Quick start: run the desktop demo](#quick-start-run-the-desktop-demo)
- [Dataset and labels](#dataset-and-labels)
- [Methods and implementation](#methods-and-implementation)
- [Model development and results](#model-development-and-results)
- [Genetic algorithm experiment](#genetic-algorithm-experiment)
- [Project structure](#project-structure)
- [Training and reproduction](#training-and-reproduction)
- [Results and visual evidence](#results-and-visual-evidence)
- [Documentation and report](#documentation-and-report)
- [Troubleshooting](#troubleshooting)
- [Evaluation scope](#evaluation-scope)

## What the application does

The system accepts an image and predicts one of **26 dataset-defined leaf classes**. It then
maps that prediction to one of eight parent groups. For example, `brain_glioma` maps to
`Brain Cancer`, while `colon_aca` maps to `Lung and Colon Cancer`.

The desktop application brings the main outputs together:

- Original image and predicted class, alongside the known label when available.
- Prediction confidence, top-three class probabilities and image loss.
- Grad-CAM maps showing regions influencing the predicted class score.
- Original ResNet18 inference for the final report, with model-specific probabilities and metrics.
- Accuracy, macro-F1, precision and recall for the loaded labelled selection.
- A confusion matrix for selections involving multiple classes.
- Separate recorded metrics from the complete 19,500-image test evaluation.

![Prediction examples from the completed model](research/final_report/figures/17_prediction_examples.png)

## Quick start: run the desktop demo

### On the prepared project computer

To demonstrate the model evaluated in the final report, run this command from the repository root:

```powershell
py -3.10 NNGA_Demo/demo.py --model original
```

Choose **Select images...**, open a class folder in `bank/`, select one or more images and
press Open. Use the **left/right arrow keys** or Previous/Next buttons to navigate.

### On a new computer

You can use `git clone` below or choose **Code → Download ZIP** on GitHub and extract the
project. Run commands from the extracted repository root, the folder containing this README.
The included images and stored results are already in the repository; training data and
trained weights are separate prerequisites.

**Requirements:** Python 3.10 and the trained checkpoint. CPU inference is supported;
the recorded training experiments used a Tesla T4 GPU on Colab.

```powershell
git clone https://github.com/YusufOck/Neural-Network-and-Genens-s-Algor-thm-Project-Erasmus-.git
cd Neural-Network-and-Genens-s-Algor-thm-Project-Erasmus-
py -3.10 -m pip install -r NNGA_Demo/requirements.txt
```

Place the original last-block checkpoint at:

```text
NNGA_Demo/model/best_model.pth
```

The recorded Drive location is
`MyDrive/NNGA_OUTPUTS/resnet18_lastblock_finetune_v1/best_model.pth`.
This is the student's Drive path, **not a public download link**. For a fresh installation,
obtain the trained file from the author or the separately supplied model artifacts.
The checkpoint is not included in GitHub's Download ZIP.

Expected SHA-256:
`538f2891075f0870e450cd6aa7eda0a5e06ecb73eefd14a4f6a0cd869759d54d`.
On Windows, verify the downloaded file with:

```powershell
Get-FileHash NNGA_Demo/model/best_model.pth -Algorithm SHA256
```

Then launch:

```powershell
py -3.10 NNGA_Demo/demo.py --model original
```

Examples for loading selected bank images:

```powershell
py -3.10 NNGA_Demo/demo.py --model original --class brain_glioma --count 3
py -3.10 NNGA_Demo/demo.py --model original --images "NNGA_Demo/bank/brain_glioma/01.jpg"
```

The bank contains **five test images per class, 130 in total**. The default twelve-image
illustration was selected as ten correct and two incorrect original-model predictions;
they illustrate the original model used in the report. Folder selection chooses
input files; the network still predicts across all 26 outputs. Selection metrics describe
the currently loaded labelled images, while the full-test panel shows the recorded benchmark.

The app also retains an optional Robust profile from earlier experiments, outside the final
report scope. Its no-argument/Windows-launcher default is still Robust; use `--model original`
for the report-aligned workflow above. Both profiles and their checkpoint paths are documented
in the demo guide. The full 130,000-image dataset is **not required** for the included bank.

See the **[English demo guide](NNGA_Demo/README.md)** for controls, label lookup, checkpoint
verification, Grad-CAM interpretation and troubleshooting.

## Dataset and labels

### Where to download the dataset and where to put it

Download the archive from the [official Kaggle dataset page](https://www.kaggle.com/datasets/obulisainaren/multi-cancer).
Kaggle may require sign-in and acceptance of its access terms. The source ZIP is approximately
8.62 GiB and is supplied separately from this repository. Extract it so the eight parent
folders are directly inside this local directory:

```text
archive/Multi Cancer/Multi Cancer/
├── ALL/
├── Brain Cancer/
├── Breast Cancer/
├── Cervical Cancer/
├── Kidney Cancer/
├── Lung and Colon Cancer/
├── Lymphoma/
└── Oral Cancer/
```

Check the nesting after extraction: pass the directory containing these eight folders to
`--data-dir`. Do not point the trainer at the outer ZIP or an extra parent directory.
In the recorded Colab runs the extracted path was
`/content/NNGA_DATA/Multi Cancer/Multi Cancer`; the Drive ZIP was
`MyDrive/NNGA_DATA/Multi Cancer.zip`.

### Class inventory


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
| [NNGA_Demo/demo.py](NNGA_Demo/demo.py) | Interactive application |

## Training and reproduction

Local development uses **Python 3.10**. Recorded Colab runs include their actual Python,
package versions and Tesla T4 environment in the experiment artifacts.

For the full development environment, from the repository root:

```powershell
py -3.10 -m pip install -r requirements.txt
py -3.10 src/train.py --help
py -3.10 -m pip install pytest
py -3.10 -m pytest -q
```

### Example local training command

After installing the full dependencies and placing the dataset, this PowerShell command
starts a new SmallCNN reproduction run. It is an executable example, not a command needed
to view existing results. Choose a new output directory for each new run.

```powershell
py -3.10 src/train.py `
  --model small_cnn --target-level subclass `
  --data-dir "archive/Multi Cancer/Multi Cancer" `
  --split-manifest research/splits/practical_leakage_reduced_split_v1.csv `
  --output-dir artifacts/reproduction_smallcnn `
  --experiment-type reproduction --epochs 25 --batch-size 32 `
  --learning-rate 0.001 --weight-decay 0.0001 --dropout 0.35 `
  --normalization imagenet --augmentation minimal --seed 42 `
  --num-workers 2 --early-stopping-patience 0
```

The run writes `history.csv`, `test_metrics.json`, `classification_reports.json`,
`test_predictions.csv`, learning curves, confusion matrices and checkpoints to its output
directory. A CUDA GPU is used when available; the recorded full experiments used T4 GPUs.
The model loader always receives the saved split manifest for a reportable comparison.

### Recorded Colab training workflows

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

Last-block fine-tuning requires the specified frozen-head initialization checkpoint.
Resume a completed or interrupted run only through its recorded contract. The
[reproducibility guide](docs/REPRODUCIBILITY.md) explains data placement and dependencies.

## Results and visual evidence

### Saved experiment directories

| Experiment | Recorded outputs |
|---|---|
| Frozen-head ResNet18 | [resnet18_26leaf_baseline_v1](research/model_results/resnet18_26leaf_baseline_v1/) |
| SmallCNN | [smallcnn_26leaf_baseline_v1](research/model_results/smallcnn_26leaf_baseline_v1/) |
| Last-block fine-tuning | [resnet18_lastblock_finetune_v1](research/model_results/resnet18_lastblock_finetune_v1/) |
| GA/random proxy search | [ga_resnet18_lastblock_search_v1](research/model_results/ga_resnet18_lastblock_search_v1/) |
| Winners' full training/validation confirmation | [ga_random_full_confirmation_v1](research/model_results/ga_random_full_confirmation_v1/) |
| Frozen candidates' shared test | [ga_random_shared_test_v1](research/model_results/ga_random_shared_test_v1/) |

For baseline folders, `test_metrics.json` stores overall scores, `classification_reports.json`
stores per-class precision/recall/F1, `history.csv` stores epoch values, and `learning_curves.png`
plus `leaf_confusion_matrix.png`/`parent_confusion_matrix.png` provide plots. Larger original
prediction packages and weights remain in Drive; verification summaries describe the compact
evidence retained in Git. These stored results can be inspected without downloading the dataset.

### Direct visual and numerical evidence

| Evidence | Open |
|---|---|
| Baseline scores, histories and confusion matrices | [Model results index](research/model_results/README.md) |
| Original last-block accuracy, macro-F1 and loss | [test_metrics.json](research/model_results/resnet18_lastblock_finetune_v1/test_metrics.json) |
| Class-wise precision, recall and F1 | [classification_reports.json](research/model_results/resnet18_lastblock_finetune_v1/classification_reports.json) |
| Correct and incorrect image examples | [Prediction panel](research/final_report/figures/17_prediction_examples.png) |
| Detailed confusion matrix | [Leaf matrix](research/model_results/resnet18_lastblock_finetune_v1/leaf_confusion_matrix.png) |
| Grad-CAM examples | [Seven contact sheets](research/model_results/resnet18_lastblock_finetune_v1/gradcam_v1/contact_sheets/) |
| Confidence and error analysis | [Audit folder](research/model_results/resnet18_lastblock_finetune_v1/error_analysis_v1/) |

![Grad-CAM examples](research/final_report/figures/15_gradcam_examples.jpg)

## Documentation and report

The English report contains **21 figures, 14 numbered data tables and 18 references**.

- [Final PDF](deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.pdf)
- [Editable DOCX](deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.docx)
- [Examiner guide: questions and evidence locations](docs/EXAMINER_GUIDE.md)
- [Offline demo setup and controls](NNGA_Demo/README.md)
- [Methods and validation](docs/METHODS_AND_VALIDATION.md)
- [Experiments and results](docs/EXPERIMENTS_AND_RESULTS.md)
- [Repository and evidence guide](docs/REPOSITORY_GUIDE.md)
- [Graphics catalogue](docs/MODEL_EVALUATION_GRAPHICS.md)
- [Submission index](docs/SUBMISSION_README_EN.md)

## Troubleshooting

| Situation | What to check |
|---|---|
| Missing `best_model.pth` | Obtain the original trained checkpoint and place it in `NNGA_Demo/model/`; installing dependencies does not download project weights |
| Missing robust checkpoint at startup | Launch the report workflow with `--model original`; no-argument startup retains the optional historical Robust default |
| Checkpoint hash mismatch | Check the selected model, filename and SHA-256 against `NNGA_Demo/config/model_profiles.json` |
| `No module named torch` or similar | Install `NNGA_Demo/requirements.txt` using the same `py -3.10` interpreter used to launch the app |
| Window fails to open | Read `NNGA_Demo/output/window.log`, or run the command in a terminal to see the exception |
| Dataset directory not found | `--data-dir` must point to the folder containing ALL, Brain Cancer and the other six parent folders |
| Unknown true label for a new image | Prediction still works; automatic truth lookup is available for the supplied bank or checked original dataset files, not arbitrary renamed images |
| Slow first inference | Model loading and Grad-CAM run before navigation; CPU works for the small demo, while full training was performed on GPU |
| Split-manifest validation fails | Use the committed fixed CSV unchanged and check the recorded hash; do not generate a different split for the reported comparison |

## Evaluation scope

Results describe the fixed Multi Cancer source benchmark. The dataset has no patient/slide IDs; grouping controls known image families, while
unknown relationships may remain. Parent scores summarize dataset groups, and Grad-CAM visualizes
class-score influence. The system is an educational classification project rather than a
clinically validated diagnostic tool. Historical experiment records are preserved in `research/`.

## References

The report provides the full bibliography, including the dataset, ResNet/ImageNet, Grad-CAM,
AdamW, perceptual hashing and genetic algorithms. Related implementation review includes
[RoupB/cancer-app](https://github.com/RoupB/cancer-app); published third-party scores are
distinguished from the locally recorded experiments.
