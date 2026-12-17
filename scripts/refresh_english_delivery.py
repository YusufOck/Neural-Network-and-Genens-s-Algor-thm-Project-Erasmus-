"""Refresh English examiner entrypoints; preserve historical experiment records."""
from pathlib import Path
import json
import re
import subprocess

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'artifacts/github_final_20261217'
WORK.mkdir(parents=True,exist_ok=True)


def write(path,text):
    (ROOT/path).write_text(text.strip()+'\n',encoding='utf-8')


def main():
    p=ROOT/'README.md'; text=p.read_text(encoding='utf-8')
    if '## Quick start: run the desktop demo' in text:
        print('The newer project-first README is present; preserving the final delivery documentation.')
        return
    if '**Current course submission' not in text:
        # A resumed run starts from the recorded pre-publication README, not a
        # partially rewritten document. This does not change model evidence.
        text=subprocess.check_output(['git','show','0cc33cd:README.md'],cwd=ROOT).decode('utf-8')
    start=text.index('**Current course submission')
    end=text.index('This repository contains',start)
    text=text[:start]+'''## Final submission and examiner navigation

**Updated 17 December 2026. All review entrypoints below are in English.**

| Open | Contents |
|---|---|
| **[Final report — PDF](deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.pdf)** | User-exported report for reading and discussion |
| **[Final report — Word](deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.docx)** | Editable English report: 29 figures, 19 numbered data tables, 18 references |
| **[Examiner guide](docs/EXAMINER_GUIDE.md)** | Questions, numerical evidence, visuals, code and notebook locations |
| **[Offline demonstration](NNGA_Demo/README.md)** | Setup, image selection, keyboard controls, metrics and Grad-CAM |
| [Repository guide](docs/REPOSITORY_GUIDE.md) | Detailed code and evidence directory map |
| [Reproducibility](docs/REPRODUCIBILITY.md) | Environments, data placement and experiment commands |

The current report covers source-dataset classification and controlled-corruption robustness.
Obsolete report drafts and delivery archives were removed from the current tree. Historical
research evidence remains available; original development logs and personal study notes retain
their original language and are not required for examiner review.

'''+text[end:]
    text=re.sub(r'\*\*Current follow-up — 15 December 2026:.*?(?=\| Item \|)', '',text,flags=re.S)
    start=text.index('The [internal robustness audit]')
    end=text.index('## Data audit and fixed split',start)
    text=text[:start]+'''## Controlled source-image robustness

The initial audit evaluated the same 19,500 test images under 16 conditions: clean plus
three severities each of blur, resolution reduction, JPEG compression, darkening and
desaturation. This is 312,000 image-condition predictions per model, not new independent
images. Labels remain unchanged and each condition applies one corruption.

Two matched ResNet18 arms start from the same **frozen-head epoch-9 checkpoint**, train
layer4 and the classifier for 12 epochs, and use the same optimizer and validation rule.
Only the robust arm adds one random corruption to 50% of training inputs. Selection
averages clean and stress-validation macro-F1 with a 98.5% clean macro-F1 floor.
Control epoch 7 and robust epoch 12 were selected; both arms completed 12 epochs.

| Test condition | Original last-block | Matched control | Robust |
|---|---:|---:|---:|
| Clean | 99.6462% | 99.2615% | 99.5282% |
| Blur sigma 2 | 72.3897% | 77.8821% | **95.2974%** |
| Resolution 64 | 67.5538% | 74.7949% | **94.6974%** |
| JPEG quality 15 | 77.1538% | 82.2462% | **93.3692%** |
| Brightness 0.45 | 88.9333% | 86.4000% | **98.1436%** |
| Grayscale | 55.0051% | 65.5282% | **84.5487%** |

![All 16 conditions](research/final_report/source_scope_figures/23_degradation_and_recovery.png)

Robust exceeds its matched control in accuracy and macro-F1 in **all 16 conditions**.
Its clean score remains slightly below the original baseline. The matched pair is the
primary augmentation comparison; the historical baseline uses a different selection rule.
This follow-up was designed after observing initial test failures and is exploratory.

![Recovery and remaining-error examples](research/final_report/source_scope_figures/28_corruption_examples.png)

[All 16 numeric conditions](research/model_results/resnet18_controlled_robustness_internal_v1/comparison_metrics.csv),
[training evidence](research/model_results/resnet18_controlled_robustness_training_v1/),
[comparison evidence](research/model_results/resnet18_controlled_robustness_internal_v1/),
[image panels](research/model_results/resnet18_controlled_robustness_internal_v1/before_after_panels/),
[training protocol](docs/CONTROLLED_ROBUSTNESS_TRAINING.md).

'''+text[end:]
    text=text.replace('## Best-model evidence','''### Reading the learning curves

Online training measurements include random flip/rotation, active dropout and weights
changing within each epoch. Validation uses the end-of-epoch model with deterministic
preprocessing and dropout disabled. These differences can explain validation exceeding
online training; their individual effects were not isolated by an ablation. Validation loss
increases at epochs 6, 10 and 12; the raw curves are not smoothed. The first point follows
training from a pretrained, head-adapted model, not a random network.

Balanced leaf support makes accuracy equal balanced accuracy. Macro-F1 is computed separately
and happens to be close because of the class-wise error pattern; balance does not make it
identical to accuracy. Curve shape alone does not establish absence of data leakage.

## Best-model evidence''')
    text=text.replace('| [`src/`](src/) |','| [`NNGA_Demo/`](NNGA_Demo/) | Offline inference app, 130-image bank and English instructions |\n| [`src/`](src/) |',1)
    text=text.replace('- [`notebooks/resnet18_live_demo_colab.ipynb`](notebooks/resnet18_live_demo_colab.ipynb) — inference-only professor demo',
        '- [`notebooks/resnet18_internal_robustness_colab.ipynb`](notebooks/resnet18_internal_robustness_colab.ipynb)\n- [`notebooks/resnet18_controlled_robustness_training_colab.ipynb`](notebooks/resnet18_controlled_robustness_training_colab.ipynb)\n- [Offline professor demo](NNGA_Demo/README.md) — local inference; no Colab required')
    text='\n'.join(line for line in text.split('\n') if not any(x in line for x in ('[Current Turkish report study guide]','[Archived prior-scope defense notes]','[Meeting quick guide (Turkish','[New external-cohort screening:')))
    text=re.sub(r'### A source/external image comparison.*?(?=## Scope and limitations)', '',text,flags=re.S)
    text=text.replace('## Documentation','## Documentation\n\n- [English examiner guide](docs/EXAMINER_GUIDE.md)\n- [English offline demo instructions](NNGA_Demo/README.md)')
    text=text.replace('All reportable runs used the same split, seed 42, 224×224 inputs, validation macro-F1 checkpoint','All baseline and search runs used the same split, seed 42, 224×224 inputs, validation macro-F1 checkpoint')
    text=text.replace('The manually configured last-block fine-tuned ResNet18 remains the strongest test result.','Among the three original baselines, the manually configured last-block ResNet18 has the highest test accuracy.')
    write('README.md',text)

    write('NNGA_Demo/README.md', '''# Offline 26-class demonstration

**Mehmet Yusuf Ocak — Erasmus, Neural Networks and Genetic Algorithms**

This application runs the original last-block ResNet18 checkpoint locally. It recomputes
26-class predictions and Grad-CAM; no training or Google Colab connection is needed.
The interface is in English. Native file-dialog buttons follow the operating-system language.

## Setup and launch

On the prepared Windows computer, double-click `Demo_Ac.vbs`. Alternatively, from this
directory run:

```powershell
py -3.10 -m pip install -r requirements.txt
py -3.10 demo.py
```

The prepared installation already contains dependencies and `model/best_model.pth`.
**Model weights are excluded from Git.** A fresh clone needs that checkpoint separately,
from the original Drive path `NNGA_OUTPUTS/resnet18_lastblock_finetune_v1/best_model.pth`.
Place it at `NNGA_Demo/model/best_model.pth`. Expected SHA-256:
`538f2891075f0870e450cd6aa7eda0a5e06ecb73eefd14a4f6a0cd869759d54d`.
Model construction does not download ImageNet weights; the saved checkpoint supplies weights.
CPU inference is supported. First inference/Grad-CAM can take longer than navigation.

## Controls

| Action | Control |
|---|---|
| Next / previous image | Right / left arrow, or Next / Previous buttons |
| Load images | Select images... button or O key |
| Select multiple files | Ctrl-select in the native file picker |
| Exit | Esc or close the window |

The picker starts in `bank/`, with five test images per leaf: 130 images across 26 folders.
The bank was selected with seed 20261216 without correctness/confidence filtering.
The default twelve illustrations were deliberately selected as ten correct and two incorrect
examples; neither selection is a new benchmark. Loading a new selection recomputes the app's
selection metrics. Cancelling leaves the previous selection unchanged.

```powershell
py -3.10 demo.py --class brain_glioma --count 3
py -3.10 demo.py --images "bank/brain_glioma/01.jpg" "bank/brain_glioma/02.jpg"
```

Folder selection and `--class` only choose files. They never restrict the 26 model outputs.
The true label is used for scoring after prediction, not supplied to the neural network.

## What is displayed?

- Original image; predicted leaf and known true leaf; split membership when available.
- Maximum softmax probability, probability of the true class, top-three predictions and image loss.
- Grad-CAM for the predicted class; for incorrect labelled cases, a separate true-class map.
- Accuracy, macro-F1, balanced accuracy, macro precision/recall and mean loss for the current
  labelled selection. Macro averages cover classes supported by true labels in that selection.
- Confusion matrix when more than one class is involved; otherwise a selection summary.
- Separately labelled recorded full-test metrics for 19,500 images. These are stored evidence,
  not a fresh full-test evaluation every time the application opens.

The default model is the original last-block baseline, **not the separate robust checkpoint**.
Its recorded leaf accuracy is 99.6462%, with 69 errors. A training image loaded manually is marked
as train and must not be presented as held-out test evidence.

## Label lookup and Grad-CAM

Bank/default labels come from checked manifests. When the complete repository and original
dataset are present, original files under `archive/Multi Cancer/Multi Cancer` can also be
matched through the fixed split catalogue and content checks. A same-named copy must match
the original bytes. Unknown or modified images retain unknown truth; label-dependent metrics
are unavailable rather than guessed. Prediction remains possible without a known label.

Grad-CAM targets `layer4.1.conv2`, with a coarse 7×7 map enlarged for display. Each map is
normalized separately; its red intensity is not a class probability. Wrong predictions can
still produce strong heatmaps. Original weights are not updated during inference.

## Files and troubleshooting

| Path | Purpose |
|---|---|
| `demo.py` | Inference, metrics, Grad-CAM, image picker and navigation |
| `launch.pyw`, `Demo_Ac.vbs` | Console-free Windows launcher |
| `model/best_model.pth` | Required local weights; excluded from Git |
| `images/`, `config/samples.json` | Default illustrated selection |
| `bank/`, `config/bank.json` | Five test images per class and provenance |
| `config/model_contract.json` | Architecture, preprocessing and hash contract |
| `config/full_test_metrics.json` | Recorded full-test results |
| `output/window.log` | Local launcher error log; excluded from Git |

If the launcher fails, use `py -3.10 demo.py` to see the error, and check dependencies and the
checkpoint location. Do not rename a different checkpoint to bypass the hash contract.
''')

    write('docs/EXAMINER_GUIDE.md', '''# Examiner guide: report, evidence and implementation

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
''')
    write('docs/PROFESSOR_DEMO_GUIDE.md', '''# Professor demonstration guide

Use the [English examiner guide](EXAMINER_GUIDE.md) as the current navigation index.
Open the [final PDF](../deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.pdf)
or [editable report](../deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.docx).

Suggested order:

1. Define 26-leaf prediction and derived eight-parent evaluation.
2. Show the known-family-grouped fixed split and its verification report.
3. Compare frozen-head, SmallCNN and last-block baselines on the same test images.
4. Read the learning curves, class confusion, error examples and Grad-CAM.
5. Explain the equal-budget GA/random comparison and its one-image difference.
6. Show corruption failures and matched robustness recovery, including residual errors.
7. Launch the [offline demo](../NNGA_Demo/README.md); select test images from its bank.

The examiner guide links each step to source code, notebook, JSON/CSV results and images.
No new training is required for the meeting. The demo uses the original last-block model;
the robust checkpoint is a distinct experiment. Current-selection metrics are not a full-test
estimate. A separate slide deck is not required for the report-led presentation.
''')
    write('PROJECT_PLAN.md', '''# Completion and delivery status

**Mehmet Yusuf Ocak — Erasmus. Updated 17 December 2026.**

## Completed course-report work

- Dataset integrity and label-semantics audit: 130,000 images, 26 leaves, eight parents.
- Exact/perceptual/geometric duplicate investigation and fixed known-family-grouped split.
- Frozen-head ResNet18, from-scratch SmallCNN and last-block fine-tuning baselines.
- Test metrics, class-wise reports, histories, confusion matrices and error/calibration audit.
- Frozen-sample Grad-CAM and local offline image-picker demonstration.
- Equal-budget GA/random proxy search, full confirmation and shared-test comparison.
- Controlled source-image corruption audit and matched robustness training/comparison.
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
''')
    p=ROOT/'docs/EXPERIMENTS_AND_RESULTS.md';t=p.read_text(encoding='utf-8')
    t=t.replace('## Controlled robustness training: validation verified, comparison pending','## Controlled robustness training: completed and verified')
    write('docs/EXPERIMENTS_AND_RESULTS.md',t)
    p=ROOT/'docs/SUBMISSION_README_EN.md';t=p.read_text(encoding='utf-8')
    t=t.replace('[Meeting file map](HOCAYA_GOSTERILECEK_DOSYALAR_TR.md)','[English examiner guide](EXAMINER_GUIDE.md)')
    t=t.replace('[demo instructions](../NNGA_Demo/README_TR.md)','[English demo instructions](../NNGA_Demo/README.md)')
    write('docs/SUBMISSION_README_EN.md',t)
    p=ROOT/'research/README.md';t=p.read_text(encoding='utf-8')
    if 'Current review: [English examiner guide]' not in t:
        t=t.replace('## Primary evidence','## Primary evidence\n\nCurrent review: [English examiner guide](../docs/EXAMINER_GUIDE.md) and\n[offline demo](../NNGA_Demo/README.md). Updated robustness figures are in\n[final_report/source_scope_figures](final_report/source_scope_figures/).\n')
    write('research/README.md',t)
    p=ROOT/'.gitignore';t=p.read_text(encoding='utf-8')
    if '\n~$*\n' not in t:t+='\n# Microsoft Office temporary lock files\n~$*\n'
    write('.gitignore',t)
    (WORK/'checkpoint.json').write_text(json.dumps({'status':'english_docs_written','next':'Validate links against the staged repository; inspect diff; commit and push main.','faculty_entrypoints':['README.md','docs/EXAMINER_GUIDE.md','NNGA_Demo/README.md','docs/SUBMISSION_README_EN.md']},indent=2)+'\n')
    print('English examiner documentation written; no model or experiment modified.')


if __name__=='__main__':main()
