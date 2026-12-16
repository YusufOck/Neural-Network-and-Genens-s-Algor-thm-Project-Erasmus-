# Offline 26-class demonstration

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
