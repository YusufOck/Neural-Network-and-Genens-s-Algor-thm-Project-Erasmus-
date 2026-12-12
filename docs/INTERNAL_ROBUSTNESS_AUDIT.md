# Fixed-model internal robustness audit

Status: the full Colab audit completed; all 396 source artifacts and 312,000 predictions were
independently verified. [Results and visual evidence](../research/model_results/resnet18_internal_robustness_v1/README.md).

The audit measures how the existing 26-leaf last-block ResNet18 responds to reduced image quality.
It uses the exact same 19,500 test images and checkpoint as the completed internal benchmark.
The external LungHist700 experiment measures a different question: transfer to an independent
source. Both experiments belong in the project evidence.

[Open the notebook in Colab](https://colab.research.google.com/github/YusufOck/Neural-Network-and-Genens-s-Algor-thm-Project-Erasmus-/blob/main/notebooks/resnet18_internal_robustness_colab.ipynb)

## Frozen design

One clean condition and three levels on each of five axes give 16 conditions and 312,000
predictions. Every condition uses all 26 leaves, with 750 images per leaf. All conditions are
reported, including any improvements, small effects, or large declines.

| Corruption | Mild | Moderate | Severe |
|---|---:|---:|---:|
| Gaussian blur radius on the 224-pixel input | 0.5 | 1 | 2 |
| Downsampled square side, then bilinear resize back to 224 | 160 | 112 | 64 |
| JPEG quality, RGB with chroma subsampling 2 | 70 | 40 | 15 |
| Brightness multiplier (darkening) | 0.85 | 0.65 | 0.45 |
| Saturation multiplier | 0.7 | 0.4 | 0 |

The image is decoded as RGB and resized using the original evaluation transform. One corruption
is then applied before tensor conversion and ImageNet normalization. Clean follows exactly the
original transform. No corruption combinations are evaluated in this version. The brightness
axis tests darkening, not brightening; saturation loss is not a validated histological stain model.
The labels are kept for comparison, but severe perturbations may remove discriminative evidence.

## How to run

Select **T4 GPU** and use the same Google account that owns the existing project Drive folders.
Run the five code cells in order:

1. Mount Google Drive.
2. Verify repository files, the final checkpoint and original predictions; extract/reuse the
   original `MyDrive/NNGA_DATA/Multi Cancer.zip` on Colab's local disk.
3. Run preflight. Expected: **19,500 images, 26 classes, 16 conditions, 312,000 predictions**.
   This hashes the actual test-image bytes and checks the inventory; it runs no image inference.
4. Set `RUN_ROBUSTNESS_AUDIT = True` and run the audit. Clean must first reproduce every original
   leaf prediction, with maximum confidence difference at most `0.0001`.
5. Verify the complete output manifest, create the review ZIP and download it.

Required original files:

```text
MyDrive/
  NNGA_DATA/Multi Cancer.zip
  NNGA_OUTPUTS/resnet18_lastblock_finetune_v1/
    best_model.pth
    test_predictions.csv
```

New outputs are written to `MyDrive/NNGA_OUTPUTS/resnet18_internal_robustness_v1/`.
Send `resnet18_internal_robustness_v1_review_package.zip` for independent local verification.

## Progress and interruption recovery

Each condition has 13 chunks of 1,500 images, for 208 chunks in total. Completed probability
shards and their hashes are saved atomically to Drive. `SAVED` confirms a durable chunk;
`RESUME` confirms a verified chunk was reused. An interruption can lose the current chunk.
Completed shards are retained. The final tables and figures can be regenerated from these shards.

After reconnecting, rerun cells 1–3, then cell 4 with the same settings. The contract binds code,
configuration, checkpoint, reference predictions, actual test-image bytes, software versions,
device and batch settings. If any of these change, review the mismatch before continuing in a
different environment. A completed run is hash verified instead of recomputed.

Inference may take tens of minutes to a few hours on Colab/T4 depending on CPU decoding,
Drive I/O and GPU availability. Use the clean chunk timings to estimate the remaining chunks;
the estimate excludes final export and rendering. There is no model training in this stage.

## Where to look after completion

| Output | Purpose |
|---|---|
| `summary.json` | Complete experiment status, metrics and scope |
| `variant_metrics.csv` | Compact comparison and clean-to-corrupted correctness changes |
| `robustness_curves.png` | Accuracy, macro-F1 and balanced accuracy versus corruption level |
| `per_class_recall_heatmap.png` | All 26 leaves across all 16 conditions |
| `variants/<condition>/metrics.json` | Leaf/parent metrics, per-class precision/recall/F1 and confusion counts |
| `variants/<condition>/leaf_confusion_matrix.png` | Visual 26-class confusion matrix |
| `variants/<condition>/predictions.csv` | Traceable prediction and confidence for every test image |
| `chunks/<condition>/*.npz` | Complete 26-class probability vectors in fixed test-path order |
| `review_selection.json` | One path per leaf, selected before corrupted inference using seed 42 and path hashes |
| `review_index.csv` | Maps image paths to all visual comparison panels |
| `review_panels/` | 130 panels: original plus three levels, with truth, prediction and confidence |
| `clean_reproduction_gate.json` | Full internal-baseline reproduction check |
| `run_contract.json`, `progress.json`, `hash_manifest.json` | Provenance, interruption recovery and integrity |

The fixed order of the probability rows is the test rows of the saved split sorted by
`relative_path`; chunk filenames identify the half-open row range. Each variant's prediction CSV
uses the same order. Parent predictions are derived from leaf predictions.

## Interpretation

Report absolute metrics and the paired changes on identical images. A falling curve identifies
sensitivity to that specific synthetic perturbation. A flat curve supports robustness only to
the tested levels. Internal corruption results cannot establish external-source generalization,
and the already observed test set is not used to select a new model or preferred transformation.

Implementation: [`src/evaluate_internal_robustness.py`](../src/evaluate_internal_robustness.py).
Frozen settings: [`config/internal_robustness_resnet18_v1.json`](../config/internal_robustness_resnet18_v1.json).
Turkish experiment plan: [`research/INTERNAL_ROBUSTNESS_RESNET18_V1_PLAN_TR.md`](../research/INTERNAL_ROBUSTNESS_RESNET18_V1_PLAN_TR.md).
