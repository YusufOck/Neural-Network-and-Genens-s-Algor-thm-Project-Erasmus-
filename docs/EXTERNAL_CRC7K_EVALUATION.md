# Fixed-model external evaluation: CRC-VAL-HE-7K

Mehmet Yusuf Ocak — Erasmus, Neural Networks and Genetic Algorithms.

Status: completed in Colab/T4 and independently verified on 14 December 2026. Native26
accuracy is 20.5674%; separately scoped conditional colon2 accuracy is 81.9149%.
[Full results and prediction panels](../research/model_results/resnet18_external_crc7k_v1/README.md).
No training or model selection occurred; the original checkpoint stays in Drive.
Instructions below document the completed protocol and safe recovery, not a request
to repeat inference. Historical preparation evidence:
[verification.json](../research/experiment_preparations/external_crc7k_v1/verification.json).

## Open in Colab

[Open the CRC-VAL-HE-7K notebook in your browser](https://colab.research.google.com/github/YusufOck/Neural-Network-and-Genens-s-Algor-thm-Project-Erasmus-/blob/main/notebooks/resnet18_external_crc7k_colab.ipynb)

Select a T4 GPU. Use the same Google account that owns the existing project Drive.
Run the five **code cells**, in order; headings and explanatory text are not cells
you need to execute.

| Code cell | Purpose | Expected result |
| --- | --- | --- |
| 1 | Connect the existing Drive | Drive connected |
| 2 | Clone/update and hash-check code/model; download the official CRC ZIP; extract and verify only eligible images | DATA_READY,1,974 images; no model loaded |
| 3 | Check environment, model/class contract and input integrity | PREFLIGHT PASSED; no image inference |
| 4 | Set `AUTHORIZE_EXTERNAL_CRC7K=True` after reviewing preflight; run/resume fixed evaluation | Eight saved prediction chunks; final metrics |
| 5 | Verify every output and download the review ZIP | ZIP download and visual preview |

The first run downloads about800MB and performs Drive/local hash checks, which may
be quiet for several minutes. Only 1,974 image predictions are required, so this
is much smaller than the earlier full training or16-condition robustness runs.
Wall time depends on network, Drive and the assigned runtime; no measured T4
runtime is claimed before execution. No new model training or paid service is
required by this protocol.

## Inputs and exact scope

The [completed input audit](../research/dataset_audits/crc_val_he_7k_v1/README.md)
verified all 7,180 source images and froze the following cohort before inference:

| Source label | Existing target | Images |
| --- | --- | ---: |
| TUM: colorectal adenocarcinoma epithelium | colon_aca | 1,233 |
| NORM: normal colon mucosa | colon_bnt | 741 |
| Other seven tissue categories | Excluded, not assigned a model label | 5,206 |

All 1,974 eligible inputs are retained regardless of their predictions. NORM is a
narrow nonmalignant mucosa target, not a declaration that the patient is healthy
or a label for every possible benign lesion. Eligibility does not establish a
matched physical scale or staining distribution.

The fixed model is the **original ResNet18 last-block model**, not a new selection
among the historical, control and robustness-trained models. It is the same
checkpoint used for the live demo and the historical LungHist700 audit:

```text
MyDrive/NNGA_OUTPUTS/resnet18_lastblock_finetune_v1/best_model.pth
SHA-256:538f2891075f0870e450cd6aa7eda0a5e06ecb73eefd14a4f6a0cd869759d54d
```

No gradient update, training augmentation, threshold search, stain normalization,
image-quality filtering by prediction, crop search or checkpoint replacement occurs.
The existing RGB -> bilinear224x224 -> tensor -> ImageNet normalization transform
is reused without modification. Model parameters and buffers are fingerprinted
before and after inference, and checkpoint file bytes are rechecked.

## Two evaluations, clearly separated

**Primary: native26.** The model retains its original 26 choices. A colon_aca input
predicted as breast_malignant is an error. Report accuracy, macro-F1 over the two
supported true leaves, balanced accuracy and per-class precision/recall/F1. A2x26
confusion matrix preserves predictions outside the colon outputs.

**Secondary: conditional colon2.** Select the colon_aca/colon_bnt logits from the
same forward pass and compare them. This assumes the organ is known and measures
a different, easier conditional task; never substitute it for native26 accuracy.
No second model or weight update is used.

The cohort is imbalanced. Always choosing colon_aca yields62.4620% accuracy; its
complete baseline metrics are saved alongside the model results. No result here
establishes external accuracy for the other 24 true classes. No patient bootstrap
is computed because individual patient linkage was not verified from the archive.
All existing LungHist700 outcomes remain part of the project evidence.

## Where files are stored

```text
Google Drive / MyDrive /
  NNGA_DATA/
    CRC-VAL-HE-7K.zip                      # official archive, downloaded automatically
  NNGA_OUTPUTS/
    resnet18_external_crc7k_v1/
      run_contract.json                   # frozen code/config/model/environment
      preflight_report.json
      chunk_manifest.json
      chunks/                             # eight hash-registered prediction chunks
      predictions.json                    # all 26 probabilities + conditional2 probabilities
      predictions.csv                     # same rows in a convenient table
      summary.json                        # primary, conditional and baseline metrics
      native_26way_confusion_matrix.png
      native_26way_confusion_counts.csv
      restricted_colon_2way_confusion_matrix.png
      restricted_colon_2way_confusion_counts.csv
      evaluation_metrics.png
      review_panels/sample_01.png ... sample_08.png
      review_panel_index.csv
      seeded_prediction_contact_sheet.jpg
      hash_manifest.json
    resnet18_external_crc7k_v1_review_package.zip
    crc7k_prepare_<timestamp>.log
    crc7k_preflight_<timestamp>.log
    crc7k_evaluate_<timestamp>.log
```

The 8 review paths were already frozen during the input audit: four per true class.
Each panel shows the source image, true label, native predicted leaf, correctness,
confidence and top3 probabilities. The full 1,974-row output, rather than a favorable
panel selection, determines performance. The source224px image is enlarged only
for display, independently of model preprocessing.

The review package includes predictions, figures, contracts, frozen source manifests,
configuration and checksums, with logs from the current notebook session. It excludes
checkpoint weights and the full dataset. Send this ZIP back for independent review.
The final cell attempts automatic download; the same ZIP is also available in Drive.

## Recover after a disconnect

1. Reconnect a T4 with the original project account and reopen this notebook.
2. Rerun code cells1–3. The Drive ZIP is verified/reused; temporary extracted images
   are restored if the runtime was replaced. Integrity verification is intentional.
3. Rerun cell4 with its flagTrue. Each complete256-image chunk is hash-checked and
   skipped. At most the in-progress chunk may need recomputation.
4. If all inference finished but rendering/packaging was interrupted, saved chunks
   are reused to regenerate missing outputs. Completed results with a verified
   artifact manifest are not rerun.
5. Run cell5 to download the evidence.

A changed code/config/checkpoint/environment contract or corrupted registered
artifact stops with a clear error. Do not delete the output folder, bypass checks,
or change the seed/manifest to force a continuation. Send the error/log for diagnosis.

## Reproducible implementation and boundaries

- [Frozen configuration](../config/external_crc7k_v1.json)
- [Evaluator](../src/evaluate_external_crc7k.py)
- [Notebook builder](../scripts/build_external_crc7k_notebook.py)
- [Focused tests](../tests/test_external_crc7k.py)
- [Official dataset and CC BY4.0 attribution](https://zenodo.org/records/1214456):
  Kather, Halama and Marx, DOI 10.5281/zenodo.1214456.

Local commands use Python 3.10; Colab records its own runtime versions without
pretending they are Python 3.10. No source-image data or model weights are pushed
to GitHub by the notebook. Test-only synthetic scores are infrastructure checks,
never reported as CRC model performance.
