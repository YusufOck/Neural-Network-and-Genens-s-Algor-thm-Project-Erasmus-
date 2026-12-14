# CRC-VAL-HE-7K input compatibility audit

Completed locally on 14 December 2026 using Python 3.10.11. This is a dataset audit,
not model evaluation: no predictions, optimization, checkpoint selection or split
modifications occurred. The complete raw archive stays in ignored
`artifacts/external_crc7k/CRC-VAL-HE-7K.zip`.

## Decision

Accept a **known-label colon subset as a candidate for fixed-model external testing**.
The correspondence is based on published tissue labels and H&E modality, not on
model predictions. This does not establish equal acquisition conditions, a matched
physical field of view, or better model accuracy than LungHist700.

| Source label | Existing target | Verified images | Interpretation |
| --- | --- | ---: | --- |
| TUM | colon_aca | 1,233 | Colorectal adenocarcinoma epithelium |
| NORM | colon_bnt | 741 | Normal colon mucosa: a narrower nonmalignant-tissue subset |
| Seven other categories | Excluded | 5,206 | Different tissue targets; not all benign colon |
| All source images | — | 7,180 | All opened and decoded successfully |

This compares a nonmalignant mucosa region against tumor epithelium. Normal mucosa
from a cancer patient's specimen is not evidence that the whole patient is healthy.
The excluded categories are ADI1,338, BACK847, DEB339, LYM634, MUC1,035, MUS592 and
STR421. The selection includes every available image in the two eligible categories.
It is not a handpicked favorable-image subset. Always predicting TUM would already
give 62.4620% accuracy in this imbalanced cohort; macro-F1, balanced accuracy and
per-class recall are needed alongside accuracy in a later evaluation.

## Integrity and detectable overlap

- Official archive: 800,276,929 bytes; MD5 `2fd1651b4f94ebd818ebf90ad2b6ce06`.
- Locally measured SHA-256:
  `1bcb631804a7136dbea427bc83826f2b6b6f61939470d8aec4aede93bfaaf1af`.
- All 7,180 image members are RGB TIFF at224x224. ZIP reads checked member CRCs;
  Pillow verify and RGB decoding succeeded for every image.
- All1,974 eligible encoded SHA-256 hashes and canonical RGB224 hashes are distinct.
- Encoded exact-match screening covered all130,000 local manifest images. **No local
  image shared an eligible external file's byte count**, so byte-identical copies
  are impossible in this comparison; no unnecessary local content hashes were run.
- Canonical RGB224 bilinear-resize comparison against all10,000 local colon images:
  zero equal signatures. This is decoded RGB224 equality, not proof against crops.
- Single-orientation64-bit pHash comparison:19,740,000 external/local colon pairs.
  Minimum distance10; none of the1,974 external images had a nearest distance<=8.
  Nearest distances:10(1),12(20),14(197),16(1,029),18(722),20(5).
- The six globally nearest pairs were visually opened for a non-expert comparison.
  No obvious exact visual reuse was apparent at contact-sheet resolution. Similar
  gland layouts occur in different tissues, including cross-label nearest pairs;
  pHash was not used to assign medical labels or exclude difficult images.
- These checks do **not** prove absence of all transformed/cropped relatives or
  establish patient-level independence. No patient IDs were inferred from filenames.

Local scope is the SHA-verified existing manifest
`999bf7a9bd1bba9f2957a9db0e13ae72adb3ecb8fdbc1f33cce40b083c1cf171`.
The two already-known oral `.bak.jpg` files are outside it and were left unchanged.
An initial folder-count guard stopped at130,002 files; after binding the audit to
the fixed manifest, it completed over exactly130,000 accepted paths. Downloaded
data was reused and no source image was deleted or altered.

## Visual comparison and scale

Four examples per eligible class were selected using seed42, before any prediction.
All eight source-comparison pairs and the six nearest-pHash pairs were opened.
These are illustrative, AI-assisted observations, not pathology relabeling.

Local examples tend toward brighter blue/purple staining; the selected external
examples appear darker pink/magenta, with differences in contrast, tissue context
and apparent cell scale. Both show tissue microscopy rather than a different
modality such as CT. Visual resemblance does not establish physical magnification.

The official record specifies0.5 microns/pixel for the external224px tiles, giving a
112-micron-wide field. Local processed colon images are512x512. The LC25000 paper
describes768x768 square crops from1024x768 source images and subsequent augmentation;
the processed local files do not provide calibrated pixel spacing. Resizing both
to224 pixels therefore cannot guarantee the same physical tissue area. This is an
explicit acquisition/context shift, not an unknown-class experiment.

Thumbnails fit264px boxes without upscaling; external224px tiles retain native pixel
dimensions on these pages. They must not be used to measure relative cell sizes.

![Adenocarcinoma: local left, external right](source_comparison_colon_aca.jpg)

![Nonmalignant colon mucosa: local left, external right](source_comparison_colon_bnt.jpg)

The nearest-pHash review is in [closest_phash_review.jpg](closest_phash_review.jpg).

## Evidence and reproduction

- [summary.json](summary.json): counts, scope, archive integrity and overlap results.
- [external_inventory.csv](external_inventory.csv): all7,180 image signatures/labels.
- [eligible_images.csv](eligible_images.csv): frozen1,974-image eligible cohort.
- [local_colon_inventory.csv](local_colon_inventory.csv): all10,000 local colon hashes.
- [nearest_local_colon_phash.csv](nearest_local_colon_phash.csv): one nearest local
  colon neighbor per eligible external image; not a duplicate verdict.
- [visual_sample_manifest.csv](visual_sample_manifest.csv): all eight seeded pairs.
- [visual_review.json](visual_review.json): declared visual-review scope and limits.
- [verification_summary.json](verification_summary.json): independent full inventory
  join/count/eligibility checks,17 nearest distances recomputed with Python integer
  bit counts, and25 raw archive-member SHA-256 spot checks; all passed.
- [artifact_hashes.json](artifact_hashes.json): byte integrity for the evidence files.

From the project root, run:

```powershell
py -3.10 scripts/audit_external_crc7k_compatibility.py
```

The existing archive is size/MD5-checked and reused. An interrupted download resumes
from the `.part` file when the server supports HTTP ranges. The audit regenerates
image inventories and comparisons; it does not resume a partly computed inventory.
Runtime dependencies are NumPy>=2.0, Pillow and requests; the existing project's
pHash implementation is reused. No third-party model code was executed.

## Next experiment, not yet executed

Prepare the fixed-model Colab evaluation only after this input audit. Freeze the
checkpoint identities and preprocessing before seeing new model outputs. The
primary task keeps all26 output choices; predicting breast tissue for a genuine
colon_aca input is counted as an error. If a colon-only two-class logit restriction
is included, it is separately labeled conditional performance. Report every eligible
image, per-class results, confusion matrices and reproducible example predictions.
Do not retrain on these images, tune normalization/crops from their accuracy, or
replace LungHist700's completed results. No claim about all26 classes follows from
this two-class cohort.

## Sources and attribution

- Kather, Halama and Marx. [Official dataset record and CC BY4.0 archive](https://zenodo.org/records/1214456),
  DOI10.5281/zenodo.1214456. The record reports50 patients and no overlap with the
  companion100K cohort; individual patient linkage was not verified from this archive.
- Borkowski et al. [LC25000 source paper](https://arxiv.org/abs/1912.12142), image acquisition
  and augmentation sections. Existing local source mapping:
  [DATASET_MASTER_AUDIT_TR.md](../../DATASET_MASTER_AUDIT_TR.md).

External illustrative thumbnails: Kather, Halama and Marx, CC BY4.0; resized for
display. Local thumbnails: existing Multi Cancer/LC25000 images, source attributed
above. This repository does not redistribute the full external archive.
