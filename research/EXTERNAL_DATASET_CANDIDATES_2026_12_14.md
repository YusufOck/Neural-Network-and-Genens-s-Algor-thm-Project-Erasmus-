# External dataset compatibility screening — 14 December 2026

Initial status: source-document screening only. Follow-up on the same day completed
the CRC-VAL-HE-7K archive/input compatibility audit; no model inference, training,
checkpoint selection or modification of the fixed split occurred. Updated evidence:
[CRC input audit](dataset_audits/crc_val_he_7k_v1/README.md). Historical candidate
descriptions below preserve which facts were pending at initial screening.

## User-confirmed evaluation scope

On 14 December 2026 Mehmet explicitly chose evaluation only on external images whose
ground-truth categories meaningfully match existing trained leaves. A dataset may
cover a subset of the 26 leaves; it need not contain all 26. Determine eligibility
from documented labels, modality and target semantics before inference, never from
whether the model predicts correctly. Exclude unknown or ambiguous categories from
the scored known-class cohort and report their counts and reasons. Do not silently
map every normal/benign label or every cancer subtype to the nearest available leaf.
Unknown-class rejection is outside this requested experiment scope.

Keep the model's native 26-output decision unchanged in the primary evaluation. If
an eligible colon_aca image receives breast_malignant, this is a genuine known-class
generalization error and stays in the metric. Restricting the logits to the known
organ is a separate conditional analysis, not required by filtering input labels.
Previous LungHist700 results are retained: ACA and SCC are trained targets, with the
normal-to-benign-tissue mapping limitation already documented. This decision does
not itself authorize another inference run or training.

## Purpose and selection criteria

Mehmet requested additional external datasets compatible with the existing model.
Choose candidates by organ, imaging modality, diagnostic label definitions, physical
scale/context, provenance and practical access before viewing prediction results.
Compatible labels do not imply matching image distributions or high accuracy.
Retain LungHist700 and all its preprocessing variants as a completed external result.
It is a valid lung-H&E challenge with acquisition and scale differences, rather than
an invalid experiment simply because performance was low.

The local source audit identifies LC25000 as the lung/colon source and a cleaned
BreaKHis collection as the breast source (research/DATASET_MASTER_AUDIT_TR.md,
sections 5.3 and the lung/colon discussion; archive/README.md lists source links).
The archive README's medical descriptions are not authoritative label definitions.

## Candidate 1: CRC-VAL-HE-7K — practical colon subset candidate

Official record: https://zenodo.org/records/1214456
DOI: 10.5281/zenodo.1214456. License: CC BY 4.0.

The authors describe 7,180 H&E patches from 50 colorectal adenocarcinoma patients,
224 x 224 pixels at 0.5 microns/pixel. Their record states these patients do not
overlap the companion NCT-CRC-HE-100K cohort; this statement alone does not establish
byte-level independence from our local collection. The CRC-VAL archive is 800.3 MB,
MD5 2fd1651b4f94ebd818ebf90ad2b6ce06. The companion 100K corpus has nine tissue
categories and an explicitly color-normalized version and a separate NONORM version.
Do not silently treat either companion version as the 7K test archive.

Proposed semantic subset, subject to inspecting the actual archive labels:

| External tissue label | Existing target |
| --- | --- |
| TUM: colorectal adenocarcinoma epithelium | colon_aca |
| NORM: normal colon mucosa | colon_bnt (benign/nonmalignant colon tissue) |

The other seven tissue categories must not be relabeled as benign colon: adipose,
background, debris, lymphocytes, mucus, muscle and cancer-associated stroma are
different tissue targets. Define the subset from ground truth before inference.
The exact retained class counts remain unverified until archive inspection.

Advantages: ready image patches, known pixel spacing, accessible modest archive,
two existing colon outputs. Limitations: small tissue fields differ from the source
LC25000 fields; normalization, stain and acquisition can differ; normal mucosa is
a narrower target than arbitrary benign tissue. It cannot evaluate all 26 leaves.
This is the first practical candidate to inspect, not a prediction of better scores.

## Candidate 2: BACH microscopy — breast subset candidate

Authors' paper: https://arxiv.org/html/1808.04277v1 (section 2.2.1).
Official repository: https://zenodo.org/records/3632035
Challenge rules: https://iciar2018-challenge.grand-challenge.org/Rules/

The authors report 400 labeled microscopy training images and 100 challenge test
images, evenly distributed over normal, benign, in situ and invasive categories.
The microscopy images are RGB TIFF, 2048 x 1536 pixels at 0.42 microns/pixel,
acquired in Portugal using a Leica DM 2000 LED microscope and ICC50 HD camera.
These are distinct from the separate BACH whole-slide/segmentation task.

Proposed subset of the public labeled microscopy collection: benign lesions map to
breast_benign; in situ and invasive carcinoma map to breast_malignant. Normal tissue
is excluded from this lesion-class comparison rather than silently equated with a
benign tumor. With the paper's balanced 400-image cohort this proposes 300 images,
but accessible archive contents, counts and labels must first be verified. Treat
that published training cohort as external to our model, not as the hidden BACH
challenge test. Use macro-F1 and per-class recall because the merged labels differ
in support. Dataset size, current downloadable files and overlap checks are pending.

Advantages: microscopy images and lesion labels align with our breast branch;
documented provenance differs from BreaKHis. Limitations: field size, magnification,
stain and carcinoma composition may differ. No evidence yet that it is physically
closer to our processed images. Rules currently state CC BY-NC-ND; attribute the
dataset and check the archive's terms before any redistribution.

## Screened alternatives

- LC25000: its five labels match our lung/colon branch, but this is the existing
  source, not a new independent external cohort. Mirrors and original images may
  overlap training relatives. https://arxiv.org/abs/1912.12142
- Dartmouth lung: 143 H&E whole slides of lung adenocarcinoma with five growth-pattern
  labels, roughly 50 GB across four archives. It lacks a complete normal/ACA/SCC
  comparison and requires a separate slide-to-patch protocol; lower practical
  priority for this deadline. https://bmirds.github.io/LungCancer/
- WSSS4LUAD: adenocarcinoma tissue-segmentation labels do not directly define our
  lung normal/ACA/SCC image-classification target. https://arxiv.org/abs/2204.06455
- Zenodo 8368163: lung cell-nuclei classification collection; the landing page does
  not establish a matching three-diagnosis image target. Not accepted as compatible
  from its organ name alone. https://zenodo.org/records/8368163

## Proposed next audit (not executed)

Update: this input audit has now completed. All7,180 source images decoded; the
eligible subset is TUM1,233 + NORM741 =1,974, excluding5,206 other tissue targets.
Exact encoded overlap against130,000 fixed-manifest images and canonical RGB224
overlap against10,000 colon images were zero. Single-orientation pHash minimum
distance10; six nearest pairs and eight seeded comparison pairs were viewed.
There are visible stain/context differences and no verified local physical scale.
Accept as a known-label subset candidate for a subsequent frozen-model experiment,
not as evidence of high accuracy or perfect independence. Model evaluation remains
not started. The following text is the original proposed audit scope:

Inspect CRC-VAL-HE-7K first: verify archive integrity, ground-truth counts, provenance
and detectable overlaps; compare representative fields to the local colon images
without model predictions. Specify the label map and preprocessing in advance.
Freeze which existing checkpoint(s) will be evaluated before opening new results.
Report native 26-way prediction as primary; any colon-restricted two-way result is
a separate conditional task. No new training on the external images is authorized
by this dataset search. Do not select datasets or checkpoints using favorable scores.

The screening found two useful subset candidates; it has not verified an independent
dataset covering all 26 heterogeneous labels, nor demonstrated superior performance
or perfect physical compatibility for either candidate.
