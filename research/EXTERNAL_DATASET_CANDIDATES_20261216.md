# External-cohort search and submission decision — 16 December 2026

Status: literature/metadata screening only. No new dataset inference or training has run.
There is no measured or guaranteed 80% accuracy for any new candidate. Suitability is based
on labels, modality, acquisition information and provenance, not on selecting a favourable score.

## First priority: a separate oral normal / OSCC collection

Official record: [Bahaa, Mendeley Data, DOI 10.17632/7m9zkcx539.1](https://data.mendeley.com/datasets/7m9zkcx539/1).
The record describes 1,714 H&E JPEG images at 1600×1200 from 115 cases at Alexandria University:
848 OSCC and 866 normal images; both 100× and 400× total magnifications are represented.
Dataset publication: 15 February 2026; licence CC BY 4.0. Related
[dataset paper](https://www.melba-journal.org/papers/2026:037.html).

Candidate mapping: normal→`oral_normal`, OSCC→`oral_scc`. These are a close semantic/modality
match to the source oral task. They are still proposed mappings pending file-level verification.
Grades are not new 26-class outputs; OSCC grades would remain within `oral_scc`.

The original Multi Cancer oral branch is derived from the 1,224-image/230-patient collection
described by [IBIA](https://ibdc.dbt.gov.in/ibia/study_details_print/HISTOS_1000000016/).
The differing collection provenance supports considering the new cohort as an external
candidate; it is not a completed local patient-independence or duplicate-exclusion audit.

Access finding: the public dataset description was readable. Two attempted public file-list
API requests returned HTTP 403. No file listing, archive or patient-ID structure was obtained.
This is an access limitation of those requests, not evidence that the dataset is unavailable.
No browser/computer UI was used to bypass it and no large archive was downloaded.

## Second priority: BACH breast microscopy

Official [challenge dataset description](https://iciar2018-challenge.grand-challenge.org/Dataset/)
and [Zenodo deposit](https://zenodo.org/records/3632035). The labelled microscopy cohort has
400 H&E images: 100 each normal, benign, in-situ carcinoma and invasive carcinoma, at 2048×1536.
An initial conservative proposal is to inspect benign→`breast_benign` and invasive→
`breast_malignant` (200 images total); normal tissue is not automatically a benign lesion,
and in-situ mapping should be justified before inclusion. Eligibility must be frozen from
label semantics, without viewing prediction performance. Access: the main official archive
is 10.4 GB and includes more than the microscopy subset. No download or inference started.

The source breast branch is a cleaned BreaKHis derivative; BACH has different collection
provenance. Overlap screening remains to be done. No claim is made that BACH must be easier
or will yield a higher score. Its size, field of view and patch preparation differ too.

## Sources that must not be mistaken for an independent new cohort

- LC25000 already supplies the source lung/colon branch. A Kaggle re-upload with the same
  five labels is not automatically external. [Original LC25000 paper](https://arxiv.org/abs/1912.12142).
- BreaKHis, the Jun Cheng/Figshare three-tumour MRI collection, SIPaKMeD and the original
  1,224-image oral collection are upstream sources of this project. A different filename
  or upload date does not establish a new cohort.
- Gazi Brains 2020 is primarily HGG/normal, not an exact three-brain-leaf replacement.
  Its healthy images have no supported normal-brain leaf in this model. It is not the
  first deadline candidate. [Primary benchmark paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12192951/).
- ORCHID is another potential oral resource, but label/granularity and access checks were
  not completed in this screening. It is not a ready-to-run cohort here.

## Frozen-model evaluation proposal, if a new cohort is obtained

1. Inventory files/labels, verify decoded images, establish the full eligible denominator and
   document patient IDs where actually available. Screen detectable source overlap.
2. Freeze eligibility/mapping, the existing original checkpoint and preprocessing before
   inference. All 26 outputs remain available; no organ input or external weight updates.
3. If the stain checkpoint is included as a secondary comparison, freeze and report both
   models before any scores are inspected; do not keep only the better model.
4. Report accuracy, supported-class macro-F1, balanced accuracy, per-class recall, confusion
   matrix and outside-target predictions on every eligible image. Report magnification
   subgroups where metadata supports them; these are not additional independently chosen tests.
5. Preserve every result. An 80% target is an aspiration, not a cohort-inclusion rule. Another
   paper's trained-on-target score does not predict this frozen source-only model's transfer.

## What is already ready for submission

The complete 43-page report, all 26 figure interpretations, original and follow-up numerical
evidence, source-code repository and previously verified live-demo replay are ready as
recorded artefacts. A new search does not create a new performance result. For today's or
tomorrow's meeting, use the completed experimental record and describe this oral candidate
as future evaluation unless a complete frozen-model run actually finishes.

## Actual source / external photograph pair

[Side-by-side comparison](dataset_audits/external_search_20261216/source_vs_crc_colon_aca.png)
and [provenance](dataset_audits/external_search_20261216/example_provenance.json).
This is the first previously frozen seed-42 CRC pair, not a prediction-selected example.
Both truth labels map to `colon_aca`; source 512×512 and external 224×224 are displayed without
recolouring or cropping. The original model correctly classified this external example
(`colon_aca`, confidence 0.994201), while the subsequent stain-control/stain models predicted
`lymph_mcl`. One pair cannot explain the cause or represent the full external error rate.
