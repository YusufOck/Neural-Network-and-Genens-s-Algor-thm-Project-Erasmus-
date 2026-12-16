# Submission recovery checkpoint — 16 December 2026

Current report: `deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.pdf`
and the matching `Updated.docx`. Verified again: PDF 43 pages, Appendix D present,
DOCX ZIP/XML readable and 26 embedded images. Native pagination of the latest Word
file is not verified; use the PDF for the reviewed layout.

The student-facing entrypoint is `docs/MEETING_QUICK_GUIDE_TR.md`; detailed teaching
is in `research/DEFENSE_GUIDE_TR.md`. The English submission/demo entrypoints are
`docs/SUBMISSION_README_EN.md` and `docs/PROFESSOR_DEMO_GUIDE.md`.

`scripts/build_submission_package.py` creates the local submission ZIP from committed
HEAD and the verified existing live-demo evidence ZIP. It does not train or infer.
It checks the current report against HEAD, verifies the stored 37/37 replay and file
hashes, validates the archives and saves final size/hash/source revision to
`artifacts/submission_20261216/checkpoint.json`. Run after committing intended changes:

```powershell
py -3.10 scripts/build_submission_package.py
```

The generated outer ZIP and checksum are deliberately ignored by Git. The source
snapshot excludes uncommitted edits, raw data, ignored artifacts and model weights.
Preserve the student's separately staged cover drafts, original report edits, old
source archive and live-evidence archive; do not blanket-add or reset those files.

New photograph comparison and provenance:
`research/dataset_audits/external_search_20261216/`. The pair was frozen before
inference; original model gets this external example correct. It is not a causal
explanation of overall transfer failure. Rendering did not run inference.

External research status: `research/EXTERNAL_DATASET_CANDIDATES_20261216.md`.
The separate Alexandria oral cohort is the first metadata-screened candidate; BACH
is second. No files/inference for either new cohort were obtained/run. Oral public
file-list requests returned HTTP 403. No measured or promised 80% new-cohort accuracy.

This completion work used filesystem operations and primary-source web research,
without GUI/browser automation or additional model runs. No presentation deck or
professor message was sent.
