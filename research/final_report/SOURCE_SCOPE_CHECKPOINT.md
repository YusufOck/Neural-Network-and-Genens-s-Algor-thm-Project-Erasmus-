# Approved course scope — 16 December 2026

## Superseding final course scope — 17 December 2026

Following the user's reported professor feedback and explicit authorization, the latest
student-designed Updated.docx now excludes external-dataset and controlled-corruption/robustness
experiments. There are 21 numbered figures, 14 numbered data tables and 18 references.
Discussion/Conclusion are sections 10/11; the raw learning-curve figure is now 21.
Backup/recovery: `artifacts/report_professor_scope_20261217/` and
`scripts/remove_report_robustness_scope.py`. Cover, styles, section page settings, retained
image bytes and header/footer structures were checked against the latest designed backup.
The student exported `Updatedlast.pdf`; its 40 pages pass the reduced-scope text checks.
That export is published under the standard `Updated.pdf` name; the previous PDF is backed
up locally rather than left as the public current report. English README/review indexes now
describe the reduced report and provide dataset, model, directory and run instructions.
The report-aligned demo command uses `--model original`. Existing app profiles, weights and
all historical experiment evidence remain unchanged. The older records below are historical.

## Final delivery polish — later 16 December

The same Updated.docx is now polished from an immutable backup in
`artifacts/report_final_delivery_20261216/before_final_polish.docx`.
It retains 29 figures and 22 physical tables, with 19 explicitly numbered data-table
captions (cover identity and two prose callout boxes are not numbered data tables).
Bookmarked contents, a figure list and a table list provide 107 verified internal links.
Stale external-section wording, the macro-F1/balanced-accuracy explanation, a missing
Appendix D.2 and McNemar's bibliography initials were corrected. The oral confusion
example was added with verified counts. The Turkish guide uses the new caption numbers.
Meeting paths: `docs/HOCAYA_GOSTERILECEK_DOSYALAR_TR.md`.
Recovery: `scripts/polish_submission_report.py` and the new artifact checkpoint.
Bundled render was attempted and failed because soffice.exe is unavailable. Native Word
pagination remains unverified; no GUI, training, new evaluation, PDF or ZIP was used.

## Previous scope record

Current submission is the existing `deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.docx`,
edited directly after an immutable backup. It contains 29 figures and 22 tables. External
cohort sections, stain follow-up and their bibliography entries were removed from the
main report per the student's reported professor instruction. Original research records
are retained. The source corruption audit and matched generic-robustness experiment are
expanded with parameters, degradation/recovery, confusion matrices and class recall.

Personal study guide: `docs/RAPOR_CALISMA_REHBERI_TR.md`, approximately 9,100 words,
19 report reading units and all 29 figures/tables. Physical page numbers are not claimed;
native Word layout cannot be verified without a renderer in this environment. No GUI
was used, and no new PDF, ZIP or PPTX was created. Older PDF/ZIP records are historical.

Offline app: `NNGA_Demo/demo.py`, Python 3.10, original checkpoint SHA-256
538f2891075f0870e450cd6aa7eda0a5e06ecb73eefd14a4f6a0cd869759d54d.
The student downloaded the actual weights into `NNGA_Demo/model/best_model.pth`.
Twelve predictions match historical records on both CPU and local CUDA. Grad-CAM
uses layer4.1.conv2 and prediction/true-class targets; local TF32 is disabled to match
the T4 FP32 reference. Ten correct and two incorrect examples were selected deliberately;
demo metrics are separate from stored 19,500-image test metrics. Arrow callbacks and
image rendering were tested without opening a desktop window; the live window event
loop was not tested. No model training or new full-cohort evaluation was performed.

Optional examiner folder: `External_Test_Evidence/OPEN_FIRST_TR.md` explains all model
identities and keeps all four lung protocols. Best observed native-26 result is the
separate stain model/five-crop protocol (37.6266% accuracy, 691 images); not the original
demo checkpoint. Example JPGs are archived review sheets with original-model predictions,
not newly inferred stain panels or raw full-resolution image archives. CRC/BACH summaries
are retained; no restricted-organ score substitutes for native-26 accuracy.

Detailed local verification and recovery: `artifacts/report_scope_20261216/completion.json`.
Immutable base: `artifacts/report_scope_20261216/report_before_scope_change.docx`.
Builders: `scripts/finalize_source_report.py`, `scripts/build_report_study_guide.py`,
`scripts/prepare_external_meeting_evidence.py`. The first refuses a mismatched base version.
Do not regenerate the old submission ZIP or run the former PDF integration builder.

Later 16 December update: `NNGA_Demo/bank/` contains 5 randomly selected historical test
images per leaf (130 total), seed 20261216 without correctness/confidence filtering.
All 130 local model predictions reproduce their records; all 130 happen to be correct
in this small illustration bank, not a new general performance estimate. `--images`
accepts file paths; `--class LEAF --count 3` only selects bank files, never restricts
the 26 model outputs. Unknown-label images show N/A scoring, not invented truth.
Default 10-correct/2-incorrect replay remains unchanged. Bank QA is in
`artifacts/report_scope_20261216/bank130_verification.json`.

`External_Test_Evidence/source_vs_external/OPEN_COMPARISON.html` compares all three
matched lung labels. One seeded reference and one colour-contrast-selected source
example per class accompany two fixed external review thumbnails. The deliberate
illustration choice is disclosed, not treated as representative or causal evidence.
External PNGs are extracted saved review thumbnails, not raw full-resolution photos;
no acquisition-resolution comparison is claimed. Provenance records paths, hashes,
fixed crop coordinates and the 24-source-candidate contrast-selection rule. New builder:
`scripts/add_source_external_visuals.py`. No new full-cohort experiment/training/report.

GUI app follow-up: the demo now has a `Fotoğraf seç...` button and O shortcut.
The native multiselect dialog starts in bank/. New groups are computed on a background
thread; Matplotlib/Tk updates occur on the main timer thread. Cancel preserves current
results; a load error keeps the previous group and shows an error dialog. A console-free
Windows launcher is `NNGA_Demo/Demo_Ac.vbs` (pyw -3.10 → launch.pyw, error log in output/).
The actual native dialog was not opened by automation, respecting the no-GUI preference.
