# Report status — course scope revision, 16 December 2026

**Current editable submission:** [source-classification and controlled-corruption report](../deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.docx).
It now contains 29 figures. Independent-source experiments have been removed from the
main report per the course meeting scope; their research records are preserved separately.
Use the [current Turkish study guide](RAPOR_CALISMA_REHBERI_TR.md) and
[offline demonstration](../NNGA_Demo/README_TR.md). Native Word pagination has not been
verified in this headless environment. A [user-exported final PDF](../deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated_FINISHED_PROJECT.pdf)
is also retained. Old delivery archives and report drafts were deleted during cleanup.

The following describes the **archived earlier integration**, including its old PDF;
its page numbers and outside-cohort contents do not describe the current DOCX.

## Archived integration notes

The earlier integration used an editable Word report and a 43-page PDF; that historical
PDF and the separate five-page companion were removed during cleanup. The source Word file was locked
during publication, so the complete revision uses `Updated`; the open file and any unsaved
user edits were preserved.

The complete report incorporates the original dataset/duplicate/split study, baselines,
GA/random comparison, explainability and completed follow-ups. It separates source-benchmark classification, controlled synthetic-corruption
robustness and independent-source transfer. All measured external failures remain in the
record. Conditional organ-restricted scores do not replace unrestricted 26-class results.

The earlier generic-corruption model improved over its matched control under all 16 internal
conditions. The later stain-training model improved LungHist700 results under all four input
protocols, but remained weak in absolute terms and below the original CRC accuracy. These
are different interventions; their results are not merged into a hypothetical best model.

Section 7.2 explains train/evaluation mode differences and actual epoch records. Section 10
reports completed robustness/transfer comparisons; Section 11 explains the source versus
external gap. Appendix D adds raw validation-loss checks, an explicitly labelled zoom and
examiner questions/answers for all26 figures. Validation loss rises at6/10/12 in the recorded
12-epoch history. No smoothing, artificial curve noise or new model run was used.

The latest revision used file processing only. The first38 PDF body pages derive from an
earlier native Word export. Contents pages were rebuilt and the shared new appendix content
was independently typeset with ReportLab. Changed PDF pages were visually inspected;
the latest DOCX appendix's native Word pagination was not rendered or claimed identical.
Use the fixed PDF for a predictable page layout.

Authoring/recovery scripts are `scripts/integrate_final_report.py` and
`scripts/add_report_interpretation.py`. Rebuilding needs the recorded native base files in
`artifacts/final_report_integration_20261215/`; source/output hashes and recovery state are
saved there. These are local document inputs, not model checkpoints. Use the separate
bundled document runtime; the project's local model-code target remains Python3.10.
The [Turkish defense guide](../research/DEFENSE_GUIDE_TR.md) is a personal study aid;
preparing it does not establish that its contents have been learned.
No additional training has been started. Future source-only improvements are hypotheses,
not completed experiments or guaranteed accuracy gains.
