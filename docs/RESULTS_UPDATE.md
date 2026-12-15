# Results update — 15 December 2026

Read the [five-page PDF companion](../deliverables/NNGA_Results_Update_Mehmet_Yusuf_Ocak_Erasmus.pdf)
alongside the original final report. An [editable Word companion](../deliverables/NNGA_Results_Update_Mehmet_Yusuf_Ocak_Erasmus.docx)
contains the same material. The original report was not rewritten by this update.

The companion updates the discussion, limitations and conclusion with completed follow-up
experiments. It separates source-benchmark classification, controlled synthetic-corruption
robustness and independent-source transfer. All measured external failures remain in the
record. Conditional organ-restricted scores do not replace unrestricted 26-class results.

The earlier generic-corruption model improved over its matched control under all 16 internal
conditions. The later stain-training model improved LungHist700 results under all four input
protocols, but remained weak in absolute terms and below the original CRC accuracy. These
are different interventions; their results are not merged into a hypothetical best model.

Rebuild with `scripts/build_results_update_docx.py` in a document-authoring Python runtime
containing python-docx, matplotlib, NumPy, Pillow and ReportLab. It reads recorded JSON;
it does not train a model or execute image inference. The project's local model-code target
remains Python 3.10; document authoring used the separate bundled Python 3.12 runtime.

The PDF was independently typeset with ReportLab from the same structured document body.
All five PDF pages were visually inspected. Native Word automation was unresponsive, so
Word pagination is not claimed to match the PDF. Use the fixed PDF for the meeting.

The rebuild writes a recovery checkpoint under `artifacts/results_update_20261215/`.
No additional training has been started. Future source-only improvements are hypotheses,
not completed experiments or guaranteed accuracy gains.
