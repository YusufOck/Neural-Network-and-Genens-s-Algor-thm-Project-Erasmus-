# NNGA final submission

**MEHMET YUSUF OCAK — ERASMUS**

Neural Networks and Genetic Algorithms. Delivery index updated 17 December 2026.

## Report and evidence

- [Current editable English report](../deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.docx)
- [User-exported final PDF](../deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.pdf)
- [Repository and evidence guide](REPOSITORY_GUIDE.md)
- [English examiner guide](EXAMINER_GUIDE.md)

The report contains 21 figures, 14 numbered data tables and 18 references. Its scope is
source-dataset classification, duplicate-aware splitting, baseline comparison, explainability,
equal-budget GA/random search. Historical experiments
outside this presentation scope remain in the research records. Superseded delivery ZIPs,
report drafts and companion reports have been removed.

## Main results

The fixed split contains 91,000 training, 19,500 validation and 19,500 test images across
26 leaf classes. Known duplicate families stay within one partition. The original last-block
ResNet18 achieved 99.6462% leaf accuracy, with 69 test errors. GA and random search differed
by one net test image; exact paired McNemar p = 1.0 does not establish GA superiority.

## Offline demonstration

Run `py -3.10 NNGA_Demo/demo.py --model original` from the repository root for the report model.
See the [English demo instructions](../NNGA_Demo/README.md).
The application recomputes 26-class predictions and Grad-CAM locally. Its model dropdown
defaults to Robust ResNet18 and also offers the original last-block checkpoint. The default
12 examples were selected as ten correct and two incorrect original-model cases; robust
predictions can differ. Selection metrics are
separate from stored full-test metrics. The bank contains five test images per leaf.

The report workflow needs the original checkpoint; the optional Robust profile needs its own
separate checkpoint. See the English demo guide for filenames and hashes. Large weights and
the full dataset are not distributed through Git. Original SHA-256:
`538f2891075f0870e450cd6aa7eda0a5e06ecb73eefd14a4f6a0cd869759d54d`.

DOCX structure, retained image payloads, internal navigation and the reduced report scope were checked.
Native Word pagination was not verified because the headless renderer is unavailable.
Check final page layout before sending. No slide deck is required for the current report-led presentation.

Repository: [NNGA on GitHub](https://github.com/YusufOck/Neural-Network-and-Genens-s-Algor-thm-Project-Erasmus-).
