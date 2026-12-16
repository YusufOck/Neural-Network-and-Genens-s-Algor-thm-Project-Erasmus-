# NNGA project submission

**Archived package description:** this describes the earlier ZIP/PDF submission snapshot.
The current approved course report is the revised source-only DOCX linked in the root
README. No new PDF/ZIP has been generated. Use the root README and NNGA_Demo/README_TR.md
for the current report and offline demonstration.

**MEHMET YUSUF OCAK — ERASMUS**

Neural Networks and Genetic Algorithms | 16 December 2026

## Start here

The submission contains one complete updated academic report, its editable Word version,
the committed source repository snapshot, and stored live-inference evidence. A separate
slide deck has not been prepared. The report can be used to guide the demonstration.

| File in the submission ZIP | Purpose |
|---|---|
| `Report.pdf` | Current complete 43-page report, including completed follow-ups and figure interpretation/questions |
| `Report.docx` | Editable version of the updated report |
| `Source_Code.zip` | Git-tracked repository snapshot, including code, configurations, notebooks, manifests, documentation and archived research evidence |
| `Live_Demo_Evidence.zip` | Stored 37-case replay verification and one prediction card |
| `Source_External_Example.png` | A previously frozen source/external colon image pair, also documented in the repository |
| `SHA256SUMS.json` | Content hashes, sizes and exact source commit |

Use the PDF for the reviewed page layout. The latest editable Word file has passed package
checks; its final pagination in the recipient's Word installation has not been verified.
Historical documents in the source snapshot are research records; `Report.pdf` in the
outer package is the current submission.

Repository: [NNGA project on GitHub](https://github.com/YusufOck/Neural-Network-and-Genens-s-Algor-thm-Project-Erasmus-).

## Task and experimental record

The model predicts one of 26 dataset leaf labels. Eight parent groups are derived from
these predictions. The saved split contains 91,000 training, 19,500 validation and 19,500
test images. Known exact duplicates and frozen reviewed relations are grouped before
assignment; unknown relatives and source patient identity remain limitations.

The original last-block ResNet18 achieved 99.6462% leaf accuracy on the fixed source test
set (69 errors). Frozen-head ResNet18, a compact CNN, and equal-budget GA/random search
provide comparisons. The shared-test GA/random difference was one image, with exact
paired McNemar p=1.0; general GA superiority was not established.

Matched generic-corruption training improved accuracy and macro-F1 in all 16 internal
conditions relative to its control. For 64-pixel input, accuracy increased from 74.7949%
to 94.6974%. These controlled corruptions do not constitute a new independent cohort.

Independent-source performance was much lower. On the 1,974 eligible CRC images, original
native 26-output accuracy was 20.5674%. The source-only stain arm reached 16.8693% on CRC,
compared with 10.1317% for its matched control. LungHist700 stain-arm accuracy depended on
the frozen preprocessing protocol (13.0246%–37.6266%). All outcomes are retained in the
report; restricted-organ scores are secondary diagnostics. No external images were used
for training. New oral/BACH cohorts have been screened by metadata but not evaluated.

## Demonstration and reproduction

Open the [live demonstration in Colab](https://colab.research.google.com/github/YusufOck/Neural-Network-and-Genens-s-Algor-thm-Project-Erasmus-/blob/main/notebooks/resnet18_live_demo_colab.ipynb).
It performs inference, not training. The original Google Drive account must contain:

- `MyDrive/NNGA_DATA/Multi Cancer.zip`
- `MyDrive/NNGA_OUTPUTS/resnet18_lastblock_finetune_v1/best_model.pth`

The raw dataset and model weights are excluded from Git and the source archive. The
archive is therefore not a self-contained offline model installation. Data access and
the checkpoint must be arranged separately for another computer/account. The expected
checkpoint SHA-256 is `538f2891075f0870e450cd6aa7eda0a5e06ecb73eefd14a4f6a0cd869759d54d`.

The recorded replay reproduced 37/37 frozen predictions. This checks checkpoint and
preprocessing consistency; it is not an accuracy estimate or independent-source test.
The supplied evidence ZIP can be shown if a live GPU session is unavailable.

Local model code targets Python 3.10; actual Colab runtime versions are recorded with
each experiment. See `docs/REPRODUCIBILITY.md`, `docs/LIVE_DEMO.md` and
`docs/PROFESSOR_DEMO_GUIDE.md` in the source archive for commands and navigation.

## Questions addressed in the report

Appendix D explains all 26 figures, including why validation may outperform online
training measurements, why a 12-point curve need not appear highly jagged, and the
observed loss increases at epochs 6, 10 and 12. It distinguishes supported observations
from untested explanations of the external-transfer gap. No universal accuracy,
patient-independent source test, or clinically validated diagnostic capability is claimed.
