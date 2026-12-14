# Fixed-model external evaluation: CRC-VAL-HE-7K

Completed in Colab/T4 and independently verified on 14 December 2026.
Mehmet Yusuf Ocak — Erasmus, Neural Networks and Genetic Algorithms.

## Main finding

The original 26-output ResNet18 performs poorly on this eligible external colon
cohort. Comparing only the two colon logits from the same forward pass reveals
stronger conditional known-organ discrimination, with substantial remaining
normal-mucosa errors. These are different tasks, not two trained models or evidence
that the full 26-output classifier achieves 81.91% externally.

| Evaluation | Correct / total | Accuracy | Macro-F1 | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: |
| Native26 — primary | 406 / 1,974 | 20.5674% | 29.3846% | 18.0794% |
| Known-colon2 — conditional diagnostic | 1,617 / 1,974 | 81.9149% | 77.8810% | 75.9917% |
| Always predict colon_aca — baseline | 1,233 / 1,974 | 62.4620% | 38.4471% | 50.0000% |

Macro-F1 averages the two supported ground-truth leaves; there are no true examples
of the other 24 labels. Conditional accuracy exceeds the majority baseline by 19.4529
percentage points. No patient-level confidence interval or general superiority claim
is inferred from this single cohort.

![Verified metric comparison](verified_metric_comparison_labeled.png)

## Native26 error pattern

All 1,974 inputs were selected by matching ground-truth labels before inference:
1,233 colorectal adenocarcinoma epithelium and 741 normal colon mucosa. The other
5,206 source tissue categories were excluded. Unknown target classes were not
intentionally added to the scored cohort.

Native26 assigns 1,566/1,974 images (79.3313%) to non-colon labels. The largest destination
is breast_malignant with 1,418 predictions (71.8338% of the cohort): 762 true colon_aca
and 656 true colon_bnt. Other destinations are 117 oral_scc, 14 breast_benign, eight
brain_menin, four cervix_dyk, four lymph_mcl and one cervix_koc.

Only 408 native predictions fall in the colon leaves: 346 colon_aca and 62 colon_bnt.
Of these,406 are correct; two true adenocarcinoma inputs are mislabeled benign.
High precision among these rare colon predictions does not offset their low recall.

![Native2x26 confusion matrix](native_26way_confusion_matrix.png)

The source input audit already observed differences in staining, scale and tissue
context. The outcome is consistent with source-shift failure; this experiment does
not establish a particular visual feature as its causal mechanism.

## Conditional known-colon result

The diagnostic assumes the organ is known and compares colon_aca/colon_bnt logits.
It does not reveal the correct binary answer, remove incorrect inputs or retrain
weights. This task and its label set were specified before these scores were seen.

| True class | Native correct / support | Native recall | Conditional correct / support | Conditional recall |
| --- | ---: | ---: | ---: | ---: |
| colon_aca | 346 / 1,233 | 28.0616% | 1,230 / 1,233 | 99.7567% |
| colon_bnt | 60 /741 | 8.0972% | 387 /741 | 52.2267% |

Conditional errors are 3 adenocarcinoma-to-benign and 354 normal-mucosa-to-adenocarcinoma.
All 406 native-correct images remain correct;1, 211 native-wrong images become correct,
and 357 remain wrong. This illustrates an organ restriction, not a significance test
between independently trained models. Useful colon discrimination remains under
that condition, but normal-mucosa recall is only 52.23% and free26-way generalization
is unresolved.

![Conditional2x2 confusion matrix](restricted_colon_2way_confusion_matrix.png)

## Real visual examples

The 8 paths were frozen in the compatibility audit before prediction outcomes were
known: four tumor and four normal-mucosa images. The sheet includes all eight.

![All eight frozen examples](seeded_prediction_contact_sheet.jpg)

- [Sample01](review_panels/sample_01.png): true colon_aca; native colon_aca, confidence 0.994201.
- [Sample04](review_panels/sample_04.png): true colon_aca; native breast_malignant,
  confidence 0.998341; conditional colon_aca.
- [Sample05](review_panels/sample_05.png): true colon_bnt; native breast_malignant,
  confidence 0.999934; conditional colon_aca, so it remains wrong.
- [Sample08](review_panels/sample_08.png): true colon_bnt; native breast_malignant,
  confidence 0.999954; conditional colon_bnt, which is correct.

The 8-example sheet, three original charts, derived labeled chart and individual
panels01/04/05/08 were opened. All 8 panel image regions were also recovered and
matched pixel-for-pixel against the locally audited TIFFs; labels/paths matched
the manifests. No expert relabeling or exhaustive visual review of all 1,974 images
was performed. Near-one confidence on a wrong native prediction is not correctness.

## Independent verification

ZIP SHA-256:`26adb372960332551724cbca9e7ab09a186f8a4494df242ba492493f87720d17`.
All 38 ZIP members are accounted for:37 review-manifest entries plus that manifest.
All 29 internal artifact entries passed their original size/SHA-256 checks.

The verifier checked all 1,974 eligible paths, truth labels, image hashes, native26
and conditional2 probability vectors, argmax/confidence/correctness, CSV/JSON and
eight saved chunks. It independently recomputed primary, conditional and baseline
metrics with scikit-learn and both confusion-count CSVs. The eight review paths
match the pre-inference sample manifest; 13 dependencies, evaluator/config/contract
hashes, class order and all three source-manifest copies match the repository.

Conditional probabilities could be rederived from native probabilities for 1,838
numerically stable rows. For136 rows with target mass<=1e-12, separately saved
conditional vectors were checked for validity, argmax and consistency; raw logits
were not saved. The pinned runtime reports unchanged model state/checkpoint bytes;
weights are absent from this ZIP and were not rerun locally. Reproduced arithmetic
is distinct from local reexecution of the actual model.

See [verification_summary.json](verification_summary.json),
[package verifier](../../../scripts/verify_external_crc7k_package.py) and
[derived-figure script](../../../scripts/plot_external_crc7k_summary.py).
The user's later final-cell output and two screenshots confirm the same completed
status, package SHA-256, metric plot and correct frozen sample01. These observations
are recorded in [user_completion_confirmation.json](user_completion_confirmation.json).
The interruption affected the assistant's review, not the completed Colab inference.
Imported artifacts remain byte-preserved. Additional analysis files are covered by
[analysis_artifact_hashes.json](analysis_artifact_hashes.json).

Runtime: Python 3.13.18, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, NumPy 2.4.6,
Pillow 13.0.0, Tesla T4. Local verification uses Python 3.10; runtime metadata is retained.

## Scope and reporting

No training, checkpoint selection, stain/crop optimization or unknown-class
detection occurred. Normal mucosa is a narrower target than arbitrary benign tissue
and does not label a whole patient healthy. Patient linkage was not verified, so no
patient-wise uncertainty estimate is claimed. This follow-up was motivated by
observed source-shift failures; retain both outcomes and the previous LungHist700
results. A future organ-specified interface is a separately scoped use of the
conditional task, not a retrospective replacement of this primary result.

No new experiment, live-demo checkpoint change or English DOCX edit occurred in
this review. Data: Kather, Halama and Marx,
[CRC-VAL-HE-7K, DOI 10.5281/zenodo.1214456](https://zenodo.org/records/1214456), CC BY4.0.
Illustrative images are enlarged for display; the full archive is not redistributed.
See the [input audit](../../dataset_audits/crc_val_he_7k_v1/README.md) and
[frozen protocol](../../../config/external_crc7k_v1.json).
