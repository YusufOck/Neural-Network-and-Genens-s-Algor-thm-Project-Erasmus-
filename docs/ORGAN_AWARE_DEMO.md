# Organ-specified use of the existing model

**Inactive prototype — requirement clarified on 14 December 2026.** The user
explained that the intended goal is unrestricted 26-class generalization while
training only on the existing dataset, not supplying the organ. The assistant's
earlier interpretation was incorrect. Do not treat this notebook as the active
next step or as a remedy for the poor native26 result. Historical implementation
and evidence below are retained; no completed experiment was deleted.
Current direction: [source-only proposal](../research/SOURCE_ONLY_GENERALIZATION_PROPOSAL.md).

Mehmet Yusuf Ocak — Erasmus, Neural Networks and Genetic Algorithms.

On 14 December 2026 Mehmet explicitly chose to keep the current training-data scope
and use the existing model with a user-supplied organ/specimen group. No new training
dataset, training run, checkpoint selection or model-weight modification is introduced.
This changes the application decision rule and its input assumptions; it does not
repair the unrestricted 26-way external result.

## Browser entry point

[Open the organ-specified demo in Colab](https://colab.research.google.com/github/YusufOck/Neural-Network-and-Genens-s-Algor-thm-Project-Erasmus-/blob/main/notebooks/resnet18_organ_aware_demo_colab.ipynb)

Use the original project account and a T4 GPU. The checkpoint remains:
`MyDrive/NNGA_OUTPUTS/resnet18_lastblock_finetune_v1/best_model.pth`.

| Code cell | Action |
| --- | --- |
| 1 | Connect the existing Drive. |
| 2 | Load and verify code, configuration and the original checkpoint. |
| 3 | Load the model and print supported groups; no image inference yet. |
| 4 | Choose `GROUP` and `IMAGE_SOURCE`, then run one demonstration. |
| 5 | Replay all eight frozen CRC examples and download the review ZIP. |

The form in cell 4 provides group and image dropdowns. The default is `Colon` with
`CRC sample08`, an already reviewed normal-mucosa example illustrating a corrected
conditional decision. All eight fixed samples remain available, including sample05,
which remains incorrect conditionally. This is a demonstration selection made after
review, not a new performance sample. For other organs choose an appropriate upload
or Drive image. CRC examples require the known `Colon` group; an incompatible choice
is rejected. The program does not certify the actual organ of an arbitrary upload.

The existing CRC ZIP/images are reused. If missing, the previously used official
800 MB CRC archive restores these examples; no original 8.62 GB Multi Cancer ZIP is
needed. This is reuse of existing evaluation material, not adding training data.

## What the mode computes

The unchanged ResNet18 produces 26 logits once. The native argmax is retained as a
reference. For the conditional output, the program selects only logits belonging to
the user-supplied group and computes their softmax/argmax. It never uses the true
image label to decide the prediction. A known label is used only afterward to mark
correctness in the frozen examples. For arbitrary uploads no ground-truth correctness
claim is made.

The card explicitly says **Group supplied by user** and **Prediction within group**.
The conditional score assumes that group is correct; it is not confidence that the
image belongs to the group. The JSON retains native probabilities and native mass
inside the chosen group for transparent inspection. Wrong group choices and unknown
conditions are not automatically detected. Model tensor-state fingerprints are
compared before/after each forward pass.

### Supported groups

| Organ/specimen input | Existing candidate leaves |
| --- | --- |
| Colon | colon_aca, colon_bnt |
| Lung | lung_aca, lung_bnt, lung_scc |
| Breast | breast_benign, breast_malignant |
| Brain | brain_glioma, brain_menin, brain_tumor |
| Cervix | cervix_dyk, cervix_koc, cervix_mep, cervix_pab, cervix_sfi |
| Kidney | kidney_normal, kidney_tumor |
| Oral cavity | oral_normal, oral_scc |
| Blood smear - ALL | all_benign, all_early, all_pre, all_pro |
| Lymphoma histology | lymph_cll, lymph_fl, lymph_mcl |

There are nine choices because the original combined Lung and Colon parent is
separated for this interface. The original eight parent labels are unchanged.
Blood/ALL and lymphoma choices are specimen/label groups, not distinct organs.
Brain and lymphoma have no normal output; cervical classes are cell morphology,
and ALL early/pre/pro labels are not progression stages. This mode does not create
missing healthy, unknown-class or stage labels.

## Evidence and limits

The completed CRC experiment provides the following **Colon-only** evidence:

| Task | Accuracy | Macro-F1 | Balanced accuracy |
| --- | ---: | ---: | ---: |
| Unrestricted native 26-way reference | 20.57% | 29.38% | 18.08% |
| Known-colon conditional task | 81.91% | 77.88% | 75.99% |

Conditional adenocarcinoma recall is 99.76%; normal-mucosa recall is only 52.23%.
External accuracy for the other groups has not been established by this experiment.
No result is erased or relabeled as a new 26-way improvement. The organ-specified
interface was chosen after seeing these results and is reported as that scope change.

[Full CRC evidence](../research/model_results/resnet18_external_crc7k_v1/README.md).

The local UI preview below is rendered from a saved verified prediction of sample08;
it is not a new model run or a fresh benchmark:

![UI preview from the recorded CRC sample08](../research/interface_previews/organ_aware_demo_v1/preview_from_verified_sample08.png)

## Demonstrating reproducibility

Cell 5 compares both native and conditional decisions on all eight frozen examples
against the saved CRC predictions, with score tolerance 0.0001. It checks image
identity, class order, checkpoint identity, code/config pins and unchanged tensor
state. The returned report must be reviewed before claiming this real replay ran.
**8/8 reproduced references is not 8/8 correct classifications:** the eight fixed
examples contain five correct conditional predictions and three errors.

New outputs are isolated in:

```text
MyDrive/NNGA_OUTPUTS/resnet18_organ_aware_demo_v1/
  interactive/                 # selected-image cards and JSONs
  replay/sample_01...08.*      # every frozen example, including errors
  replay/verification_report.json
MyDrive/NNGA_OUTPUTS/resnet18_organ_aware_demo_v1_review_package.zip
```

The ZIP includes cards, predictions, the replay report, source references and hashes;
it excludes model weights. Existing training/evaluation folders remain intact.
After runtime loss, rerun cells 1–3, then the desired demonstration/replay cell.
Only eight replay forwards are required; no training resumes or starts.

Implementation: [configuration](../config/organ_aware_demo_v1.json),
[predictor](../src/predict_organ_aware.py),
[builder](../scripts/build_organ_aware_demo_notebook.py),
[tests](../tests/test_organ_aware_demo.py). Local checks cover all group mappings,
unchanged weights, independence from true-label inputs, invalid selections, agreement
with 1,838 numerically stable saved CRC decisions, and notebook syntax/pins.
The actual checkpoint replay in this new interface is still pending in Colab.
