# Controlled robustness — verified external comparison

The final LungHist700 comparison completed on 691 images from 45 patients. All 45 source
artifacts and 46 review-manifest entries passed hash/size checks. The independent audit verified
5,528 new predictions, probabilities/argmax/confidence, metadata membership, per-class and
subgroup metrics, all 12 comparison rows, and 48 patient-bootstrap interval rows using an
independent patient-confusion-count resampler (1,000 replicates).

| Native 26-output accuracy | Historical baseline | Matched control | Robust |
|---|---:|---:|---:|
| Direct resize | 10.2750% | 13.7482% | 6.0781% |
| Center square | 16.0637% | 20.8394% | 13.1693% |
| Five 768px crops | 27.7858% | 30.9696% | 18.3792% |
| Full + five crops | 25.6151% | 29.5224% | 16.9320% |

The robustness-trained model improves internal corruption performance but does not improve this
external-source evaluation. It has lower point estimates than matched control in all four
native and restricted conditions. Under five crops, 501/691 robust native predictions fall
outside the three mapped lung leaves, mostly colon ACA and breast malignant. Restricted lung-3
accuracy is 54.1245% robust versus 56.0058% control; that diagnostic presupposes a known lung
input and does not replace the primary 26-output result.

Start with `external_comparison_labeled.png`, a derived report-ready figure with named variants
and 95% patient-bootstrap intervals. Original package figures are preserved. Visual review also
covered the original comparison plot and robust five-crop native/restricted confusion matrices.
Raw source images and checkpoint bytes are not in the ZIP and were not locally rerun.

Review ZIP SHA-256: `07f9a60dbccabccf13a1ef59222f22df10c2ca6c086e2d7c7cdb9b1ffafce12b`.
The `source_*` manifests describe the original package. Verification, this README, visual review
and the labeled plot were added afterward. All four variants remain reportable; no checkpoint
was reselected using external performance. This is exploratory, single-seed follow-up to
already observed failures, not new untouched clinical validation.

The approved training/internal/external experiment chain is complete. Next: incorporate the
positive internal and negative external findings into the English report. See the
[full Turkish interpretation](../../CONTROLLED_ROBUSTNESS_EXTERNAL_V1_RESULT_TR.md).
