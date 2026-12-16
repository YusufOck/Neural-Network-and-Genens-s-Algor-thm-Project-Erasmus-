# Controlled robustness — verified internal comparison

The completed internal comparison uses the same 19,500 fixed test paths under all 16 conditions.
All 649 source artifacts and 650 review-manifest entries passed hash/size checks. The independent
audit recomputed metrics from 624,000 new and 312,000 historical probability vectors, checked
all new CSV predictions, 48 model/condition results, 32 paired tables and the frozen review sample.
No missing or corrupt output attributable to the disconnection was detected.

| Leaf accuracy | Historical baseline | Matched control | Robust |
|---|---:|---:|---:|
| Clean | 99.6462% | 99.2615% | 99.5282% |
| Blur 2 | 72.3897% | 77.8821% | 95.2974% |
| Resolution 64 | 67.5538% | 74.7949% | 94.6974% |
| JPEG 15 | 77.1538% | 82.2462% | 93.3692% |
| Brightness 0.45 | 88.9333% | 86.4000% | 98.1436% |
| Grayscale | 55.0051% | 65.5282% | 84.5487% |

Robust exceeds the matched control in accuracy and macro-F1 in all 16 conditions. It exceeds the
historical baseline in accuracy in 14 of 16 conditions, with a 0.1179-point clean accuracy loss
(23 additional errors) and five additional errors under mild darkening. MCL recall at JPEG70
increases from 0.8% historical / 1.87% control to 93.47% robust. Grayscale remains difficult:
robust lung ACA recall is 26%, and the frozen example remains a confident lung-SCC error.

Start with `before_after_comparison.png`. The `before_after_panels/` directory contains 130
score-independent samples/conditions; `review_index.csv` maps their paths. Visual inspection
covers the main plot plus MCL/JPEG, lung-ACA/grayscale and kidney-normal/resolution panels.
All 130 panels have not been individually inspected.

This directory is compact evidence. Full probability shards and per-image prediction CSVs remain
in the original ZIP, SHA-256 `e5b7b55090107c036187ab599d7e6d429698be666e9eb4b6dab1a4fff40d0c53`.
The two `source_*manifest/hash*` files describe that full package, including files omitted here.
`verification_summary.json` records verification scope. Checkpoint bytes remain in Drive.

The experiment is an exploratory, single-seed follow-up to observed failures. The new checkpoints
remain validation-selected; no model is reselected from these test results. The additional
[external comparison](../resnet18_controlled_robustness_external_v1/README.md) has also completed;
its different outcome does not establish a corresponding external-source improvement.

For course-report navigation, see the [English examiner guide](../../../docs/EXAMINER_GUIDE.md)
and [training protocol](../../../docs/CONTROLLED_ROBUSTNESS_TRAINING.md).
