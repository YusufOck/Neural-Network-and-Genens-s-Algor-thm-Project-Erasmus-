# Internal robustness evidence — fixed last-block ResNet18

The completed audit evaluates the same 19,500 test images in 16 fixed conditions (312,000
predictions). Every one of the source package's 396 artifacts passed SHA-256/size checks.
All prediction memberships, probability vectors, argmax/confidence values, leaf/parent metrics,
per-class metrics, confusion counts and paired clean/corrupted correctness were independently
recomputed. Original clean predictions reproduced without a leaf mismatch.

This directory retains compact, byte-identical result evidence. The 208 probability shards and
16 full prediction CSVs remain in the original review ZIP, whose SHA-256 is
`ad1fa7d914ac78150b9799f321baa1c09f6499b3350c8c2664180fe68121e106`.
`source_hash_manifest.json` describes that **full source ZIP**, including files intentionally
omitted here. `verification_summary.json` records the independent numerical audit.

Start with `robustness_curves.png`, then `per_class_recall_heatmap.png`. The `review_panels/`
directory contains 130 original-versus-corruption panels; `review_index.csv` maps them to source
paths. Review samples were selected independently of corrupted predictions. Visual inspection
so far covers both main plots, the MCL/JPEG panel and the lung-ACA/saturation panel; all 130
panels have not yet been individually inspected.

The clean leaf accuracy/macro-F1 is 99.6462%/99.6462%. Severe blur produces 72.3897%/71.3967%,
64px resolution 67.5538%/65.7986%, JPEG quality 15 77.1538%/77.6739%, darkening factor 0.45
88.9333%/88.8482%, and grayscale 55.0051%/49.0976%. Class-level failure can be much larger:
at JPEG quality 70, MCL recall is 6/750 (0.8%) despite 94.9026% overall accuracy.

This is a post-hoc synthetic-corruption audit, not a new independent-source validation. All
variants are retained; model weights and selection are unchanged. Severe transformations may
remove discriminative information. The LungHist700 external results remain part of the evidence.

See [the full Turkish interpretation](../../INTERNAL_ROBUSTNESS_RESNET18_V1_RESULT_TR.md)
and [execution/output guide](../../../docs/INTERNAL_ROBUSTNESS_AUDIT.md).
