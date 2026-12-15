# Frozen source-only models: full internal test comparison

**All 16 conditions completed and numerically verified, 15 December 2026.** There is no
remaining partial shard from the interrupted Colab session. Each new model processes all
19,500 fixed test images per condition, yielding 624,000 new condition/image predictions.

| Condition | Historical accuracy | Control accuracy | Stain accuracy |
|---|---:|---:|---:|
| Clean | 99.6462% | 99.8000% | 99.8051% |
| Blur 0.5 | 98.8205% | 99.5846% | 99.6154% |
| Blur 1.0 | 95.2000% | 96.6718% | 96.2051% |
| Blur 2.0 | 72.3897% | 74.1744% | 73.0103% |
| Resolution 160 | 96.2872% | 97.7795% | 97.7077% |
| Resolution 112 | 90.9744% | 92.7795% | 91.9487% |
| Resolution 64 | 67.5538% | 69.8359% | 69.1385% |
| JPEG 70 | 94.9026% | 95.3231% | 95.7077% |
| JPEG 40 | 93.1128% | 93.2462% | 94.6615% |
| JPEG 15 | 77.1538% | 77.1590% | 80.7179% |
| Brightness 0.85 | 99.4615% | 99.6462% | 99.5282% |
| Brightness 0.65 | 97.5692% | 96.7846% | 96.2256% |
| Brightness 0.45 | 88.9333% | 89.0667% | 87.2462% |
| Saturation 0.7 | 98.8872% | 99.4718% | 99.5795% |
| Saturation 0.4 | 88.6256% | 90.3026% | 92.0051% |
| Grayscale | 55.0051% | 57.9538% | 57.2462% |

![Complete internal comparison](before_after_comparison.png)

Clean native26 errors are 69 historically, 39 for control and 38 for stain augmentation. The
new matched arms differ by just one clean error; this does not establish a general advantage.
Stain augmentation improves matched-control accuracy under 7 of 16 conditions and reduces it
under 9. JPEG/saturation gains do not imply uniform blur/resolution/brightness robustness.
In particular, the prior generic-corruption experiment is a separate intervention and must not
be conflated with this stain-only experiment.

## Verification and retained evidence

[verification_summary.json](verification_summary.json) records 649 source artifact hashes,
624,000 new probability vectors and prediction CSV rows, 312,000 reverified historical vectors,
48 model/condition metric sets and 32 paired comparisons. Leaf/parent metrics, confusion
matrices, exact test membership, 26-way argmax, confidence values, within-model corruption
changes and deterministic review paths were independently recomputed. The same pinned split
and selected checkpoint records are used throughout.

The 130 before/after panels use the fixed 26-class review sample across five corruption axes.
Their membership was verified; not all 130 panels received a new expert/visual interpretation.

To avoid duplicating large inference caches, the original NPZ shards and 624,000-row per-image
CSV evidence are retained in the **complete review ZIP and Drive output**, rather than copied
again into Git. Every omitted shard/CSV was audited before this selective import. All summary,
per-variant metric JSON, plots, review panels, progress records and original
[source_hash_manifest.json](source_hash_manifest.json) are retained here. The manifest describes
the original ZIP, not the selectively imported folder. Reproduction uses
[the audit script](../../../scripts/verify_source_only_stain_internal_package.py) and the original
review ZIP plus historical audit ZIP in Downloads.

The source-image content digest matches the historical runtime record. Image/model bytes were
not re-inferred locally; the verification reproduces mathematics from stored predictions.
[Overall interpretation](../../SOURCE_ONLY_STAIN_COMPARISON_V1_RESULT_TR.md).
