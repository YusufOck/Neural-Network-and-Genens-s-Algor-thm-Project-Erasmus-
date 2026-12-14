"""Create a labeled descriptive figure from verified saved CRC metrics; no model run."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "research/model_results/resnet18_external_crc7k_v1"


def main():
    summary = json.loads((OUTPUT / "summary.json").read_text(encoding="utf-8"))
    verified = json.loads((OUTPUT / "verification_summary.json").read_text(encoding="utf-8"))
    assert verified["prediction_count"] == summary["image_count"] == 1974
    keys = ["accuracy", "macro_f1", "balanced_accuracy"]
    x = np.arange(3)
    fig, axis = plt.subplots(figsize=(11, 5.3))
    for offset, key, label, color in ((-.26, "native_26_way_metrics", "Native26: primary", "#234e70"),
        (0, "restricted_colon_2_way_metrics", "Known-colon2: conditional", "#d18324"),
        (.26, "majority_class_baseline", "Always adenocarcinoma: baseline", "#a4a9ad")):
        values = [summary[key][name] * 100 for name in keys]
        bars = axis.bar(x + offset, values, width=.25, label=label, color=color)
        axis.bar_label(bars, labels=[f"{value:.2f}%" for value in values], padding=3, fontsize=9)
    axis.set_xticks(x, ["Accuracy", "Macro-F1: two supported true leaves", "Balanced accuracy"])
    axis.set_ylim(0, 105)
    axis.set_ylabel("Score (%)")
    axis.set_title("CRC-VAL-HE-7K: fixed checkpoint, all 1,974 eligible images")
    axis.legend(loc="upper left", frameon=False, fontsize=9)
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=.15)
    fig.text(.5, .015, "Native26 and conditional colon2 are different tasks using the same weights and forward pass.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(OUTPUT / "verified_metric_comparison_labeled.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
