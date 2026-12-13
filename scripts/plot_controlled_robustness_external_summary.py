"""Report-ready derived plot; preserves the original review-package figures."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "research/model_results/resnet18_controlled_robustness_external_v1"


def main():
    summary = json.loads((OUTPUT / "summary.json").read_text())
    old = json.loads((ROOT / "research/model_results/resnet18_external_lunghist700_scale_sensitivity_v2/summary.json").read_text())
    variants = [row["variant_id"] for row in summary["results"]["historical"]]
    labels = ["Direct resize", "Center square", "Five 768px crops", "Full + five crops"]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), sharey=True)
    colors = {"historical": "#355C7D", "control": "#C17C32", "robust": "#45836D"}
    titles = [("native_26_way", "accuracy", "Native 26-output accuracy"),
              ("native_26_way", "macro_f1", "Native macro-F1 (three observed truth classes)"),
              ("restricted_lung_3_way", "accuracy", "Restricted lung-3 accuracy (diagnostic)"),
              ("restricted_lung_3_way", "macro_f1", "Restricted lung-3 macro-F1 (diagnostic)")]
    for axis, (space, metric, title) in zip(axes.flat, titles):
        for j, arm in enumerate(("historical", "control", "robust")):
            entries = summary["results"][arm]
            positions = np.arange(4) + (j - 1) * .24
            scores = [item["metrics"][space][metric] * 100 for item in entries]
            axis.bar(positions, scores, .23, color=colors[arm], label=arm)
            for x, variant in zip(positions, variants):
                intervals = ([item for item in old["patient_cluster_bootstrap"] if item["variant_id"] == variant]
                             if arm == "historical" else entries[variants.index(variant)]["patient_cluster_bootstrap"])
                interval = next(item for item in intervals if item["evaluation_space"] == space and item["metric"] == metric)
                low, high = interval["lower"] * 100, interval["upper"] * 100
                axis.vlines(x, low, high, color="#25313C", linewidth=.8)
                axis.hlines([low, high], x - .035, x + .035, color="#25313C", linewidth=.8)
        axis.set(title=title, ylim=(0, 100), ylabel="Score (%)")
        axis.set_xticks(range(4), labels, rotation=18, ha="right", fontsize=9)
        axis.grid(axis="y", alpha=.15)
        axis.set_axisbelow(True)
    handles, legend_labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=3, bbox_to_anchor=(.5, .96))
    fig.suptitle("LungHist700: fixed validation-selected models, 691 images from 45 patients", y=.995)
    fig.text(.5, .01, "Whiskers: 95% patient-cluster bootstrap intervals (1,000 resamples). All four input variants retained.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, .91))
    fig.savefig(OUTPUT / "external_comparison_labeled.png", dpi=180)
    plt.close(fig)
    print(OUTPUT / "external_comparison_labeled.png")


if __name__ == "__main__":
    main()
