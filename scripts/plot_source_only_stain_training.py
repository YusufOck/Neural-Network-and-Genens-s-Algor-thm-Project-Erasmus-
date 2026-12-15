"""Plot verified validation evidence only; never loads a model or selects another epoch."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "research/model_results/resnet18_source_only_stain_training_v1"


def main():
    verified = json.loads((OUTPUT / "verification_summary.json").read_text())
    assert verified["status"] == "source_only_stain_training_package_verified"
    assert not verified["test_evaluated"] and not verified["external_evaluated"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    colors = {"control": "#355C7D", "stain": "#BA5B32"}
    names = ["he_h_low", "he_h_high", "he_e_low", "he_e_high"]
    for arm in ("control", "stain"):
        with (OUTPUT / arm / "history.csv").open(newline="") as handle:
            history = list(csv.DictReader(handle))
        epochs = [int(r["epoch"]) for r in history]
        axes[0].plot(epochs, [100*float(r["clean_validation_macro_f1"]) for r in history],
                     marker="o", color=colors[arm], label=arm)
        axes[1].plot(epochs, [100*float(r["corrupted_validation_macro_f1"]) for r in history],
                     marker="o", color=colors[arm], label=arm)
        best = verified["arms"][arm]
        axes[2].plot(np.arange(4), [100*best["by_corruption"][n] for n in names],
                     marker="o", color=colors[arm], label=arm)
        for i, key in enumerate(("clean_validation_macro_f1", "corrupted_validation_macro_f1")):
            axes[i].scatter([best["selected_epoch"]], [100*best[key]], s=140, facecolors="none",
                            edgecolors=colors[arm], linewidths=2, zorder=5)
    for axis in axes:
        axis.set_ylabel("Macro-F1 (%)")
        axis.grid(axis="y", alpha=.2)
        axis.legend(frameon=False)
    axes[0].set(title="Full clean validation: 19,500 images", xlabel="Epoch", ylim=(99.5, 100))
    axes[1].set(title="Mean of four source-style validation variants", xlabel="Epoch", ylim=(97.5, 100))
    axes[2].set(title="Validation-selected checkpoints", ylim=(97.5, 100), xticks=np.arange(4),
                xticklabels=["H lower", "H higher", "E lower", "E higher"])
    fig.suptitle("Source-only matched training — validation evidence, not test or external performance", fontsize=12)
    fig.text(.5, .015, "Style proxy: 1,200 validation images per variant; all 26 logits remain active. Rings mark the frozen selected epochs.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, .95))
    fig.savefig(OUTPUT / "validation_comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
