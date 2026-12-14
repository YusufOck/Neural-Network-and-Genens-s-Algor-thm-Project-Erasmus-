"""Render a UI preview from an already verified saved prediction; no model inference."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from predict_organ_aware import atomic_json, load_config, read_json, render_card, sha


def main():
    config, crc = load_config()
    reference = ROOT / config["reference_predictions"]
    assert sha(reference) == config["reference_predictions_sha256"]
    relative = "CRC-VAL-HE-7K/NORM/NORM-TCGA-ICAGCHVP.tif"
    saved = next(row for row in read_json(reference)["rows"] if row["relative_path"] == relative)
    image = ROOT / "artifacts/external_crc7k/eligible_images" / relative
    assert sha(image) == saved["image_sha256"]
    result = {"selected_group": "Colon", "predicted_leaf": saved["restricted_predicted_leaf"],
              "conditional_score": max(saved["restricted_probabilities"]), "expected_leaf_when_known": saved["true_leaf"],
              "correct_when_known": saved["restricted_predicted_leaf"] == saved["true_leaf"],
              "native_predicted_leaf": saved["native_predicted_leaf"], "native_confidence": saved["native_confidence"]}
    output = ROOT / "research/interface_previews/organ_aware_demo_v1"
    output.mkdir(parents=True, exist_ok=True)
    render_card(image, result, output / "preview_from_verified_sample08.png")
    atomic_json(output / "preview_provenance.json", {"status": "ui_preview_from_existing_verified_prediction",
        "not_a_new_inference_run": True, "reference_predictions_sha256": sha(reference),
        "source_image_sha256": sha(image), "source_relative_path": relative,
        "predictor_sha256": sha(ROOT / "src/predict_organ_aware.py"),
        "organ_config_sha256": sha(ROOT / "config/organ_aware_demo_v1.json"), "result": result})
    print(output / "preview_from_verified_sample08.png")


if __name__ == "__main__":
    main()
