from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluate_external_lunghist700_scale_sensitivity import (  # noqa: E402
    build_variant_views,
    center_square,
    check_baseline_gate,
    fixed_five_crops,
    patient_cluster_bootstrap,
)


class ExternalScaleSensitivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config_path = ROOT / "config" / "external_lunghist700_scale_sensitivity_v2.json"
        cls.config = json.loads(cls.config_path.read_text(encoding="utf-8"))

    def test_contract_is_no_training_and_report_all(self) -> None:
        self.assertTrue(self.config["does_not_train_or_change_weights"])
        self.assertTrue(self.config["does_not_select_or_replace_the_model"])
        self.assertEqual(
            self.config["reporting_contract"]["selection_rule"],
            "none_report_all_variants",
        )
        self.assertFalse(
            self.config["reporting_contract"]["may_hide_direct_resize_baseline"]
        )

    def test_four_variants_and_view_counts_are_frozen(self) -> None:
        variants = self.config["view_variants"]
        self.assertEqual(
            [variant["id"] for variant in variants],
            [
                "direct_resize_224",
                "center_square_1200",
                "five_crop_768_mean_logits",
                "full_plus_five_crop_768_mean_logits",
            ],
        )
        image = Image.new("RGB", (1600, 1200), (12, 34, 56))
        self.assertEqual(
            [len(build_variant_views(image, variant)) for variant in variants],
            [1, 1, 5, 6],
        )

    def test_center_square_preserves_shorter_side(self) -> None:
        image = Image.new("RGB", (1600, 1200), "white")
        self.assertEqual(center_square(image).size, (1200, 1200))

    def test_fixed_five_crops_are_unique_and_768_square(self) -> None:
        image = Image.new("RGB", (1600, 1200))
        pixels = image.load()
        for y in range(1200):
            for x in range(1600):
                pixels[x, y] = (x % 251, y % 251, (x + y) % 251)
        crops = fixed_five_crops(image, 768)
        self.assertEqual(len(crops), 5)
        self.assertTrue(all(crop.size == (768, 768) for crop in crops))
        signatures = {
            (crop.getpixel((0, 0)), crop.getpixel((767, 767))) for crop in crops
        }
        self.assertEqual(len(signatures), 5)

    def test_baseline_gate_passes_exact_values_and_rejects_drift(self) -> None:
        gate = self.config["baseline_reproduction_gate"]
        metrics = {
            "native_26_way": {
                "accuracy": gate["native_accuracy"],
                "macro_f1": gate["native_macro_f1"],
            },
            "restricted_lung_3_way": {
                "accuracy": gate["restricted_accuracy"],
                "macro_f1": gate["restricted_macro_f1"],
            },
        }
        self.assertTrue(check_baseline_gate(metrics, gate)["passed"])
        metrics["native_26_way"]["accuracy"] += 1e-4
        self.assertFalse(check_baseline_gate(metrics, gate)["passed"])

    def test_patient_bootstrap_is_deterministic_and_clustered(self) -> None:
        rows = [
            {
                "patient_id": "p1",
                "true_leaf": "lung_aca",
                "native_predicted_leaf": "lung_aca",
                "restricted_predicted_leaf": "lung_aca",
            },
            {
                "patient_id": "p1",
                "true_leaf": "lung_aca",
                "native_predicted_leaf": "breast_malignant",
                "restricted_predicted_leaf": "lung_scc",
            },
            {
                "patient_id": "p2",
                "true_leaf": "lung_bnt",
                "native_predicted_leaf": "lung_bnt",
                "restricted_predicted_leaf": "lung_bnt",
            },
            {
                "patient_id": "p3",
                "true_leaf": "lung_scc",
                "native_predicted_leaf": "lung_scc",
                "restricted_predicted_leaf": "lung_scc",
            },
        ]
        labels = ["lung_aca", "lung_bnt", "lung_scc"]
        first = patient_cluster_bootstrap(rows, labels, 40, 0.95, 42)
        second = patient_cluster_bootstrap(rows, labels, 40, 0.95, 42)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 6)
        self.assertTrue(all(row["unique_patient_count"] == 3 for row in first))

    def test_script_contains_no_training_operations(self) -> None:
        source = (
            ROOT / "src" / "evaluate_external_lunghist700_scale_sensitivity.py"
        ).read_text(encoding="utf-8")
        self.assertNotIn("optimizer.step", source)
        self.assertNotIn("loss.backward", source)
        self.assertNotIn("model.train()", source)
        self.assertIn("torch.inference_mode()", source)


if __name__ == "__main__":
    unittest.main()
