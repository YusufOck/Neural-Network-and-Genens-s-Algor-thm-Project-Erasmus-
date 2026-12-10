from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluate_external_lunghist700 import (  # noqa: E402
    ExternalRecord,
    load_inventory,
    subgroup_metrics,
    targeted_metrics,
    validate_inventory,
)


class ExternalLungHist700Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = self.root / "nested" / "data"
        self.images = self.data / "images"
        rows = [
            {"image_id": "1", "patient_id": "10", "superclass": "aca", "subclass": "bd", "resolution": "20x"},
            {"image_id": "2", "patient_id": "20", "superclass": "nor", "subclass": "", "resolution": "40x"},
            {"image_id": "3", "patient_id": "30", "superclass": "scc", "subclass": "pd", "resolution": "20x"},
        ]
        self.metadata = self.data / "data.csv"
        self.data.mkdir(parents=True)
        with self.metadata.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for row in rows:
            slug = row["superclass"] if not row["subclass"] else f"{row['superclass']}_{row['subclass']}"
            folder = self.images / slug
            folder.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (12, 10), (100, 80, 60)).save(
                folder / f"{slug}_{row['resolution']}_{row['image_id']}.jpg"
            )
        self.config = {
            "dataset": {
                "expected_image_count": 3,
                "expected_patient_count": 3,
                "expected_resolution_counts": {"20x": 2, "40x": 1},
                "expected_superclass_counts": {"aca": 1, "nor": 1, "scc": 1},
            },
            "label_mapping": {
                "aca": "lung_aca",
                "nor": "lung_bnt",
                "scc": "lung_scc",
            },
        }

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_frozen_config_declares_no_training_and_official_archive(self) -> None:
        config = json.loads(
            (ROOT / "config" / "external_lunghist700_v1.json").read_text(encoding="utf-8")
        )
        self.assertTrue(config["does_not_train_or_change_weights"])
        self.assertEqual(config["dataset"]["expected_image_count"], 691)
        self.assertEqual(config["dataset"]["expected_patient_count"], 45)
        self.assertEqual(config["dataset"]["archive_file_id"], 45206104)
        self.assertEqual(config["dataset"]["archive_md5"], "82cb8790152631eba41da228522ad0ef")
        self.assertEqual(
            config["label_mapping"],
            {"aca": "lung_aca", "nor": "lung_bnt", "scc": "lung_scc"},
        )

    def test_inventory_uses_official_metadata_path_convention(self) -> None:
        metadata, records = load_inventory(self.root, self.config)
        self.assertEqual(metadata, self.metadata)
        self.assertEqual(len(records), 3)
        self.assertEqual([record.true_leaf for record in records], ["lung_aca", "lung_bnt", "lung_scc"])
        self.assertEqual([record.differentiation for record in records], ["bd", "normal", "pd"])

    def test_inventory_rejects_missing_image(self) -> None:
        next(self.images.rglob("*.jpg")).unlink()
        with self.assertRaises(FileNotFoundError):
            load_inventory(self.root, self.config)

    def test_inventory_accepts_reused_image_id_when_paths_are_unique(self) -> None:
        records = [
            ExternalRecord(
                image_path=self.root / "first.jpg",
                relative_path="data/images/aca_bd/aca_bd_20x_901.jpg",
                image_id="901",
                patient_id="1",
                superclass="aca",
                subclass="bd",
                resolution="20x",
                true_leaf="lung_aca",
            ),
            ExternalRecord(
                image_path=self.root / "second.jpg",
                relative_path="data/images/aca_bd/aca_bd_40x_901.jpg",
                image_id="901",
                patient_id="1",
                superclass="aca",
                subclass="bd",
                resolution="40x",
                true_leaf="lung_aca",
            ),
        ]
        config = {
            "dataset": {
                "expected_image_count": 2,
                "expected_patient_count": 1,
                "expected_resolution_counts": {"20x": 1, "40x": 1},
                "expected_superclass_counts": {"aca": 2},
            }
        }
        validate_inventory(records, config)

    def test_native_metrics_penalize_predictions_outside_lung_labels(self) -> None:
        metrics = targeted_metrics(
            ["lung_aca", "lung_bnt", "lung_scc"],
            ["lung_aca", "breast_benign", "lung_scc"],
            ["lung_aca", "lung_bnt", "lung_scc"],
        )
        self.assertAlmostEqual(metrics["accuracy"], 2 / 3)
        self.assertAlmostEqual(metrics["balanced_accuracy"], 2 / 3)
        self.assertEqual(metrics["per_class"]["lung_bnt"]["recall"], 0.0)

    def test_subgroups_report_native_and_restricted_separately(self) -> None:
        rows = [
            {
                "resolution": "20x",
                "differentiation": "bd",
                "true_leaf": "lung_aca",
                "native_predicted_leaf": "breast_malignant",
                "restricted_predicted_leaf": "lung_aca",
            },
            {
                "resolution": "20x",
                "differentiation": "pd",
                "true_leaf": "lung_scc",
                "native_predicted_leaf": "lung_scc",
                "restricted_predicted_leaf": "lung_scc",
            },
            {
                "resolution": "40x",
                "differentiation": "normal",
                "true_leaf": "lung_bnt",
                "native_predicted_leaf": "lung_bnt",
                "restricted_predicted_leaf": "lung_bnt",
            },
        ]
        metrics = subgroup_metrics(rows, ["lung_aca", "lung_bnt", "lung_scc"])
        resolution_20x = next(row for row in metrics if row["group"] == "resolution" and row["value"] == "20x")
        self.assertEqual(resolution_20x["support"], 2)
        self.assertAlmostEqual(resolution_20x["native_accuracy"], 0.5)
        self.assertAlmostEqual(resolution_20x["restricted_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
