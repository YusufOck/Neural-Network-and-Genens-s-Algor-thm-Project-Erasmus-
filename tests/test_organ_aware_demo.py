from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import predict_organ_aware as demo
from build_organ_aware_demo_notebook import build


class TinyModel(torch.nn.Module):
    def __init__(self, classes):
        super().__init__()
        values = torch.zeros(len(classes))
        values[classes.index("breast_malignant")] = 8
        values[classes.index("colon_bnt")] = 3
        values[classes.index("colon_aca")] = 1
        self.values = torch.nn.Parameter(values)
        self.calls = 0

    def forward(self, tensor):
        self.calls += 1
        return self.values.unsqueeze(0).repeat(len(tensor), 1)


class OrganAwareDemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.config, cls.crc = demo.load_config()
        cls.classes = demo.read_json(ROOT / cls.crc["live_config"])["class_names"]

    def test_groups_partition_original26_without_changing_parent_map(self):
        flattened = [leaf for values in self.config["groups"].values() for leaf in values]
        self.assertEqual(len(flattened), len(set(flattened)))
        self.assertEqual(set(flattened), set(self.classes))
        self.assertEqual(len(self.config["groups"]), 9)
        self.assertEqual(self.config["groups"]["Colon"], ["colon_aca", "colon_bnt"])
        taxonomy = demo.read_json(ROOT / "config/label_taxonomy.json")["labels"]
        self.assertEqual(len({value["parent_group"] for value in taxonomy.values()}), 8)

    def test_user_group_changes_decision_set_not_native_logits(self):
        logits = TinyModel(self.classes).values
        result = demo.select_group(logits, self.classes, "Colon", self.config)
        self.assertEqual(result["native_predicted_leaf"], "breast_malignant")
        self.assertEqual(result["predicted_leaf"], "colon_bnt")
        self.assertFalse(result["automatic_organ_detection"])
        self.assertEqual(result["group_supplied_by"], "user")
        self.assertAlmostEqual(result["conditional_score"], torch.softmax(torch.tensor([1., 3.]), 0)[1].item())
        self.assertEqual(result["supported_leaves"], ["colon_aca", "colon_bnt"])

    def test_invalid_group_and_nonfinite_logits_are_rejected(self):
        with self.assertRaises(ValueError):
            demo.select_group(torch.zeros(26), self.classes, "Unknown organ", self.config)
        with self.assertRaises(ValueError):
            demo.select_group(torch.full((26,), float("nan")), self.classes, "Colon", self.config)

    def test_ground_truth_is_not_an_inference_input_and_weights_do_not_change(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.png"
            Image.new("RGB", (8, 8), "blue").save(path)
            model = TinyModel(self.classes).eval()
            before = demo.state_digest(model)
            transform = lambda image: torch.zeros(3, 8, 8)
            left = demo.predict(path, "Colon", model, transform, self.classes, self.config, "colon_aca")
            right = demo.predict(path, "Colon", model, transform, self.classes, self.config, "colon_bnt")
            self.assertEqual(left["predicted_leaf"], right["predicted_leaf"])
            self.assertEqual(left["conditional_probabilities"], right["conditional_probabilities"])
            self.assertFalse(left["correct_when_known"])
            self.assertTrue(right["correct_when_known"])
            self.assertFalse(left["expected_label_used_for_inference"])
            self.assertEqual(demo.state_digest(model), before)
            demo.render_card(path, right, Path(directory) / "card.png")
            self.assertTrue((Path(directory) / "card.png").is_file())

    def test_known_incompatible_label_stops_before_forward(self):
        model = TinyModel(self.classes)
        with self.assertRaises(ValueError):
            demo.predict(Path("not_opened.png"), "Colon", model, None, self.classes, self.config, "breast_benign")
        self.assertEqual(model.calls, 0)

    def test_masking_matches_saved_crc_diagnostic_for_stable_probability_rows(self):
        payload = demo.read_json(ROOT / self.config["reference_predictions"])
        checked = 0
        for row in payload["rows"]:
            values = torch.tensor(row["probabilities"], dtype=torch.float64)
            indices = [self.classes.index(leaf) for leaf in self.config["groups"]["Colon"]]
            if values[indices].sum() <= 1e-12:
                continue
            result = demo.select_group(values.clamp_min(1e-300).log(), self.classes, "Colon", self.config)
            self.assertEqual(result["predicted_leaf"], row["restricted_predicted_leaf"])
            checked += 1
        self.assertEqual(checked, 1838)

    def test_all_eight_reference_examples_include_failures(self):
        payload = demo.read_json(ROOT / self.config["reference_predictions"])
        by_path = {row["relative_path"]: row for row in payload["rows"]}
        records = demo.crc_review_records(self.crc)
        self.assertEqual(len(records), 8)
        correct = sum(by_path[row["relative_path"]]["restricted_predicted_leaf"] == row["mapped_leaf"] for row in records)
        self.assertEqual(correct, 5)

    def test_notebook_compiles_and_forms_have_valid_group_choices(self):
        with tempfile.TemporaryDirectory() as directory:
            path = build(Path(directory) / "demo.ipynb")
            notebook = json.loads(path.read_text(encoding="utf-8"))
            cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
            self.assertEqual(len(cells), 5)
            for index, value in enumerate(cells):
                compile(value, f"cell{index}", "exec")
            form = next(line for line in cells[3].splitlines() if line.startswith("GROUP ="))
            self.assertEqual(json.loads(form.split("#@param", 1)[1]), list(self.config["groups"]))
            self.assertIn(demo.sha(ROOT / "src/predict_organ_aware.py"), cells[1])
            self.assertNotIn("NCT-CRC-HE-100K", "\n".join(cells))
            self.assertIn("reference reproduction is not", " ".join(cells).lower())


if __name__ == "__main__":
    unittest.main()
