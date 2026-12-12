from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_internal_robustness as audit
from train import build_transforms
from build_internal_robustness_notebook import build


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    def forward(self, tensor):
        value = tensor.mean(dim=(1, 2, 3)) + self.anchor
        return torch.stack([value, -value], dim=1)


class InternalRobustnessTests(unittest.TestCase):
    def test_clean_is_original_transform_and_perturbations_are_deterministic(self):
        rng = np.random.default_rng(42)
        image = Image.fromarray(rng.integers(0, 256, (250, 300, 3), dtype=np.uint8))
        _, transform = build_transforms(224, "none", "imagenet")
        variants = audit.read_json(audit.DEFAULT_CONFIG)["variants"]
        self.assertTrue(torch.equal(transform(image), audit.prepare_tensor(image, transform, variants[0])))
        for variant in variants:
            first = audit.corrupt(image.resize((224, 224)), variant)
            second = audit.corrupt(image.resize((224, 224)), variant)
            self.assertEqual(first.size, (224, 224))
            self.assertEqual(first.tobytes(), second.tobytes())
        gray = audit.corrupt(image, {"axis": "saturation", "value": 0})
        array = np.asarray(gray)
        self.assertTrue(np.array_equal(array[:, :, 0], array[:, :, 1]))
        self.assertFalse(np.array_equal(np.asarray(image), array))

    def test_clean_gate_rejects_argmax_or_confidence_drift(self):
        reference = [{"relative_path": "a", "predicted_leaf": "x", "confidence": "0.8"}]
        self.assertTrue(audit.baseline_gate(np.array([[.8, .2]]), reference, ["x", "y"], 1e-4)["passed"])
        self.assertFalse(audit.baseline_gate(np.array([[.7, .3]]), reference, ["x", "y"], 1e-4)["passed"])
        self.assertFalse(audit.baseline_gate(np.array([[.2, .8]]), reference, ["x", "y"], 1e-4)["passed"])

    def test_metrics_and_paired_changes_have_known_answers(self):
        matrix = np.array([[2, 1], [1, 0]])
        metrics = audit.metrics_from_matrix(matrix, ["a", "b"])
        self.assertEqual(metrics["accuracy"], .5)
        self.assertAlmostEqual(metrics["macro_f1"], 1 / 3)
        taxonomy = {"a": {"parent_group": "p"}, "b": {"parent_group": "p"}}
        clean = np.array([[.9, .1], [.8, .2], [.1, .9], [.7, .3]])
        changed = np.array([[.1, .9], [.8, .2], [.1, .9], [.2, .8]])
        result = audit.evaluate_variant(changed, clean, np.array([0, 0, 1, 1]),
                                        ["a", "b"], taxonomy, {"id": "test", "axis": "blur", "severity": 1, "value": 1})
        self.assertEqual(result["paired_with_clean"]["clean_only_correct"], 1)
        self.assertEqual(result["paired_with_clean"]["corrupted_only_correct"], 1)
        self.assertEqual(result["parent"]["accuracy"], 1)

    def test_resume_uses_verified_shards_and_rejects_tampering(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = [{"relative_path": "a.png"}, {"relative_path": "b.png"}]
            for name in ("a.png", "b.png"):
                Image.new("RGB", (40, 40), "red").save(root / name)
            _, transform = build_transforms(224, "none", "imagenet")
            progress = {"artifacts": {}}
            model = ToyModel().eval()
            args = (model, transform, rows, root, {"id": "clean", "axis": "clean", "value": 0},
                    2, 2, 0, 1, root, progress)
            original_forward = model.forward
            calls = []

            def interrupted_forward(tensor):
                calls.append(1)
                if len(calls) == 2:
                    raise RuntimeError("simulated runtime disconnect")
                return original_forward(tensor)

            with patch.object(model, "forward", side_effect=interrupted_forward):
                with self.assertRaisesRegex(RuntimeError, "simulated runtime disconnect"):
                    audit.run_variant(*args)
            self.assertEqual(len(progress["artifacts"]), 1)
            expected = audit.run_variant(*args)
            with patch.object(model, "forward", side_effect=AssertionError("Must not recalculate")):
                self.assertTrue(np.array_equal(expected, audit.run_variant(*args)))
            shard = root / next(iter(progress["artifacts"]))
            shard.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                audit.run_variant(*args)

    def test_notebook_cells_compile_and_every_pin_matches(self):
        notebook = build()
        sources = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
        self.assertEqual(len(sources), 5)
        for i, source in enumerate(sources):
            compile(source, f"cell_{i}", "exec")
        self.assertIn("--preflight-only", sources[2])
        self.assertIn("RUN_ROBUSTNESS_AUDIT = False", sources[3])
        checked_in = json.loads((ROOT / "notebooks/resnet18_internal_robustness_colab.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(checked_in, notebook)

    def test_full_synthetic_run_preflight_completion_and_repeat(self):
        # Exercises the real run/finalize/resume path on four synthetic images, not model performance.
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            base = Path(temporary)
            root = base / "data"
            root.mkdir()
            original_config = audit.read_json(audit.DEFAULT_CONFIG)
            config = dict(original_config, image_count=4, images_per_leaf=2, chunk_size=2)
            live = audit.read_json(ROOT / original_config["live_config"])
            classes = live["class_names"][:2]
            live["class_names"] = classes
            checkpoint = base / "model.pth"
            checkpoint.write_bytes(b"synthetic-model-fixture")
            config["checkpoint_sha256"] = audit.sha256_file(checkpoint)
            live["checkpoint_sha256"] = config["checkpoint_sha256"]
            live_path = base / "live.json"
            audit.atomic_json(live_path, live)
            config["live_config"] = str(live_path)
            rows, reference = [], []
            _, transform = build_transforms(224, "none", "imagenet")
            model = ToyModel().eval()
            for i, leaf in enumerate(classes):
                for j in range(2):
                    path = f"{leaf}_{j}.png"
                    image = Image.new("RGB", (32, 48), (35 + i * 120, 25 + j * 30, 65))
                    image.save(root / path)
                    rows.append({"relative_path": path, "subclass": leaf, "split": "test"})
                    with torch.inference_mode():
                        values = torch.softmax(model(transform(image).unsqueeze(0)), dim=1)[0].numpy()
                    reference.append({"relative_path": path, "true_leaf": leaf,
                                      "predicted_leaf": classes[int(values.argmax())], "confidence": float(values.max())})
            split, reference_path = base / "split.csv", base / "reference.csv"
            audit.write_csv(split, rows)
            audit.write_csv(reference_path, reference)
            config["split_manifest"] = str(split)
            config["split_sha256"] = audit.sha256_file(split)
            config["reference_predictions_sha256"] = audit.sha256_file(reference_path)
            config_path = base / "config.json"
            audit.atomic_json(config_path, config)
            output = base / "out"
            args = argparse.Namespace(config=str(config_path), data_dir=str(root), checkpoint=str(checkpoint),
                                      reference_predictions=str(reference_path), output_dir=str(output),
                                      device="cpu", batch_size=4, workers=0, preflight_only=True)
            with patch.object(audit, "load_runtime") as runtime:
                audit.run(args)
                runtime.assert_not_called()
            self.assertFalse((output / "chunks").exists())
            taxonomy = {name: {"parent_group": "ALL"} for name in classes}
            with patch.object(audit, "load_runtime", return_value=(model, transform, classes, taxonomy, {})), \
                 patch.object(audit, "baseline_gate", return_value={"passed": False}):
                args.preflight_only = False
                with self.assertRaisesRegex(RuntimeError, "Clean reproduction failed"):
                    audit.run(args)
            self.assertFalse((output / "chunks/blur_0_5").exists())
            with patch.object(audit, "load_runtime", return_value=(model, transform, classes, taxonomy, {})):
                args.preflight_only = False
                audit.run(args)
            summary = audit.read_json(output / "summary.json")
            self.assertEqual(summary["total_prediction_count"], 64)
            self.assertEqual(summary["review_panel_count"], 10)
            self.assertTrue(summary["clean_reproduction_gate"]["passed"])
            audit.verify_manifest(output)
            with patch.object(audit, "load_runtime", side_effect=AssertionError("Already complete")):
                audit.run(args)
            # Resume must reject changed computation settings before loading a model.
            args.batch_size = 8
            with self.assertRaisesRegex(ValueError, "Resume contract changed"):
                audit.run(args)
            args.batch_size = 4
            Image.new("RGB", (32, 48), "white").save(root / rows[0]["relative_path"])
            with self.assertRaisesRegex(ValueError, "Resume contract changed"):
                audit.run(args)


if __name__ == "__main__":
    unittest.main()
