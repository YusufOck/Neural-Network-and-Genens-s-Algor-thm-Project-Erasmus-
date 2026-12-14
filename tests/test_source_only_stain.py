from __future__ import annotations

import argparse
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
import train_source_only_stain as training
from stain_augmentation import perturb_stain
from train import build_transforms
from training_support import sha256_file


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer4 = torch.nn.Linear(3, 5)
        self.fc = torch.nn.Sequential(torch.nn.Dropout(.3), torch.nn.Linear(5, 2))

    def forward(self, tensor):
        return self.fc(torch.relu(self.layer4(tensor.mean(dim=(2, 3)))))


def tiny_initial(*args):
    torch.manual_seed(42)
    return TinyModel()


class SourceOnlyStainTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_identity_roundtrip_and_background_retention(self):
        rgb = np.random.default_rng(42).integers(0, 256, (64, 71, 3), dtype=np.uint8)
        rgb[0] = 255
        rgb[1] = 0
        image = Image.fromarray(rgb)
        self.assertTrue(np.array_equal(rgb, np.asarray(perturb_stain(image))))
        changed = np.asarray(perturb_stain(image, [.8, 1.2], [-.02, .02]))
        self.assertTrue(np.array_equal(changed[:2], rgb[:2]))
        self.assertEqual(changed.shape, rgb.shape)
        self.assertGreater(float(np.abs(changed.astype(float)-rgb).mean()), 1.)
        with self.assertRaises(ValueError):
            perturb_stain(image, [float("nan"), 1.])

    def test_class_gating_geometry_and_determinism(self):
        config = training.read_json(training.DEFAULT_CONFIG)
        config["stain_policy"]["probability"] = 1.
        _, transform = build_transforms(224, "none", "imagenet")
        image = Image.fromarray(np.random.default_rng(3).integers(20, 240, (256, 200, 3), dtype=np.uint8))
        row = {"relative_path": "train/example.png", "subclass": "brain_glioma"}
        control = training.training_image(image, row, config, 2, "control", transform)
        stain = training.training_image(image, row, config, 2, "stain", transform)
        self.assertEqual(control.tobytes(), stain.tobytes())
        row["subclass"] = "colon_aca"
        first = training.training_image(image, row, config, 2, "stain", transform)
        second = training.training_image(image, row, config, 2, "stain", transform)
        self.assertEqual(first.tobytes(), second.tobytes())
        self.assertEqual(first.size, control.size)
        self.assertNotEqual(first.tobytes(), control.tobytes())
        config["stain_policy"]["probability"] = 0
        self.assertEqual(control.tobytes(), training.training_image(image, row, config, 2, "stain", transform).tobytes())

    def test_proxy_keeps26_prediction_choices_and_supported_macro_average(self):
        matrix = np.zeros((26, 26), dtype=np.int64)
        matrix[0, 0] = 3
        matrix[0, 25] = 1  # Out-of-proxy class prediction remains an error.
        matrix[1, 1] = 4
        metrics = training.supported_metrics(matrix, [str(i) for i in range(26)])
        self.assertEqual(metrics["prediction_choices"], 26)
        self.assertEqual(metrics["macro_average_over"], ["0", "1"])
        self.assertAlmostEqual(metrics["accuracy"], .875)
        self.assertAlmostEqual(metrics["macro_f1"], (6/7+1)/2)
        self.assertFalse(training.selection(.98, [1.] * 4, .985)[0])

    def fixture(self, base):
        config = training.read_json(training.DEFAULT_CONFIG)
        live = training.read_json(ROOT / config["live_config"])
        classes = ["breast_benign", "breast_malignant"]
        live["class_names"] = classes
        live_path = base / "live.json"
        training.atomic_json(live_path, live)
        root = base / "images"
        root.mkdir()
        rows = []
        for split in ("train", "val", "test"):
            for i, leaf in enumerate(classes):
                for j in range(2):
                    name = f"{split}_{leaf}_{j}.png"
                    rows.append({"relative_path": name, "subclass": leaf, "split": split})
                    # Deliberately absent test images prove they are never opened.
                    if split != "test":
                        Image.new("RGB", (40, 35), (40+i*130, 35+j*20, 70)).save(root / name)
        split_path = base / "split.csv"
        training.write_csv(split_path, rows)
        initial = base / "initial.pth"
        initial.write_bytes(b"mock-initialization")
        config.update(live_config=str(live_path), split_manifest=str(split_path), split_sha256=sha256_file(split_path),
                      init_checkpoint_sha256=sha256_file(initial), histology_leaves=classes,
                      train_count=4, validation_count=4, train_per_leaf=2, validation_per_leaf=2,
                      validation_proxy_per_leaf=1, image_size=32, batch_size=2, workers=0,
                      epochs=2, checkpoint_every_batches=1, clean_validation_macro_f1_floor=0)
        config_path = base / "config.json"
        training.atomic_json(config_path, config)
        return argparse.Namespace(config=str(config_path), data_dir=str(root), init_checkpoint=str(initial),
                                  output_dir=str(base / "interrupted"), stage="preflight", device="cpu")

    def test_committed_batch_disconnect_resume_is_bitwise_equal_and_test_unopened(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            args = self.fixture(Path(temp))
            with patch.object(training, "model_from_initial", side_effect=tiny_initial):
                training.run(args)
                report = training.read_json(Path(args.output_dir) / "preflight_report.json")
                self.assertEqual(report["test_images_opened"], 0)
                self.assertEqual(report["external_images_used"], 0)
                self.assertEqual(report["histology_training_images"], 4)
                self.assertEqual(report["maximum_optimizer_updates_per_arm"], 4)
                args.stage = "train"
                actual_atomic = training.atomic_json
                interrupted = []

                def disconnect(path, payload):
                    actual_atomic(path, payload)
                    if path.name == "last_checkpoint.json" and not interrupted:
                        interrupted.append(1)
                        raise RuntimeError("simulated committed-batch disconnect")

                with patch.object(training, "atomic_json", side_effect=disconnect):
                    with self.assertRaisesRegex(RuntimeError, "simulated"):
                        training.run(args)
                training.run(args)
                interrupted_root = Path(args.output_dir)
                args.output_dir = str(Path(temp) / "uninterrupted")
                args.stage = "preflight"
                training.run(args)
                args.stage = "train"
                training.run(args)
            for arm in ("control", "stain"):
                def payload(folder):
                    ptr = training.read_json(folder / "last_checkpoint.json")
                    return torch.load(folder / ptr["file"], map_location="cpu", weights_only=True)
                a, b = payload(interrupted_root / arm), payload(Path(args.output_dir) / arm)
                self.assertEqual(a["state"]["history"], b["state"]["history"])
                for key in a["model_state_dict"]:
                    self.assertTrue(torch.equal(a["model_state_dict"][key], b["model_state_dict"][key]), key)
                summary = training.read_json(interrupted_root / arm / "training_summary.json")
                self.assertEqual(sha256_file(interrupted_root / arm / "best_model.pth"), summary["checkpoint_sha256"])
            summary = training.read_json(interrupted_root / "training_summary.json")
            self.assertTrue(summary["ready_for_comparison"])
            self.assertFalse(summary["test_evaluated"])
            self.assertFalse(summary["external_evaluated"])
            # A modified source image cannot silently reuse the old run.
            Image.new("RGB", (40, 35), "white").save(next(Path(args.data_dir).glob("train_*.png")))
            with self.assertRaisesRegex(ValueError, "contract changed"):
                training.prepare(args)

    def test_preview_uses_training_only_and_runs_without_checkpoint(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            args = self.fixture(Path(temp))
            args.stage = "preview"
            args.init_checkpoint = ""
            training.run(args)
            report = training.read_json(Path(args.output_dir) / "preview_report.json")
            self.assertEqual(report["sample_count"], 2)
            self.assertFalse(report["training_started"])
            self.assertEqual(report["test_images_opened"], 0)

    def test_notebook_cells_compile_and_pins_match_current_files(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        from build_source_only_stain_notebook import build
        with tempfile.TemporaryDirectory() as temp:
            notebook = build(Path(temp) / "notebook.ipynb")
        cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(cells), 5)
        for i, source in enumerate(cells):
            compile(source, f"cell_{i+1}", "exec")
        self.assertIn("AUTHORIZE_SOURCE_ONLY_TRAINING = False", cells[3])
        self.assertIn("--stage', 'preflight'", cells[2])
        self.assertIn("--stage', 'preview'", cells[2])
        self.assertNotIn("evaluate_external", "\n".join(cells))
        self.assertNotIn("--stage', 'train'", "\n".join(cells[:3]))
        self.assertIn(sha256_file(ROOT / "src/train_source_only_stain.py"), cells[1])
        self.assertIn(".pth", cells[4])

    def test_real_model_has_only_layer4_and_fc_trainable(self):
        from train import build_model
        from training_support import set_training_mode
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "initial.pth"
            config = training.read_json(training.DEFAULT_CONFIG)
            classes = training.read_json(ROOT / config["live_config"])["class_names"]
            initial = build_model("resnet18", 26, False, True, .3)
            torch.save({"class_names": classes, "args": {"model": "resnet18", "target_level": "subclass"},
                        "model_state_dict": initial.state_dict()}, path)
            config["init_checkpoint_sha256"] = sha256_file(path)
            model = training.model_from_initial(path, config, classes, "cpu")
            self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 8407066)
            self.assertTrue(all(p.requires_grad == name.startswith(("layer4.", "fc.")) for name, p in model.named_parameters()))
            set_training_mode(model, True)
            self.assertFalse(model.bn1.training)
            self.assertTrue(model.layer4[0].bn1.training)


if __name__ == "__main__":
    unittest.main()
