from __future__ import annotations

import argparse
import copy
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
import train_controlled_robustness as training
import compare_controlled_robustness as comparison
from build_controlled_robustness_notebook import build
from evaluate_internal_robustness import (
    DEFAULT_CONFIG as INTERNAL_CONFIG, atomic_json, evaluate_variant, prepare_tensor,
    test_image_digest, write_csv,
)
from train import build_model, build_transforms
from training_support import sha256_file, set_training_mode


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


class ControlledRobustnessTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_proxy_is_validation_only_deterministic_and_balanced(self):
        rows = [{"subclass": leaf, "split": split, "relative_path": f"{split}/{leaf}_{i}"}
                for leaf in ("a", "b") for split in ("train", "val", "test") for i in range(3)]
        first = training.validation_proxy(rows, ["a", "b"], 2, 42)
        second = training.validation_proxy(rows[::-1], ["a", "b"], 2, 42)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 4)
        self.assertTrue(all(row["split"] == "val" for row in first))
        with self.assertRaises(ValueError):
            training.validation_proxy(rows, ["a", "b"], 4, 42)

    def test_orientation_is_matched_and_robust_corruption_is_reproducible(self):
        config = training.read_json(training.DEFAULT_CONFIG)
        _, transform = build_transforms(224, "none", "imagenet")
        array = np.random.default_rng(42).integers(0, 256, (256, 256, 3), dtype=np.uint8)
        image = Image.fromarray(array)
        row = {"relative_path": "train/example.png"}
        config["training_corruption_probability"] = 0
        control = training.training_image(image, row, config, 2, "control", transform)
        robust = training.training_image(image, row, config, 2, "robust", transform)
        self.assertEqual(control.tobytes(), robust.tobytes())
        config["training_corruption_probability"] = 1
        first = training.training_image(image, row, config, 2, "robust", transform)
        second = training.training_image(image, row, config, 2, "robust", transform)
        self.assertEqual(first.tobytes(), second.tobytes())
        self.assertNotEqual(first.tobytes(), control.tobytes())

    def test_checkpoint_selection_requires_clean_floor(self):
        self.assertEqual(training.selection(.99, [.8] * 5, .985), (True, .895))
        eligible, score = training.selection(.98, [1.] * 5, .985)
        self.assertFalse(eligible)
        self.assertAlmostEqual(score, .99)
        with self.assertRaises(ValueError):
            training.selection(.99, [.8] * 4, .985)

    def test_real_resnet_scope_and_frozen_batchnorm(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "head.pth"
            config = training.read_json(training.DEFAULT_CONFIG)
            classes = training.read_json(ROOT / config["live_config"])["class_names"]
            model = build_model("resnet18", 26, False, False, .3)
            torch.save({"class_names": classes, "args": {"model": "resnet18", "target_level": "subclass"},
                        "model_state_dict": model.state_dict()}, path)
            config["init_checkpoint_sha256"] = sha256_file(path)
            result = training.model_from_initial(path, config, classes, "cpu")
            self.assertEqual(sum(p.numel() for p in result.parameters() if p.requires_grad), 8407066)
            self.assertTrue(all(p.requires_grad == name.startswith(("layer4.", "fc.")) for name, p in result.named_parameters()))
            set_training_mode(result, True)
            self.assertFalse(result.bn1.training)
            self.assertTrue(result.layer4[0].bn1.training)

    def make_fixture(self, base):
        config = training.read_json(training.DEFAULT_CONFIG)
        live = training.read_json(ROOT / config["live_config"])
        classes = live["class_names"][:2]
        live["class_names"] = classes
        live_path = base / "live.json"
        atomic_json(live_path, live)
        root = base / "images"
        root.mkdir()
        rows = []
        for split in ("train", "val", "test"):
            for class_index, leaf in enumerate(classes):
                for j in range(2):
                    name = f"{split}_{leaf}_{j}.png"
                    rows.append({"relative_path": name, "subclass": leaf, "main_class": "ALL", "split": split, "family_id": name})
                    # Missing test image files prove that preparation/training do not open them.
                    if split != "test":
                        Image.new("RGB", (40, 35), (40 + 130 * class_index, 35 + j * 20, 70)).save(root / name)
        split_path = base / "split.csv"
        write_csv(split_path, rows)
        init = base / "initial.pth"
        init.write_bytes(b"mock-initialization")
        internal_config = training.read_json(INTERNAL_CONFIG)
        internal_config.update(image_count=4, images_per_leaf=2, chunk_size=2, image_size=32)
        internal_path = base / "internal.json"
        atomic_json(internal_path, internal_config)
        config.update(live_config=str(live_path), split_manifest=str(split_path), split_sha256=sha256_file(split_path),
                      init_checkpoint_sha256=sha256_file(init), train_count=4, validation_count=4,
                      train_per_leaf=2, validation_per_leaf=2, validation_proxy_per_leaf=1,
                      image_size=32, batch_size=2, workers=0, epochs=2, checkpoint_every_batches=1,
                      clean_validation_macro_f1_floor=0, internal_audit_config=str(internal_path),
                      historical_internal_manifest=str(base / "historical_manifest.json"))
        config_path = base / "config.json"
        atomic_json(config_path, config)
        args = argparse.Namespace(config=str(config_path), data_dir=str(root), init_checkpoint=str(init),
                                  output_dir=str(base / "interrupted"), stage="preflight", device="cpu")
        return config, classes, rows, root, args

    def test_training_batch_resume_matches_uninterrupted_and_internal_comparison(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            base = Path(temporary)
            config, classes, rows, root, args = self.make_fixture(base)
            with patch.object(training, "model_from_initial", side_effect=tiny_initial):
                training.run(args)
                preflight = training.read_json(Path(args.output_dir) / "preflight_report.json")
                self.assertEqual(preflight["test_images_opened"], 0)
                self.assertFalse((Path(args.output_dir) / "control").exists())
                args.stage = "train"
                actual_atomic = training.atomic_json
                interrupted = []

                def interrupt_after_durable_pointer(path, payload):
                    actual_atomic(path, payload)
                    if path.name == "last_checkpoint.json" and not interrupted:
                        interrupted.append(1)
                        raise RuntimeError("simulated disconnect after committed batch")

                with patch.object(training, "atomic_json", side_effect=interrupt_after_durable_pointer):
                    with self.assertRaisesRegex(RuntimeError, "simulated disconnect"):
                        training.run(args)
                pointer = training.read_json(Path(args.output_dir) / "control/last_checkpoint.json")
                self.assertEqual(pointer["next_batch"], 1)
                training.run(args)
                interrupted_root = Path(args.output_dir)
                args.output_dir = str(base / "uninterrupted")
                training.run(args)
            for arm in ("control", "robust"):
                def last_payload(folder):
                    ptr = training.read_json(folder / "last_checkpoint.json")
                    return torch.load(folder / ptr["file"], map_location="cpu", weights_only=True)
                first = last_payload(interrupted_root / arm)
                second = last_payload(Path(args.output_dir) / arm)
                self.assertEqual(first["state"]["history"], second["state"]["history"])
                for key in first["model_state_dict"]:
                    self.assertTrue(torch.equal(first["model_state_dict"][key], second["model_state_dict"][key]), key)
            summary = training.read_json(interrupted_root / "training_summary.json")
            self.assertTrue(summary["ready_for_comparison"])
            self.assertFalse(summary["test_evaluated"])
            # Build a historical four-image fixture to exercise the real 16-condition comparison.
            test_rows = sorted([row for row in rows if row["split"] == "test"], key=lambda row: row["relative_path"])
            for i, row in enumerate(test_rows):
                Image.new("RGB", (40, 35), (30 + i * 40, 55, 85)).save(root / row["relative_path"])
            old = base / "historical"
            old.mkdir()
            model = tiny_initial().eval()
            _, transform = build_transforms(32, "none", "imagenet")
            variants = training.read_json(INTERNAL_CONFIG)["variants"]
            truth = np.array([classes.index(row["subclass"]) for row in test_rows])
            taxonomy = {leaf: {"parent_group": "ALL"} for leaf in classes}
            results, clean = [], None
            for variant in variants:
                tensors = []
                for row in test_rows:
                    with Image.open(root / row["relative_path"]) as image:
                        tensors.append(prepare_tensor(image.convert("RGB"), transform, variant))
                with torch.inference_mode():
                    values = torch.softmax(model(torch.stack(tensors)), dim=1).numpy()
                clean = values if clean is None else clean
                results.append(evaluate_variant(values, clean, truth, classes, taxonomy, variant))
                for start in range(0, 4, 2):
                    path = old / f"chunks/{variant['id']}/{start:06d}_{start+2:06d}.npz"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(path, probabilities=values[start:start+2])
            atomic_json(old / "summary.json", {"class_names": classes, "split_sha256": config["split_sha256"], "variants": results})
            atomic_json(old / "run_contract.json", {"test_images_content_sha256": test_image_digest(test_rows, root)})
            manifest = {"artifacts": [{"name": p.relative_to(old).as_posix(), "sha256": sha256_file(p), "size_bytes": p.stat().st_size}
                                      for p in sorted(old.rglob("*")) if p.is_file()]}
            atomic_json(old / "hash_manifest.json", manifest)
            (base / "historical_manifest.json").write_bytes((old / "hash_manifest.json").read_bytes())
            compare_args = argparse.Namespace(config=args.config, training_dir=str(interrupted_root), device="cpu",
                                              data_dir=str(root), original_audit_dir=str(old))

            def load_tiny(path, expected, *unused):
                comparison.require_hash(path, expected)
                model = TinyModel()
                model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"])
                return model.eval()

            with patch.object(comparison, "load_selected_model", side_effect=load_tiny):
                comparison.internal(compare_args)
            result = training.read_json(interrupted_root / "comparison/internal/summary.json")
            self.assertEqual(result["new_prediction_count"], 128)
            self.assertEqual(result["variant_count"], 16)
            with patch.object(comparison, "load_selected_model", side_effect=AssertionError("Must reuse completion")):
                comparison.internal(compare_args)
            # Corrupt best weights must be rejected before inference.
            (interrupted_root / "robust/best_model.pth").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                comparison.freeze(compare_args, "external")

    def test_notebook_compiles_hashes_match_and_stages_are_separate(self):
        notebook = build()
        checked_in = json.loads((ROOT / "notebooks/resnet18_controlled_robustness_training_colab.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(notebook, checked_in)
        sources = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
        self.assertEqual(len(sources), 9)
        for i, source in enumerate(sources):
            compile(source, f"cell_{i}", "exec")
        self.assertIn("--stage', 'preflight", sources[2])
        self.assertIn("RUN_CONTROLLED_TRAINING = False", sources[3])
        self.assertIn("RUN_INTERNAL_COMPARISON = False", sources[5])
        self.assertIn("RUN_EXTERNAL_COMPARISON = False", sources[7])
        self.assertIn(".pth", sources[2])

    def test_external_comparison_reports_four_variants_and_reuses_completion(self):
        import evaluate_external_lunghist700 as external_base
        import evaluate_external_lunghist700_scale_sensitivity as external_scale
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            base = Path(temporary)
            dataset = base / "data"
            dataset.mkdir()
            metadata = dataset / "data.csv"
            metadata.write_bytes(b"mock-metadata")
            archive = base / "archive.rar"
            archive.write_bytes(b"mock-rar")
            config = training.read_json(training.DEFAULT_CONFIG)
            external_config = training.read_json(ROOT / config["external_audit_config"])
            external_config["dataset"].update(archive_size_bytes=archive.stat().st_size,
                                              archive_md5=external_base.md5_file(archive))
            external_config["patient_cluster_bootstrap"]["replicates"] = 10
            config_path = base / "external.json"
            atomic_json(config_path, external_config)
            config["external_audit_config"] = str(config_path)
            leaves = ["lung_aca", "lung_bnt", "lung_scc"]
            records, rows = [], []
            for i, leaf in enumerate(leaves):
                path = dataset / f"image_{i}.jpg"
                Image.new("RGB", (40, 40), "red").save(path)
                records.append(external_base.ExternalRecord(image_path=path, relative_path=path.name,
                    image_id=str(i), patient_id=f"p{i}", superclass=("aca", "nor", "scc")[i],
                    subclass="", resolution="40x", true_leaf=leaf))
                rows.append({"relative_path": path.name, "patient_id": f"p{i}", "true_leaf": leaf,
                             "resolution": "40x", "differentiation": "",
                             "native_predicted_leaf": leaf, "restricted_predicted_leaf": leaf})
            historical = {"metadata_sha256": sha256_file(metadata), "variants": [
                {"variant_id": v["id"], "metrics": external_scale.evaluate_rows(rows, leaves)}
                for v in external_config["view_variants"]]}
            historical_path = base / "historical.json"
            atomic_json(historical_path, historical)
            config["historical_external_summary"] = str(historical_path)
            output = base / "comparison"
            output.mkdir()
            args = argparse.Namespace(external_dir=str(dataset), external_archive=str(archive), device="cpu")
            frozen = {"checkpoint_sha256": {"control": "control_hash", "robust": "robust_hash"}}
            with patch.object(comparison, "freeze", return_value=(config, base, output, frozen)), \
                 patch.object(external_base, "load_inventory", return_value=(metadata, records)), \
                 patch.object(comparison, "load_selected_model", return_value=TinyModel().eval()), \
                 patch.object(external_scale, "run_variant_inference", return_value=rows) as inference:
                comparison.external(args)
                self.assertEqual(inference.call_count, 8)
            summary = training.read_json(output / "summary.json")
            self.assertEqual(summary["image_count"], 3)
            self.assertEqual(len(summary["results"]["robust"]), 4)
            self.assertTrue(summary["does_not_train_or_select_a_model"])
            with patch.object(comparison, "freeze", return_value=(config, base, output, frozen)), \
                 patch.object(external_base, "load_inventory", return_value=(metadata, records)), \
                 patch.object(comparison, "load_selected_model", side_effect=AssertionError("Already complete")):
                comparison.external(args)


if __name__ == "__main__":
    unittest.main()
