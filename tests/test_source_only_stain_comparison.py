from __future__ import annotations

import argparse
import json
import shutil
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
import compare_source_only_stain as comparison
import evaluate_external_crc7k as crc_module
import evaluate_external_lunghist700_scale_sensitivity as lung_module
from evaluate_external_lunghist700 import ExternalRecord
from evaluate_internal_robustness import atomic_json, prepare_tensor, evaluate_variant, test_image_digest
from train import build_transforms
from training_support import sha256_file


class TinyModel(torch.nn.Module):
    def __init__(self, count=26):
        super().__init__()
        self.fc = torch.nn.Linear(3, count)

    def forward(self, tensor):
        return self.fc(tensor.mean(dim=(2, 3)))


class SourceOnlyComparisonTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def base(self, folder):
        config = comparison.read_json(comparison.DEFAULT_CONFIG)
        config.update(workers=0, batch_size=2, image_size=32, lung_chunk_size=2)
        classes = comparison.read_json(ROOT / config["live_config"])["class_names"]
        hashes = {}
        for i, arm in enumerate(config["arms"]):
            path = folder / arm / "best_model.pth"
            path.parent.mkdir()
            torch.manual_seed(42+i)
            torch.save(TinyModel().state_dict(), path)
            hashes[arm] = sha256_file(path)
        frozen = {"checkpoint_sha256": hashes, "prediction_choices": 26}
        def load(path, expected, *args):
            comparison.require_hash(path, expected)
            model = TinyModel()
            model.load_state_dict(torch.load(path, weights_only=True))
            return model.eval()
        return config, classes, frozen, load

    def test_freeze_rejects_replaced_actual_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            training = Path(temp) / "training"
            shutil.copytree(ROOT / "research/model_results/resnet18_source_only_stain_training_v1", training)
            (training / "control/best_model.pth").write_bytes(b"not-the-selected-checkpoint")
            args = argparse.Namespace(config=str(comparison.DEFAULT_CONFIG), training_dir=str(training), device="cpu")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                comparison.freeze(args, "preflight")

    def test_crc_real_chunk_inference_disconnect_resume_and_no_reexecution(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            base = Path(temp)
            config, classes, frozen, load = self.base(base)
            root = base / "images"
            root.mkdir()
            records = []
            for i, leaf in enumerate(("colon_aca", "colon_bnt")):
                path = root / f"image_{i}.tif"
                Image.new("RGB", (40, 35), (40+i*90, 75, 120)).save(path)
                records.append({"relative_path": path.name, "mapped_leaf": leaf, "source_label": ("TUM", "NORM")[i], "sha256": sha256_file(path)})
            archive = base / "archive.zip"
            archive.write_bytes(b"mock-verified-archive")
            dataset_config = comparison.read_json(ROOT / config["crc_config"])
            dataset_config.update(chunk_size=1, batch_size=2)
            config_path = base / "crc.json"
            atomic_json(config_path, dataset_config)
            config["crc_config"] = str(config_path)
            historical = {"rows": []}
            for r in records:
                historical["rows"].append({"relative_path": r["relative_path"], "true_leaf": r["mapped_leaf"],
                    "native_predicted_leaf": r["mapped_leaf"], "native_confidence": .9})
            old_summary = comparison.read_json(ROOT / config["historical_crc_summary"])
            old_path = base / "historical/summary.json"
            atomic_json(old_path, old_summary)
            atomic_json(old_path.with_name("predictions.json"), historical)
            config["historical_crc_summary"] = str(old_path)
            output = base / "comparison"
            output.mkdir()
            args = argparse.Namespace(crc_dir=str(root), crc_archive=str(archive), device="cpu")
            patches = [patch.object(comparison, "freeze", return_value=(config, base, output, frozen)),
                       patch.object(comparison, "load_selected_model", side_effect=load),
                       patch.object(crc_module, "validate_dependencies"),
                       patch.object(crc_module, "prepare_inputs", return_value=records),
                       patch.object(crc_module, "review_records", return_value=records)]
            for p in patches:
                p.start()
                self.addCleanup(p.stop)
            real_atomic = crc_module.atomic_json
            disconnected = []
            def disconnect(path, data):
                real_atomic(path, data)
                if path.name == "chunk_manifest.json" and not disconnected:
                    disconnected.append(True)
                    raise RuntimeError("simulated saved-chunk disconnect")
            with patch.object(crc_module, "atomic_json", side_effect=disconnect):
                with self.assertRaisesRegex(RuntimeError, "simulated"):
                    comparison.crc(args)
            comparison.crc(args)
            summary = comparison.read_json(output / "summary.json")
            self.assertEqual(summary["image_count"], 2)
            self.assertFalse(summary["organ_input"])
            self.assertTrue(summary["does_not_train_or_select_a_model"])
            self.assertEqual(sum(summary["paired_native_control_vs_stain"].values()), 2)
            _, transform = build_transforms(32, "none", "imagenet")
            for arm in ("control", "stain"):
                rows = comparison.read_json(output / arm / "predictions.json")["rows"]
                model = load(base / arm / "best_model.pth", frozen["checkpoint_sha256"][arm])
                tensors = []
                for r in records:
                    with Image.open(root / r["relative_path"]) as image:
                        tensors.append(transform(image.convert("RGB")))
                with torch.inference_mode():
                    expected = model(torch.stack(tensors)).softmax(1).numpy()
                np.testing.assert_array_equal(np.array([r["probabilities"] for r in rows], dtype=np.float32), expected)
                self.assertEqual(len(rows[0]["probabilities"]), 26)
            with patch.object(comparison, "load_selected_model", side_effect=AssertionError("Must reuse completion")):
                comparison.crc(args)
            # A corrupted final artifact is rejected, not silently recomputed.
            (output / "control/predictions.json").write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                comparison.crc(args)

    def test_lung_chunk_resume_preserves_native26_and_corruption_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            classes = comparison.read_json(ROOT / "config/live_demo_resnet18_lastblock_v1.json")["class_names"]
            leaves = ["lung_aca", "lung_bnt", "lung_scc"]
            records = [ExternalRecord(image_path=output/f"{i}.jpg", relative_path=f"{i}.jpg", image_id=str(i),
                       patient_id=str(i), superclass="aca", subclass="", resolution="40x", true_leaf=leaf)
                       for i, leaf in enumerate(leaves)]
            variant = {"id": "direct_resize_224", "view_count": 1}
            def inferred(batch, *unused):
                rows = []
                for r in batch:
                    native = np.zeros(26)
                    native[classes.index("breast_malignant")] = .75
                    native[classes.index(r.true_leaf)] = .25
                    target = {leaf: float(leaf == r.true_leaf) for leaf in leaves}
                    rows.append({"relative_path": r.relative_path, "true_leaf": r.true_leaf, "patient_id": r.patient_id,
                        "variant_id": variant["id"], "native_predicted_leaf": "breast_malignant", "native_correct": False,
                        "native_confidence": .75, "restricted_predicted_leaf": r.true_leaf,
                        "probabilities_json": json.dumps(dict(zip(classes, native.tolist()))), "lung_probabilities_json": json.dumps(target)})
                return rows
            config = {"lung_chunk_size": 2, "workers": 0}
            progress = {"artifacts": {}}
            with patch.object(lung_module, "run_variant_inference", side_effect=inferred) as run:
                first = comparison.lung_chunks(records, None, None, classes, leaves, variant, "control", config, output, progress, "fixed")
                self.assertEqual(run.call_count, 2)
            with patch.object(lung_module, "run_variant_inference", side_effect=AssertionError("Must resume")):
                again = comparison.lung_chunks(records, None, None, classes, leaves, variant, "control", config, output, progress, "fixed")
            self.assertEqual(first, again)
            self.assertTrue(all(not r["native_correct"] and r["restricted_predicted_leaf"] == r["true_leaf"] for r in first))
            (output / next(iter(progress["artifacts"]))).write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                comparison.lung_chunks(records, None, None, classes, leaves, variant, "control", config, output, progress, "fixed")

    def test_pairing_rejects_different_inputs(self):
        row = {"relative_path": "one", "true_leaf": "colon_bnt", "native_predicted_leaf": "colon_bnt"}
        self.assertEqual(comparison.paired_native_rows([row], [row])["both_correct"], 1)
        with self.assertRaises(ValueError):
            comparison.paired_native_rows([row], [{**row, "relative_path": "two"}])

    def test_preflight_loads_both_frozen_models_without_forward_pass(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            config, classes, frozen, load = self.base(base)
            frozen.update(environment={"device": "cpu"}, training_environment={"device": "cuda"})
            output = base / "preflight"
            output.mkdir()
            args = argparse.Namespace(device="cpu")
            with patch.object(comparison, "freeze", return_value=(config, base, output, frozen)), \
                 patch.object(comparison, "load_selected_model", side_effect=load) as loaded, \
                 patch.object(TinyModel, "forward", side_effect=AssertionError("No preflight inference")):
                comparison.preflight(args)
            report = comparison.read_json(output / "preflight_report.json")
            self.assertEqual(loaded.call_count, 2)
            self.assertFalse(report["image_inference_started"])
            self.assertFalse(report["organ_input"])

    def test_all_four_lung_variants_complete_and_reuse_full_stage(self):
        import evaluate_external_lunghist700 as lung_base
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            base = Path(temp)
            config, classes, frozen, load = self.base(base)
            root = base / "images"
            root.mkdir()
            metadata = root / "data.csv"
            metadata.write_bytes(b"mock-inventory")
            archive = base / "archive.rar"
            archive.write_bytes(b"mock-rar")
            dataset_config = comparison.read_json(ROOT / config["external_audit_config"])
            dataset_config["dataset"].update(archive_size_bytes=archive.stat().st_size, archive_md5=lung_base.md5_file(archive))
            dataset_config["patient_cluster_bootstrap"]["replicates"] = 3
            data_config_path = base / "external.json"
            atomic_json(data_config_path, dataset_config)
            config["external_audit_config"] = str(data_config_path)
            leaves = ["lung_aca", "lung_bnt", "lung_scc"]
            records = []
            for i, leaf in enumerate(leaves):
                path = root / f"image_{i}.jpg"
                Image.new("RGB", (40, 40), "red").save(path)
                records.append(ExternalRecord(image_path=path, relative_path=path.name, image_id=str(i),
                    patient_id=f"p{i}", superclass=("aca", "nor", "scc")[i], subclass="", resolution="40x", true_leaf=leaf))
            def infer(batch, model, transform, given_classes, given_leaves, variant, *unused):
                rows = []
                for r in batch:
                    vector = {n: float(n == r.true_leaf) for n in classes}
                    target = {n: float(n == r.true_leaf) for n in leaves}
                    rows.append({"relative_path": r.relative_path, "true_leaf": r.true_leaf, "patient_id": r.patient_id,
                        "resolution": r.resolution, "differentiation": "normal", "variant_id": variant["id"],
                        "native_predicted_leaf": r.true_leaf, "native_correct": True, "native_confidence": 1.,
                        "restricted_predicted_leaf": r.true_leaf, "probabilities_json": json.dumps(vector),
                        "lung_probabilities_json": json.dumps(target)})
                return rows
            metric_rows = infer(records, None, None, classes, leaves, dataset_config["view_variants"][0])
            old_path = base / "historical.json"
            atomic_json(old_path, {"metadata_sha256": sha256_file(metadata), "variants": [
                {"variant_id": v["id"], "metrics": lung_module.evaluate_rows(metric_rows, leaves)} for v in dataset_config["view_variants"]]})
            config["historical_external_summary"] = str(old_path)
            output = base / "comparison"
            output.mkdir()
            args = argparse.Namespace(external_dir=str(root), external_archive=str(archive), device="cpu")
            with patch.object(comparison, "freeze", return_value=(config, base, output, frozen)), \
                 patch.object(comparison, "load_selected_model", side_effect=load), \
                 patch.object(lung_base, "load_inventory", return_value=(metadata, records)), \
                 patch.object(lung_module, "run_variant_inference", side_effect=infer) as forward:
                comparison.external(args)
                self.assertEqual(forward.call_count, 16)
                with patch.object(comparison, "load_selected_model", side_effect=AssertionError("Reuse complete")):
                    comparison.external(args)
            report = comparison.read_json(output / "summary.json")
            self.assertEqual(len(report["results"]["stain"]), 4)
            self.assertEqual(len(report["paired_native"]), 4)
            self.assertTrue(report["restricted_metrics_are_diagnostic_only"])

    def test_internal_all16_conditions_and_completion_reuse(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            base = Path(temp)
            config, _, frozen, _ = self.base(base)
            classes = ["colon_aca", "colon_bnt"]
            live = comparison.read_json(ROOT / config["live_config"])
            live["class_names"] = classes
            live_path = base / "live.json"
            atomic_json(live_path, live)
            config["live_config"] = str(live_path)
            rows, root = [], base / "images"
            root.mkdir()
            for i in range(4):
                row = {"relative_path": f"{i}.png", "subclass": classes[i%2], "split": "test"}
                rows.append(row)
                Image.new("RGB", (40, 35), (40+i*40, 55, 85)).save(root / row["relative_path"])
            split = base / "split.csv"
            comparison.write_csv(split, rows)
            config.update(split_manifest=str(split), split_sha256=sha256_file(split))
            audit = comparison.read_json(ROOT / config["internal_audit_config"])
            audit.update(image_count=4, images_per_leaf=2, chunk_size=2, image_size=32)
            audit_path = base / "audit.json"
            atomic_json(audit_path, audit)
            config["internal_audit_config"] = str(audit_path)
            def load(path, expected, *args):
                comparison.require_hash(path, expected)
                model = TinyModel(2)
                model.load_state_dict(torch.load(path, weights_only=True))
                return model.eval()
            for arm in config["arms"]:
                torch.manual_seed(42)
                torch.save(TinyModel(2).state_dict(), base / arm / "best_model.pth")
                frozen["checkpoint_sha256"][arm] = sha256_file(base / arm / "best_model.pth")
            _, transform = build_transforms(32, "none", "imagenet")
            model = load(base / "control/best_model.pth", frozen["checkpoint_sha256"]["control"])
            historical = base / "historical"
            historical.mkdir()
            results, clean = [], None
            truth = np.array([classes.index(r["subclass"]) for r in rows])
            for variant in audit["variants"]:
                images = []
                for row in rows:
                    with Image.open(root / row["relative_path"]) as image:
                        images.append(prepare_tensor(image.convert("RGB"), transform, variant))
                with torch.inference_mode():
                    values = model(torch.stack(images)).softmax(1).numpy()
                clean = values if clean is None else clean
                results.append(evaluate_variant(values, clean, truth, classes, {n: {"parent_group": "Lung and Colon Cancer"} for n in classes}, variant))
                for start in range(0, 4, 2):
                    path = historical / f"chunks/{variant['id']}/{start:06d}_{start+2:06d}.npz"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(path, probabilities=values[start:start+2])
            atomic_json(historical / "summary.json", {"class_names": classes, "split_sha256": config["split_sha256"], "variants": results})
            atomic_json(historical / "run_contract.json", {"test_images_content_sha256": test_image_digest(rows, root)})
            manifest = {"artifacts": [{"name": p.relative_to(historical).as_posix(), "sha256": sha256_file(p), "size_bytes": p.stat().st_size}
                                     for p in sorted(historical.rglob("*")) if p.is_file()]}
            manifest_path = base / "source_manifest.json"
            atomic_json(manifest_path, manifest)
            (historical / "hash_manifest.json").write_bytes(manifest_path.read_bytes())
            config["historical_internal_manifest"] = str(manifest_path)
            output = base / "comparison"
            output.mkdir()
            args = argparse.Namespace(data_dir=str(root), original_audit_dir=str(historical), device="cpu")
            with patch.object(comparison, "freeze", return_value=(config, base, output, frozen)), \
                 patch.object(comparison, "load_selected_model", side_effect=load):
                comparison.internal(args)
                with patch.object(comparison, "load_selected_model", side_effect=AssertionError("Reuse complete")):
                    comparison.internal(args)
            report = comparison.read_json(output / "summary.json")
            self.assertEqual(report["variant_count"], 16)
            self.assertEqual(report["new_prediction_count"], 128)
            self.assertEqual(len(report["results"]["stain"]), 16)

    def test_notebook_compiles_and_primary_stages_do_not_train(self):
        import ast
        sys.path.insert(0, str(ROOT / "scripts"))
        from build_source_only_stain_comparison_notebook import build
        with tempfile.TemporaryDirectory() as temp:
            notebook = build(Path(temp) / "comparison.ipynb")
        code = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code), 9)
        for i, source in enumerate(code):
            compile(source, f"cell{i+1}", "exec")
        self.assertIn("RUN_CRC_COMPARISON = False", code[3])
        self.assertIn("RUN_LUNG_COMPARISON = False", code[5])
        self.assertIn("RUN_INTERNAL_COMPARISON = False", code[7])
        self.assertIn("--stage', 'preflight'", code[2])
        self.assertNotIn("'--stage', 'train'", "\n".join(code))
        self.assertIn(sha256_file(ROOT / "src/compare_source_only_stain.py"), code[1])
        tree = ast.parse(code[1])
        pins = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == "PINNED" for target in node.targets))
        self.assertTrue(all("\\" not in name for name in pins), "Colab dependency paths must use forward slashes")

    def test_transient_pointer_lock_is_retried_without_changing_content(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pointer.json"
            real = comparison.frozen_atomic_json
            calls = []
            def locked_once(path, value):
                calls.append(1)
                if len(calls) == 1:
                    raise PermissionError("simulated Windows indexer lock")
                return real(path, value)
            with patch.object(comparison, "frozen_atomic_json", side_effect=locked_once):
                comparison.atomic_json(path, {"value": 42})
            self.assertEqual(len(calls), 2)
            self.assertEqual(comparison.read_json(path), {"value": 42})


if __name__ == "__main__":
    unittest.main()
