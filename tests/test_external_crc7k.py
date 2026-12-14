from __future__ import annotations

import copy
import argparse
import csv
import hashlib
import io
import json
import sys
import tempfile
import unittest
import zipfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_external_crc7k as audit
from build_external_crc7k_notebook import build


CLASSES = ["colon_aca", "colon_bnt", "breast_malignant"]


def transform(image):
    return torch.from_numpy(np.asarray(image, dtype=np.float32).copy().transpose(2, 0, 1)) / 255


class TinyModel(torch.nn.Module):
    def __init__(self, fail_on_call=None):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))
        self.calls = 0
        self.fail_on_call = fail_on_call

    def forward(self, inputs):
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise RuntimeError("simulated runtime disconnect")
        # All native predictions intentionally fall outside the two eligible leaves.
        return torch.tensor([-2.0, -3.0, 5.0]).repeat(len(inputs), 1) * self.scale


class CRC7KTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.records = []
        for i in range(5):
            label = "TUM" if i < 2 else "NORM"
            leaf = "colon_aca" if label == "TUM" else "colon_bnt"
            relative = f"CRC-VAL-HE-7K/{label}/{label}-{i}.tif"
            path = self.root / "images" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (224, 224), (100 + i, 80, 120)).save(path)
            self.records.append({"relative_path": relative, "source_label": label,
                                 "mapped_leaf": leaf, "sha256": audit.sha(path)})
        self.config = {"target_leaves": CLASSES[:2], "chunk_size": 2, "batch_size": 2,
                       "label_mapping": {"TUM": "colon_aca", "NORM": "colon_bnt"},
                       "dataset": {"source_image_count": 5, "source_label_counts": {"TUM": 2, "NORM": 3},
                                   "eligible_image_count": 5, "expected_leaf_counts": {"colon_aca": 2, "colon_bnt": 3}}}

    def tearDown(self):
        self.temporary.cleanup()

    def infer(self, output, model=None, contract="frozen"):
        return audit.inference_chunks(model or TinyModel(), transform, CLASSES, self.records,
                                      self.root / "images", output, self.config, 0, contract)

    def test_outside_predictions_count_as_errors_without_removing_inputs(self):
        model = TinyModel().eval()
        before = audit.state_digest(model)
        rows = self.infer(self.root / "output", model)
        self.assertEqual(len(rows), 5)
        metric = audit.targeted_metrics([r["true_leaf"] for r in rows],
                                       [r["native_predicted_leaf"] for r in rows], CLASSES[:2])
        self.assertEqual(metric["accuracy"], 0)
        self.assertEqual(metric["macro_f1"], 0)
        self.assertTrue(all(not row["native_correct"] for row in rows))
        self.assertEqual(before, audit.state_digest(model))

    def test_disconnect_resume_skips_saved_chunk_and_matches_uninterrupted_run(self):
        output = self.root / "resume"
        with self.assertRaisesRegex(RuntimeError, "disconnect"):
            self.infer(output, TinyModel(fail_on_call=2))
        registry = audit.read_json(output / "chunk_manifest.json")
        self.assertEqual(len(registry["chunks"]), 1)
        first_path = output / next(iter(registry["chunks"]))
        first_bytes = first_path.read_bytes()
        resumed_model = TinyModel()
        resumed = self.infer(output, resumed_model)
        fresh = self.infer(self.root / "fresh")
        self.assertEqual(resumed, fresh)
        self.assertEqual(resumed_model.calls, 2)
        self.assertEqual(first_path.read_bytes(), first_bytes)

    def test_corrupted_completed_chunk_stops_before_new_forward(self):
        output = self.root / "corruption"
        self.infer(output)
        registry = audit.read_json(output / "chunk_manifest.json")
        path = output / next(iter(registry["chunks"]))
        path.write_text("{}", encoding="utf-8")
        model = TinyModel()
        with self.assertRaisesRegex(ValueError, "integrity"):
            self.infer(output, model)
        self.assertEqual(model.calls, 0)
        self.assertEqual(path.read_text(encoding="utf-8"), "{}")

    def test_different_contract_cannot_reuse_chunks(self):
        output = self.root / "contract"
        self.infer(output)
        model = TinyModel()
        with self.assertRaisesRegex(ValueError, "different run contract"):
            self.infer(output, model, contract="changed")
        self.assertEqual(model.calls, 0)

    def test_eligibility_rejects_missing_unknown_or_relabelled_images(self):
        audit.validate_eligible(self.records, self.records, self.config)
        with self.assertRaises(ValueError):
            audit.validate_eligible(self.records[:-1], self.records, self.config)
        wrong = copy.deepcopy(self.records)
        wrong[0]["mapped_leaf"] = "colon_bnt"
        with self.assertRaises(ValueError):
            audit.validate_eligible(wrong, self.records, self.config)
        unknown = copy.deepcopy(self.records)
        unknown[0]["source_label"] = "STR"
        with self.assertRaises(ValueError):
            audit.validate_eligible(unknown, self.records, self.config)

    def test_prepare_extracts_only_eligible_and_preserves_a_tampered_existing_file(self):
        excluded = {"relative_path": "CRC-VAL-HE-7K/STR/STR-1.tif", "source_label": "STR", "mapped_leaf": "", "sha256": "unused"}
        source = self.records + [excluded]
        config = copy.deepcopy(self.config)
        config.update(source_inventory="source.csv", eligible_manifest="eligible.csv")
        config["dataset"].update(source_image_count=6, source_label_counts={"NORM": 3, "TUM": 2, "STR": 1})
        audit.write_csv(self.root / "source.csv", source)
        audit.write_csv(self.root / "eligible.csv", self.records)
        archive_path = self.root / "test.zip"
        with zipfile.ZipFile(archive_path, "w") as archive:
            for record in self.records:
                archive.write(self.root / "images" / record["relative_path"], record["relative_path"])
            archive.writestr(excluded["relative_path"], b"not opened because this is an excluded class")
        config["dataset"].update(archive_size_bytes=archive_path.stat().st_size, archive_sha256=audit.sha(archive_path))
        extracted = self.root / "extract"
        with patch.object(audit, "ROOT", self.root), patch.object(audit, "download"):
            prepared = audit.prepare_inputs(config, archive_path, extracted)
            self.assertEqual(len(prepared), 5)
            self.assertFalse((extracted / excluded["relative_path"]).exists())
            path = extracted / self.records[0]["relative_path"]
            path.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                audit.prepare_inputs(config, archive_path, extracted)
            self.assertEqual(path.read_bytes(), b"corrupt")

    def test_actual_frozen_manifest_and_dependencies(self):
        config = audit.read_json(audit.DEFAULT_CONFIG)
        audit.validate_dependencies(config)
        source = audit.read_csv(ROOT / config["source_inventory"])
        records = audit.read_csv(ROOT / config["eligible_manifest"])
        audit.validate_eligible(records, source, config)
        self.assertEqual(len(records), 1974)
        self.assertEqual(len(audit.review_records(config, records)), 8)

    def test_notebook_cells_compile_and_pin_current_evaluator(self):
        notebook_path = build(self.root / "test.ipynb")
        notebook = audit.read_json(notebook_path)
        code = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
        self.assertEqual(len(code), 5)
        for index, cell in enumerate(code):
            compile(cell, f"cell{index + 1}", "exec")
        self.assertIn(audit.sha(ROOT / "src/evaluate_external_crc7k.py"), code[1])
        self.assertIn("AUTHORIZE_EXTERNAL_CRC7K = False", code[3])
        self.assertNotIn("Multi Cancer.zip", "\n".join(code))
        self.assertIn("review_artifact_hashes.json", code[4])

    def test_finalization_resume_and_completed_run_do_not_repeat_forward(self):
        # Entirely synthetic data/model in a temporary directory, never real CRC inference.
        config = audit.read_json(audit.DEFAULT_CONFIG)
        checkpoint = self.root / "fake_checkpoint.bin"
        checkpoint.write_bytes(b"synthetic model only")
        config["checkpoint_sha256"] = audit.sha(checkpoint)
        config.update(chunk_size=2, batch_size=2)
        config_path = self.root / "config.json"
        audit.atomic_json(config_path, config)
        output = self.root / "integration"
        args = argparse.Namespace(config=config_path, archive=self.root / "not_used.zip",
            dataset_dir=self.root / "images", stage="evaluate", checkpoint=checkpoint,
            device="cpu", output_dir=output, confirm="FROZEN_CRC7K_1974", workers=0)
        model = TinyModel().eval()
        runtime = (model, transform, CLASSES, {}, {"checkpoint_sha256": audit.sha(checkpoint)})
        with patch.object(audit, "validate_dependencies"), patch.object(audit, "prepare_inputs", return_value=self.records), \
             patch.object(audit, "review_records", return_value=self.records[:2]), patch.object(audit, "load_runtime", return_value=runtime):
            audit.main(args)
            summary = audit.read_json(output / "summary.json")
            self.assertEqual(summary["native_26_way_metrics"]["support"], 5)
            self.assertEqual(summary["native_26_way_metrics"]["accuracy"], 0)
            self.assertEqual(summary["native_predictions_outside_colon_leaves"], 5)
            self.assertTrue((output / "review_panels/sample_01.png").is_file())
            audit.verify_artifacts(output)
            model.calls = 0
            model.fail_on_call = 1
            audit.main(args)
            self.assertEqual(model.calls, 0)
            # Simulate interruption after summary/rendering but before the final manifest.
            (output / "hash_manifest.json").unlink()
            audit.main(args)
            self.assertEqual(model.calls, 0)
            audit.verify_artifacts(output)


if __name__ == "__main__":
    unittest.main()
