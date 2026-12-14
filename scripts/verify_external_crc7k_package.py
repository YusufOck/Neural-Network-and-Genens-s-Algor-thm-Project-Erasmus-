"""Independently verify the completed CRC external evaluation, without model inference."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path("C:/Users/mehmet/Downloads/resnet18_external_crc7k_v1_review_package.zip")
OUTPUT = ROOT / "research/model_results/resnet18_external_crc7k_v1"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def csv_rows(raw):
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def close(left, right, tolerance=1e-12):
    assert math.isfinite(float(left)) and math.isfinite(float(right))
    assert abs(float(left) - float(right)) <= tolerance, (left, right)


def metrics(truth, predicted, targets):
    precision, recall, f1, support = precision_recall_fscore_support(truth, predicted, labels=targets, zero_division=0)
    return {"support": len(truth), "accuracy": sum(t == p for t, p in zip(truth, predicted)) / len(truth),
            "macro_f1": float(f1.mean()), "balanced_accuracy": float(recall.mean()),
            "per_class": {leaf: {"support": int(support[i]),
                "true_positive": sum(t == p == leaf for t, p in zip(truth, predicted)),
                "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])}
                for i, leaf in enumerate(targets)}}


def compare_metrics(reproduced, reported):
    for key in ("support", "accuracy", "macro_f1", "balanced_accuracy"):
        close(reproduced[key], reported[key])
    assert set(reproduced["per_class"]) == set(reported["per_class"])
    for leaf, values in reproduced["per_class"].items():
        for key, value in values.items():
            close(value, reported["per_class"][leaf][key])


def main():
    raw_package = PACKAGE.read_bytes()
    config_path = ROOT / "config/external_crc7k_v1.json"
    config = json.loads(config_path.read_bytes())
    live = json.loads((ROOT / config["live_config"]).read_bytes())
    classes, targets = live["class_names"], config["target_leaves"]
    eligible = csv_rows((ROOT / config["eligible_manifest"]).read_bytes())
    expected = {row["relative_path"]: row for row in eligible}
    checkpoint = ROOT / "artifacts/external_crc7k_review_progress.json"
    save(checkpoint, {"stage": "package_integrity", "package_sha256": sha(raw_package)})
    with zipfile.ZipFile(io.BytesIO(raw_package)) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names))
        review_manifest = json.loads(archive.read("review_artifact_hashes.json"))
        assert set(review_manifest) | {"review_artifact_hashes.json"} == set(names)
        for name, item in review_manifest.items():
            content = archive.read(name)
            assert len(content) == item["bytes"] and sha(content) == item["sha256"], name
        manifest = json.loads(archive.read("hash_manifest.json"))
        for name, item in manifest.items():
            content = archive.read(name)
            assert len(content) == item["bytes"] and sha(content) == item["sha256"], name
        for key in ("eligible_manifest", "source_inventory", "review_manifest"):
            path = ROOT / config[key]
            assert archive.read("provenance/" + path.name) == path.read_bytes()
        assert archive.read("provenance/frozen_config.json") == config_path.read_bytes()
        summary = json.loads(archive.read("summary.json"))
        preflight = json.loads(archive.read("preflight_report.json"))
        contract_bytes = archive.read("run_contract.json")
        contract = json.loads(contract_bytes)
        assert contract["config_sha256"] == sha(config_path.read_bytes()) == summary["config_sha256"]
        assert summary["contract_sha256"] == preflight["contract_sha256"] == sha(contract_bytes)
        assert contract["checkpoint_sha256"] == preflight["checkpoint_sha256"] == summary["checkpoint_sha256"] == config["checkpoint_sha256"]
        assert contract["class_names"] == summary["class_names"] == classes
        assert contract["dependencies"] == config["dependencies"]
        for relative, expected_hash in config["dependencies"].items():
            assert sha((ROOT / relative).read_bytes()) == expected_hash, relative
        assert contract["evaluator_sha256"] == sha((ROOT / "src/evaluate_external_crc7k.py").read_bytes())
        assert summary["archive_sha256"] == config["dataset"]["archive_sha256"]
        assert summary["image_count"] == preflight["image_count"] == len(eligible) == 1974
        assert summary["leaf_counts"] == preflight["leaf_counts"] == config["dataset"]["expected_leaf_counts"]
        assert summary["excluded_image_count"] == 5206
        assert summary["does_not_train_or_select_a_model"] and summary["model_state_unchanged"]
        payload = json.loads(archive.read("predictions.json"))
        rows = payload["rows"]
        assert payload["class_names"] == classes and payload["target_leaves"] == targets
        assert len(rows) == len({row["relative_path"] for row in rows}) == 1974
        assert [row["relative_path"] for row in rows] == [row["relative_path"] for row in eligible]
        probability = np.array([row["probabilities"] for row in rows], dtype=np.float64)
        restricted = np.array([row["restricted_probabilities"] for row in rows], dtype=np.float64)
        assert probability.shape == (1974, 26) and restricted.shape == (1974, 2)
        for matrix in (probability, restricted):
            assert np.isfinite(matrix).all() and (matrix >= 0).all() and (matrix <= 1).all()
            assert np.allclose(matrix.sum(axis=1), 1, atol=1e-6, rtol=0)
        target_probability = probability[:, [classes.index(leaf) for leaf in targets]]
        stable = target_probability.sum(axis=1) > 1e-12
        normalized = target_probability[stable] / target_probability[stable].sum(axis=1, keepdims=True)
        assert np.allclose(normalized, restricted[stable], atol=1e-5, rtol=1e-5)
        for i, row in enumerate(rows):
            record = expected[row["relative_path"]]
            assert row["image_sha256"] == record["sha256"] and row["source_label"] == record["source_label"]
            assert row["true_leaf"] == record["mapped_leaf"]
            assert row["native_predicted_leaf"] == classes[int(probability[i].argmax())]
            assert row["restricted_predicted_leaf"] == targets[int(restricted[i].argmax())]
            assert row["native_correct"] == (row["true_leaf"] == row["native_predicted_leaf"])
            close(row["native_confidence"], probability[i].max())
        registry = json.loads(archive.read("chunk_manifest.json"))
        assert registry["contract_sha256"] == sha(contract_bytes)
        chunk_rows = []
        assert len(registry["chunks"]) == 8
        for name, item in sorted(registry["chunks"].items()):
            chunk_bytes = archive.read(name)
            assert sha(chunk_bytes) == item["sha256"]
            chunk = json.loads(chunk_bytes)
            assert chunk["contract_sha256"] == sha(contract_bytes)
            assert len(chunk["rows"]) == item["row_count"]
            chunk_rows.extend(chunk["rows"])
        assert chunk_rows == rows
        csv_predictions = csv_rows(archive.read("predictions.csv"))
        assert len(csv_predictions) == len(rows)
        for csv_row, row in zip(csv_predictions, rows):
            assert set(csv_row) == set(row)
            for key, value in row.items():
                if isinstance(value, list):
                    assert json.loads(csv_row[key]) == value
                elif isinstance(value, float):
                    close(float(csv_row[key]), value)
                else:
                    assert csv_row[key] == str(value)
        save(checkpoint, {"stage": "predictions_verified", "rows": len(rows), "chunks": 8})
        truth = [row["true_leaf"] for row in rows]
        native = [row["native_predicted_leaf"] for row in rows]
        conditional = [row["restricted_predicted_leaf"] for row in rows]
        for field, predictions in (("native_26_way_metrics", native), ("restricted_colon_2_way_metrics", conditional),
                                    ("majority_class_baseline", ["colon_aca"] * len(rows))):
            compare_metrics(metrics(truth, predictions, targets), summary[field])
        for filename, labels, predictions in (("native_26way_confusion_counts.csv", classes, native),
                                              ("restricted_colon_2way_confusion_counts.csv", targets, conditional)):
            matrix_rows = csv_rows(archive.read(filename))
            assert len(matrix_rows) == 2
            for matrix_row, target in zip(matrix_rows, targets):
                assert matrix_row["true_leaf"] == target
                for label in labels:
                    assert int(matrix_row[label]) == sum(t == target and p == label for t, p in zip(truth, predictions))
        outside = sum(leaf not in targets for leaf in native)
        assert outside == summary["native_predictions_outside_colon_leaves"] == 1566
        samples = csv_rows((ROOT / config["review_manifest"]).read_bytes())
        sample_paths = [row["external_path"] for row in samples]
        assert summary["seeded_review_paths"] == sample_paths
        panels = csv_rows(archive.read("review_panel_index.csv"))
        assert len(panels) == 8 and [row["relative_path"] for row in panels] == sample_paths
        by_path = {row["relative_path"]: row for row in rows}
        reproduced_panel_images = 0
        for panel in panels:
            row = by_path[panel["relative_path"]]
            assert panel["native_predicted_leaf"] == row["native_predicted_leaf"]
            assert panel["true_leaf"] == row["true_leaf"] and panel["native_correct"] == str(row["native_correct"])
            assert panel["panel"] in manifest
            original = ROOT / "artifacts/external_crc7k/eligible_images" / row["relative_path"]
            if original.is_file():
                assert sha(original.read_bytes()) == row["image_sha256"]
                with Image.open(original) as image, Image.open(io.BytesIO(archive.read(panel["panel"]))) as rendered:
                    recovered = rendered.crop((20, 45, 468, 493)).resize((224, 224), Image.Resampling.NEAREST)
                    assert recovered.convert("RGB").tobytes() == image.convert("RGB").tobytes()
                reproduced_panel_images += 1
        OUTPUT.mkdir(parents=True, exist_ok=True)
        for name in names:
            path = OUTPUT / name
            path.resolve().relative_to(OUTPUT.resolve())
            content = archive.read(name)
            if path.exists() and path.read_bytes() != content:
                raise ValueError(f"Existing imported evidence differs: {path}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    result = {"status": "crc7k_review_package_verified", "package_sha256": sha(raw_package),
        "package_member_count": len(names), "review_manifest_entries_verified": len(review_manifest),
        "internal_artifact_entries_verified": len(manifest), "prediction_count": len(rows),
        "native_probability_vectors_verified": 1974, "conditional_probability_vectors_verified": 1974,
        "conditional_vectors_rederived_from_native_probabilities": int(stable.sum()),
        "eight_saved_chunks_match_full_predictions": True, "csv_json_and_confusion_counts_verified": True,
        "primary_conditional_and_majority_metrics_reproduced": True, "review_selection_manifest_verified": True,
        "review_panel_source_pixels_verified_against_local_audited_images": reproduced_panel_images,
        "native_prediction_counts": dict(Counter(native)),
        "by_true_leaf_native_predictions": {leaf: dict(Counter(p for t, p in zip(truth, native) if t == leaf)) for leaf in targets},
        "native_correct": sum(t == p for t, p in zip(truth, native)),
        "conditional_correct": sum(t == p for t, p in zip(truth, conditional)),
        "outside_colon_count": outside,
        "both_correct": sum(t == p == c for t, p, c in zip(truth, native, conditional)),
        "conditional_only_correct": sum(t != p and t == c for t, p, c in zip(truth, native, conditional)),
        "native_only_correct": sum(t == p and t != c for t, p, c in zip(truth, native, conditional)),
        "both_wrong": sum(t != p and t != c for t, p, c in zip(truth, native, conditional)),
        "raw_model_weights_or_source_images_reinferred_locally": False,
        "model_state_unchanged_is_runtime_report_with_pinned_evaluator_not_local_model_reexecution": True}
    save(OUTPUT / "verification_summary.json", result)
    save(checkpoint, {"stage": "verification_complete", "package_sha256": result["package_sha256"], "output": str(OUTPUT)})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
