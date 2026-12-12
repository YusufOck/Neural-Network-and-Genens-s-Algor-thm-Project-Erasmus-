"""Independently verify the returned audit without loading or running the model."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path("C:/Users/mehmet/Downloads/resnet18_internal_robustness_v1_review_package.zip")
ORIGINAL = Path("C:/Users/mehmet/Downloads/resnet18_lastblock_finetune_v1_review_package.zip")
OUTPUT = ROOT / "research/model_results/resnet18_internal_robustness_v1"
CHECKPOINT = ROOT / "artifacts/internal_robustness_v1_review_checkpoint.json"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_csv(data: bytes) -> list[dict]:
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def check_metrics(truth, predicted, names, expected) -> None:
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=names, zero_division=0)
    values = {"accuracy": accuracy_score(truth, predicted), "macro_f1": f1.mean(),
              "balanced_accuracy": balanced_accuracy_score(truth, predicted)}
    for metric, value in values.items():
        assert abs(float(value) - expected[metric]) < 1e-12, (metric, value, expected[metric])
    for i, leaf in enumerate(names):
        for key, value in (("precision", precision[i]), ("recall", recall[i]), ("f1", f1[i]), ("support", support[i])):
            assert abs(float(value) - expected["per_class"][leaf][key]) < 1e-12, (leaf, key)


def main() -> None:
    package_hash = sha(PACKAGE.read_bytes())
    config = json.loads((ROOT / "config/internal_robustness_resnet18_v1.json").read_text())
    live = json.loads((ROOT / config["live_config"]).read_text())
    taxonomy = json.loads((ROOT / live["taxonomy"]).read_text())["labels"]
    classes = live["class_names"]
    split = read_csv((ROOT / config["split_manifest"]).read_bytes())
    test = sorted([row for row in split if row["split"] == "test"], key=lambda row: row["relative_path"])
    paths = [row["relative_path"] for row in test]
    truth = [row["subclass"] for row in test]
    parent_truth = [taxonomy[leaf]["parent_group"] for leaf in truth]
    with zipfile.ZipFile(ORIGINAL) as original:
        name = next(name for name in original.namelist() if name.split("/")[-1] == "test_predictions.csv")
        raw_reference = original.read(name)
    assert sha(raw_reference) == config["reference_predictions_sha256"]
    reference = {row["relative_path"]: row for row in read_csv(raw_reference)}
    assert set(reference) == set(paths) and len(reference) == len(paths) == 19500
    checks = {"package_sha256": package_hash, "status": "integrity_check_in_progress"}
    save(CHECKPOINT, checks)
    with zipfile.ZipFile(PACKAGE) as archive:
        manifest = json.loads(archive.read("hash_manifest.json"))
        names = archive.namelist()
        assert len(names) == len(set(names))
        assert set(names) == {item["name"] for item in manifest["artifacts"]} | {"hash_manifest.json"}
        assert len(manifest["artifacts"]) == len({item["name"] for item in manifest["artifacts"]})
        for item in manifest["artifacts"]:
            data = archive.read(item["name"])
            assert len(data) == item["size_bytes"] and sha(data) == item["sha256"], item["name"]
        checks.update(status="integrity_verified_metrics_pending", artifact_count=len(manifest["artifacts"]))
        save(CHECKPOINT, checks)
        summary = json.loads(archive.read("summary.json"))
        contract = json.loads(archive.read("run_contract.json"))
        assert summary["status"] == "resnet18_internal_robustness_v1_complete"
        assert summary["total_prediction_count"] == 312000 and summary["variant_count"] == 16
        assert len(summary["variants"]) == len(config["variants"]) == 16
        assert summary["class_names"] == classes
        assert contract["config_sha256"] == sha((ROOT / "config/internal_robustness_resnet18_v1.json").read_bytes())
        assert contract["checkpoint_sha256"] == summary["checkpoint_sha256"] == config["checkpoint_sha256"]
        assert contract["split_sha256"] == summary["split_sha256"] == config["split_sha256"]
        for name, digest in contract["dependencies"].items():
            assert sha((ROOT / name).read_bytes()) == digest, name
        clean_prediction = None
        clean_probabilities = None
        computed_rows = []
        for variant, result in zip(config["variants"], summary["variants"]):
            variant_id = variant["id"]
            assert result["variant_id"] == variant_id
            assert all(result[key] == variant[key] for key in ("axis", "severity", "value"))
            assert json.loads(archive.read(f"variants/{variant_id}/metrics.json")) == result
            rows = read_csv(archive.read(f"variants/{variant_id}/predictions.csv"))
            assert [row["relative_path"] for row in rows] == paths
            assert [row["true_leaf"] for row in rows] == truth
            prediction = [row["predicted_leaf"] for row in rows]
            matrices = []
            for start in range(0, 19500, config["chunk_size"]):
                stop = min(start + config["chunk_size"], 19500)
                name = f"chunks/{variant_id}/{start:06d}_{stop:06d}.npz"
                with np.load(io.BytesIO(archive.read(name)), allow_pickle=False) as shard:
                    probabilities = shard["probabilities"].copy()
                assert probabilities.shape == (stop - start, 26)
                assert np.isfinite(probabilities).all() and (probabilities >= 0).all() and (probabilities <= 1).all()
                assert np.allclose(probabilities.sum(axis=1), 1, atol=1e-5, rtol=0)
                matrices.append(probabilities)
            values = np.concatenate(matrices)
            assert [classes[i] for i in values.argmax(axis=1)] == prediction
            assert np.max(np.abs(values.max(axis=1).astype(float) - np.array([float(row["confidence"]) for row in rows]))) < 1e-12
            assert [row["leaf_correct"] == "True" for row in rows] == [a == b for a, b in zip(truth, prediction)]
            parents = [taxonomy[leaf]["parent_group"] for leaf in prediction]
            assert [row["predicted_parent"] for row in rows] == parents
            assert [row["true_parent"] for row in rows] == parent_truth
            check_metrics(truth, prediction, classes, result["leaf"])
            check_metrics(parent_truth, parents, result["parent_class_names"], result["parent"])
            assert confusion_matrix(truth, prediction, labels=classes).tolist() == result["leaf_confusion_matrix"]
            assert confusion_matrix(parent_truth, parents, labels=result["parent_class_names"]).tolist() == result["parent_confusion_matrix"]
            if variant_id == "clean":
                clean_prediction, clean_probabilities = prediction, values
            clean_correct = np.array([a == b for a, b in zip(truth, clean_prediction)])
            correct = np.array([a == b for a, b in zip(truth, prediction)])
            paired = {"both_correct": int((clean_correct & correct).sum()),
                      "clean_only_correct": int((clean_correct & ~correct).sum()),
                      "corrupted_only_correct": int((~clean_correct & correct).sum()),
                      "both_wrong": int((~clean_correct & ~correct).sum()),
                      "prediction_changed": sum(a != b for a, b in zip(clean_prediction, prediction))}
            assert paired == result["paired_with_clean"]
            for key, value in result["change_from_clean"].items():
                assert abs(value - (result["leaf"][key] - summary["variants"][0]["leaf"][key])) < 1e-12
            for i, leaf in enumerate(classes):
                assert result["leaf"]["per_class"][leaf]["support"] == 750
            computed_rows.append({"variant": variant_id, "accuracy": result["leaf"]["accuracy"],
                                  "macro_f1": result["leaf"]["macro_f1"],
                                  "parent_accuracy": result["parent"]["accuracy"],
                                  "weakest_leaf": min(classes, key=lambda leaf: result["leaf"]["per_class"][leaf]["recall"]),
                                  "minimum_recall": min(result["leaf"]["per_class"][leaf]["recall"] for leaf in classes)})
            checks.update(status="metric_verification_in_progress", verified_variants=len(computed_rows))
            save(CHECKPOINT, checks)
        mismatches = sum(clean_prediction[i] != reference[path]["predicted_leaf"] for i, path in enumerate(paths))
        confidence_difference = max(abs(float(clean_probabilities[i].max()) - float(reference[path]["confidence"])) for i, path in enumerate(paths))
        assert mismatches == 0 and confidence_difference <= 1e-4
        assert confidence_difference == summary["clean_reproduction_gate"]["max_confidence_abs_difference"]
        selection = json.loads(archive.read("review_selection.json"))
        selected = [min((path for path, leaf in zip(paths, truth) if leaf == target),
                        key=lambda path: hashlib.sha256(f"42|{path}".encode()).hexdigest()) for target in classes]
        assert selection["relative_paths"] == selected
        review_rows = read_csv(archive.read("review_index.csv"))
        assert len(review_rows) == len({row["panel"] for row in review_rows}) == 130
        assert set(row["relative_path"] for row in review_rows) == set(selected)
        flat = read_csv(archive.read("variant_metrics.csv"))
        assert len(flat) == 16
        for row, result in zip(flat, summary["variants"]):
            assert row["variant_id"] == result["variant_id"]
            for metric in ("accuracy", "macro_f1", "balanced_accuracy"):
                assert abs(float(row["leaf_" + metric]) - result["leaf"][metric]) < 1e-12
        # Publish compact, byte-identical evidence; raw probability/CSV data remain in the review ZIP.
        for name in names:
            if name.startswith("chunks/") or name.endswith("/predictions.csv") or name in ("hash_manifest.json", "progress.json"):
                continue
            target = (OUTPUT / name).resolve()
            assert target.is_relative_to(OUTPUT.resolve())
            data = archive.read(name)
            if target.exists():
                assert target.read_bytes() == data, f"Existing evidence differs: {name}"
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
        (OUTPUT / "source_hash_manifest.json").write_bytes(archive.read("hash_manifest.json"))
    checks.update(status="full_scope_numeric_verification_complete_visual_review_pending",
                  prediction_rows_verified=312000, probability_vectors_verified=312000,
                  variants_verified=16, image_count_per_variant=19500, clean_leaf_mismatches=mismatches,
                  clean_max_confidence_difference=confidence_difference,
                  review_selection_reproduced=True, review_panels=130, variants=computed_rows)
    save(CHECKPOINT, checks)
    save(OUTPUT / "verification_summary.json", checks)
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
