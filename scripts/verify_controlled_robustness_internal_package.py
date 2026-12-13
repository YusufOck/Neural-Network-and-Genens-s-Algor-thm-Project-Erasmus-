"""Independent numerical audit of the completed matched internal comparison."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path("C:/Users/mehmet/Downloads/resnet18_controlled_robustness_internal_v1_review_package.zip")
HISTORICAL = Path("C:/Users/mehmet/Downloads/resnet18_internal_robustness_v1_review_package.zip")
OUTPUT = ROOT / "research/model_results/resnet18_controlled_robustness_internal_v1"
CHECKPOINT = ROOT / "artifacts/controlled_robustness_internal_review_checkpoint.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_csv(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def close(a, b):
    assert np.isfinite(float(a)) and np.isfinite(float(b))
    assert abs(float(a) - float(b)) < 1e-12, (a, b)


def verify_metrics(truth, predicted, names, expected):
    precision, recall, f1, support = precision_recall_fscore_support(truth, predicted, labels=names, zero_division=0)
    close(accuracy_score(truth, predicted), expected["accuracy"])
    close(balanced_accuracy_score(truth, predicted), expected["balanced_accuracy"])
    close(f1.mean(), expected["macro_f1"])
    assert set(expected["per_class"]) == set(names)
    for i, leaf in enumerate(names):
        for key, value in (("precision", precision[i]), ("recall", recall[i]), ("f1", f1[i]), ("support", support[i])):
            close(value, expected["per_class"][leaf][key])


def pairs(first, second, truth):
    a, b = first.argmax(axis=1) == truth, second.argmax(axis=1) == truth
    return {"both_correct": int((a & b).sum()), "first_only_correct": int((a & ~b).sum()),
            "second_only_correct": int((~a & b).sum()), "both_wrong": int((~a & ~b).sum())}


def main():
    config_path = ROOT / "config/robustness_training_resnet18_v1.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    audit_path = ROOT / config["internal_audit_config"]
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    live = json.loads((ROOT / config["live_config"]).read_text(encoding="utf-8"))
    classes = live["class_names"]
    taxonomy = json.loads((ROOT / live["taxonomy"]).read_text(encoding="utf-8"))["labels"]
    training_dir = ROOT / "research/model_results/resnet18_controlled_robustness_training_v1"
    training = json.loads((training_dir / "training_summary.json").read_text(encoding="utf-8"))
    with (ROOT / config["split_manifest"]).open(encoding="utf-8-sig", newline="") as handle:
        test = sorted([row for row in csv.DictReader(handle) if row["split"] == "test"], key=lambda row: row["relative_path"])
    paths = [row["relative_path"] for row in test]
    truth = [row["subclass"] for row in test]
    truth_indices = np.array([classes.index(leaf) for leaf in truth])
    parent_truth = [taxonomy[leaf]["parent_group"] for leaf in truth]
    assert len(set(paths)) == len(paths) == 19500
    assert Counter(truth) == Counter({leaf: 750 for leaf in classes})
    check = {"status": "integrity_verification_in_progress", "package_sha256": sha(PACKAGE.read_bytes())}
    save(CHECKPOINT, check)
    with zipfile.ZipFile(PACKAGE) as archive, zipfile.ZipFile(HISTORICAL) as old:
        names = archive.namelist()
        assert len(names) == len(set(names))
        outer = json.loads(archive.read("review_artifact_hashes.json"))
        inner = json.loads(archive.read("hash_manifest.json"))
        assert set(names) == {row["name"] for row in outer["artifacts"]} | {"review_artifact_hashes.json"}
        assert set(names) == {row["name"] for row in inner["artifacts"]} | {"hash_manifest.json", "review_artifact_hashes.json"}
        for manifest in (outer, inner):
            assert len(manifest["artifacts"]) == len({row["name"] for row in manifest["artifacts"]})
            for item in manifest["artifacts"]:
                raw = archive.read(item["name"])
                assert len(raw) == item["size_bytes"] and sha(raw) == item["sha256"], item["name"]
        summary = json.loads(archive.read("summary.json"))
        contract_bytes = archive.read("run_contract.json")
        contract = json.loads(contract_bytes)
        assert summary["status"] == "controlled_robustness_internal_comparison_complete"
        assert (summary["image_count"], summary["variant_count"], summary["new_prediction_count"]) == (19500, 16, 624000)
        assert summary["report_all_variants"] is True
        assert contract["config_sha256"] == sha(config_path.read_bytes())
        assert contract["comparison_code_sha256"] == sha((ROOT / "src/compare_controlled_robustness.py").read_bytes())
        assert contract["audit_config_sha256"] == sha(audit_path.read_bytes())
        assert contract["training_summary_sha256"] == sha((training_dir / "training_summary.json").read_bytes())
        assert contract["environment"] == json.loads((training_dir / "training_contract.json").read_text())["environment"]
        for relative, expected in contract["comparison_dependencies"].items():
            assert sha((ROOT / relative).read_bytes()) == expected
        expected_checkpoints = {arm: training["arms"][arm]["checkpoint_sha256"] for arm in ("control", "robust")}
        assert summary["checkpoints"] == contract["checkpoint_sha256"] == expected_checkpoints
        old_manifest_bytes = old.read("hash_manifest.json")
        assert sha(old_manifest_bytes) == contract["historical_manifest_sha256"]
        old_manifest = {row["name"]: row for row in json.loads(old_manifest_bytes)["artifacts"]}
        old_summary = json.loads(old.read("summary.json"))
        assert summary["results"]["historical"] == old_summary["variants"]
        assert contract["test_images_content_sha256"] == json.loads(old.read("run_contract.json"))["test_images_content_sha256"]
        assert set(summary["results"]) == {"historical", "control", "robust"}
        values_by_arm = {arm: {} for arm in summary["results"]}
        compact = []
        max_mean_confidence_difference = 0.0
        for arm in ("historical", "control", "robust"):
            results = summary["results"][arm]
            assert len(results) == 16
            progress = None if arm == "historical" else json.loads(archive.read(f"{arm}/progress.json"))
            if progress is not None:
                assert progress["run_contract_sha256"] == sha(contract_bytes) and progress["arm"] == arm
                assert len(progress["artifacts"]) == 208
            source = old if arm == "historical" else archive
            prefix = "" if arm == "historical" else arm + "/"
            for variant, result in zip(audit["variants"], results):
                variant_id = variant["id"]
                assert all(result[key] == variant[key] for key in ("axis", "severity", "value"))
                assert result["variant_id"] == variant_id
                chunks = []
                for start in range(0, 19500, 1500):
                    stop = min(start + 1500, 19500)
                    name = f"chunks/{variant_id}/{start:06d}_{stop:06d}.npz"
                    raw = source.read(prefix + name)
                    entry = old_manifest[name] if arm == "historical" else progress["artifacts"][name]
                    assert sha(raw) == entry["sha256"] and len(raw) == entry["size_bytes"]
                    with np.load(io.BytesIO(raw), allow_pickle=False) as shard:
                        probabilities = shard["probabilities"].copy()
                    assert probabilities.shape == (stop - start, 26)
                    assert np.isfinite(probabilities).all() and (probabilities >= 0).all() and (probabilities <= 1).all()
                    assert np.allclose(probabilities.sum(axis=1), 1, atol=1e-5, rtol=0)
                    chunks.append(probabilities)
                values = np.concatenate(chunks)
                values_by_arm[arm][variant_id] = values
                prediction = [classes[i] for i in values.argmax(axis=1)]
                if arm != "historical":
                    rows = read_csv(source.read(f"{prefix}variants/{variant_id}/predictions.csv"))
                    assert [row["relative_path"] for row in rows] == paths
                    assert [row["true_leaf"] for row in rows] == truth
                    assert [row["predicted_leaf"] for row in rows] == prediction
                    assert np.max(np.abs(values.max(axis=1).astype(float) - np.array([float(row["confidence"]) for row in rows]))) < 1e-12
                    assert json.loads(source.read(f"{prefix}variants/{variant_id}/metrics.json")) == result
                verify_metrics(truth, prediction, classes, result["leaf"])
                parent_prediction = [taxonomy[leaf]["parent_group"] for leaf in prediction]
                verify_metrics(parent_truth, parent_prediction, result["parent_class_names"], result["parent"])
                assert confusion_matrix(truth, prediction, labels=classes).tolist() == result["leaf_confusion_matrix"]
                assert confusion_matrix(parent_truth, parent_prediction, labels=result["parent_class_names"]).tolist() == result["parent_confusion_matrix"]
                # NumPy versions may reduce float32 arrays in a different order (a few ULPs).
                confidence_difference = abs(result["mean_confidence"] - float(values.max(axis=1).mean(dtype=np.float64)))
                assert confidence_difference < 1e-6
                max_mean_confidence_difference = max(max_mean_confidence_difference, confidence_difference)
                clean = values_by_arm[arm]["clean"].argmax(axis=1) == truth_indices
                correct = values.argmax(axis=1) == truth_indices
                within = {"both_correct": int((clean & correct).sum()), "clean_only_correct": int((clean & ~correct).sum()),
                          "corrupted_only_correct": int((~clean & correct).sum()), "both_wrong": int((~clean & ~correct).sum()),
                          "prediction_changed": int((values.argmax(axis=1) != values_by_arm[arm]["clean"].argmax(axis=1)).sum())}
                assert within == result["paired_with_clean"]
                compact.append({"model": arm, "variant": variant_id, "accuracy": result["leaf"]["accuracy"],
                                "macro_f1": result["leaf"]["macro_f1"], "parent_accuracy": result["parent"]["accuracy"],
                                "mcl_recall": result["leaf"]["per_class"]["lymph_mcl"]["recall"]})
                check.update(status="metric_verification_in_progress", verified_model_variants=len(compact))
                save(CHECKPOINT, check)
        for variant in audit["variants"]:
            key = variant["id"]
            expected = {"control_vs_robust": pairs(values_by_arm["control"][key], values_by_arm["robust"][key], truth_indices),
                        "historical_vs_robust": pairs(values_by_arm["historical"][key], values_by_arm["robust"][key], truth_indices)}
            assert summary["paired_comparison"][key] == expected
        flat = read_csv(archive.read("comparison_metrics.csv"))
        assert len(flat) == 48
        for row in flat:
            result = next(item for item in summary["results"][row["model"]] if item["variant_id"] == row["variant"])
            for key in ("accuracy", "macro_f1", "balanced_accuracy"):
                close(row[key], result["leaf"][key])
            close(row["parent_accuracy"], result["parent"]["accuracy"])
        review = read_csv(archive.read("review_index.csv"))
        selected = [min((path for path, leaf in zip(paths, truth) if leaf == target),
                        key=lambda path: sha(f"42|{path}".encode())) for target in classes]
        assert len(review) == len({row["panel"] for row in review}) == 130
        assert set(row["relative_path"] for row in review) == set(selected)
        by_path = dict(zip(paths, truth))
        for row in review:
            assert row["true_leaf"] == by_path[row["relative_path"]]
            assert row["panel"] in names
        for name in names:
            if "/chunks/" in name or name.endswith("/predictions.csv") or name in ("hash_manifest.json", "review_artifact_hashes.json"):
                continue
            target = (OUTPUT / name).resolve()
            assert target.is_relative_to(OUTPUT.resolve())
            raw = archive.read(name)
            if target.exists():
                assert target.read_bytes() == raw
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(raw)
        (OUTPUT / "source_hash_manifest.json").write_bytes(archive.read("hash_manifest.json"))
        (OUTPUT / "source_review_artifact_hashes.json").write_bytes(archive.read("review_artifact_hashes.json"))
        check.update(status="full_scope_numeric_verification_complete_visual_review_pending",
                     source_artifact_count=len(inner["artifacts"]), review_artifact_count=len(outer["artifacts"]),
                     new_probability_vectors_verified=624000, historical_probability_vectors_reverified=312000,
                     new_prediction_csv_rows_verified=624000, model_variant_results_verified=48,
                     paired_comparisons_verified=32, review_selection_reproduced=True, review_panels=130,
                     mean_confidence_absolute_tolerance=1e-6,
                     max_mean_confidence_difference=max_mean_confidence_difference,
                     checkpoints=expected_checkpoints, checkpoint_bytes_in_package=False, external_evaluated=False,
                     test_image_content_digest_matches_historical=True, compact_metrics=compact)
    save(CHECKPOINT, check)
    save(OUTPUT / "verification_summary.json", check)
    print(json.dumps({key: value for key, value in check.items() if key != "compact_metrics"}, indent=2))
    for i in range(16):
        print(" | ".join(f"{arm}: {compact[j*16+i]['variant']} acc={compact[j*16+i]['accuracy']:.6f} F1={compact[j*16+i]['macro_f1']:.6f} MCLrecall={compact[j*16+i]['mcl_recall']:.6f}" for j, arm in enumerate(("historical", "control", "robust"))))


if __name__ == "__main__":
    main()
