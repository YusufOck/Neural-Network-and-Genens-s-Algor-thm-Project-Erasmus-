"""Verify external predictions, aggregate/subgroup metrics and patient bootstrap independently."""
from __future__ import annotations
from source_only_review_support import verify_package, verify_contract

import csv
import hashlib
import io
import json
import random
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path("C:/Users/mehmet/Downloads/resnet18_source_only_stain_lunghist_v1_review_package.zip")
OUTPUT = ROOT / "research/model_results/resnet18_source_only_stain_lunghist_v1"
CHECKPOINT = ROOT / "artifacts/source_only_stain_external_review_checkpoint.json"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_csv(raw):
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def close(a, b):
    assert np.isfinite(float(a)) and np.isfinite(float(b))
    assert abs(float(a) - float(b)) < 1e-12, (a, b)


def metrics(rows, field, labels):
    truth = [row["true_leaf"] for row in rows]
    prediction = [row[field] for row in rows]
    precision, recall, f1, support = precision_recall_fscore_support(truth, prediction, labels=labels, zero_division=0)
    present = support > 0
    result = {"support": len(rows), "accuracy": sum(t == p for t, p in zip(truth, prediction)) / len(rows),
              "macro_f1": float(f1[present].mean()), "balanced_accuracy": float(recall[present].mean()),
              "per_class": {}}
    for i, leaf in enumerate(labels):
        tp = sum(t == p == leaf for t, p in zip(truth, prediction))
        result["per_class"][leaf] = {"support": int(support[i]), "true_positive": tp,
                                    "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])}
    return result


def check_metrics(actual, expected):
    for key in ("support", "accuracy", "macro_f1", "balanced_accuracy"):
        close(actual[key], expected[key])
    assert set(actual["per_class"]) == set(expected["per_class"])
    for leaf in actual["per_class"]:
        for key, value in actual["per_class"][leaf].items():
            close(value, expected["per_class"][leaf][key])


def bootstrap(rows, labels, classes, settings):
    # Independent implementation: resample patient-level confusion counts, rather than row lists.
    patients = sorted({row["patient_id"] for row in rows})
    patient_index = {patient: i for i, patient in enumerate(patients)}
    targets = {leaf: i for i, leaf in enumerate(labels)}
    native_index = {leaf: i for i, leaf in enumerate(classes)}
    native = np.zeros((len(patients), len(labels), len(classes)), dtype=np.int64)
    restricted = np.zeros((len(patients), len(labels), len(labels)), dtype=np.int64)
    for row in rows:
        p, t = patient_index[row["patient_id"]], targets[row["true_leaf"]]
        native[p, t, native_index[row["native_predicted_leaf"]]] += 1
        restricted[p, t, targets[row["restricted_predicted_leaf"]]] += 1
    series = {key: [] for key in ("native_26_way", "restricted_lung_3_way")}
    rng = random.Random(settings["seed"])
    for _ in range(settings["replicates"]):
        counts = Counter(rng.choice(patients) for _ in patients)
        weights = np.array([counts[patient] for patient in patients])
        for key, matrices, columns in (("native_26_way", native, [native_index[leaf] for leaf in labels]),
                                       ("restricted_lung_3_way", restricted, list(range(len(labels))))):
            matrix = (matrices * weights[:, None, None]).sum(axis=0)
            support = matrix.sum(axis=1)
            predicted = matrix.sum(axis=0)[columns]
            tp = matrix[np.arange(len(labels)), columns]
            precision = np.divide(tp, predicted, out=np.zeros(len(labels)), where=predicted > 0)
            recall = np.divide(tp, support, out=np.zeros(len(labels)), where=support > 0)
            f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(len(labels)), where=(precision + recall) > 0)
            mask = support > 0
            series[key].append([float(tp.sum() / matrix.sum()), float(f1[mask].mean()), float(recall[mask].mean())])
    alpha = 1 - settings["confidence_level"]
    return {space: np.quantile(np.asarray(values), [alpha / 2, 1 - alpha / 2], axis=0)
            for space, values in series.items()}


def main():
    config_path = ROOT / "config/source_only_stain_comparison_v1.json"
    config = json.loads(config_path.read_text())
    external_path = ROOT / config["external_audit_config"]
    external = json.loads(external_path.read_text())
    classes = json.loads((ROOT / config["live_config"]).read_text())["class_names"]
    leaves = [external["label_mapping"][key] for key in ("aca", "nor", "scc")]
    historical_dir = ROOT / "research/model_results/resnet18_external_lunghist700_scale_sensitivity_v2"
    historical_path = ROOT / config["historical_external_summary"]
    historical = json.loads(historical_path.read_text())
    old_rows = read_csv((historical_dir / "predictions_all_variants.csv").read_bytes())
    training_dir = ROOT / "research/model_results/resnet18_source_only_stain_training_v1"
    training = json.loads((training_dir / "training_summary.json").read_text())
    check = {"status": "integrity_verification_in_progress", "package_sha256": sha(PACKAGE.read_bytes())}
    save(CHECKPOINT, check)
    with zipfile.ZipFile(PACKAGE) as archive:
        names = archive.namelist()
        inner = outer = verify_package(archive)
        summary = json.loads(archive.read("summary.json"))
        contract_bytes = archive.read("run_contract.json")
        contract = json.loads(contract_bytes)
        verify_contract(contract, summary, "external")
        assert summary["status"] == "source_only_stain_lunghist_comparison_complete"
        assert summary["image_count"] == 691 and summary["patient_count"] == 45
        assert summary["does_not_train_or_select_a_model"] and summary["report_all_variants"]
        expected = {arm: training["arms"][arm]["checkpoint_sha256"] for arm in ("control", "stain")}
        assert summary["checkpoints"] == contract["checkpoint_sha256"] == expected
        assert contract["training_summary_sha256"] == sha((training_dir / "training_summary.json").read_bytes())
        assert contract["config_sha256"] == sha(config_path.read_bytes())
        assert contract["external_config_sha256"] == sha(external_path.read_bytes())
        assert contract["comparison_code_sha256"] == sha((ROOT / "src/compare_source_only_stain.py").read_bytes())
        assert contract["historical_summary_sha256"] == sha(historical_path.read_bytes())
        assert contract["metadata_sha256"] == historical["metadata_sha256"]
        for relative, digest in contract["comparison_dependencies"].items():
            assert sha((ROOT / relative).read_bytes()) == digest
        assert summary["results"]["historical"] == historical["variants"]
        progress = json.loads(archive.read("progress.json"))
        assert progress["run_contract_sha256"] == sha(contract_bytes) and len(progress["artifacts"]) == 56
        compact = []
        for arm in ("control", "stain"):
            assert len(summary["results"][arm]) == 4
            for variant, result in zip(external["view_variants"], summary["results"][arm]):
                key = variant["id"]
                assert result["variant_id"] == key
                name = f"{arm}/{key}/predictions.json"
                raw = archive.read(name)
                assert sha(raw) == progress["artifacts"][name]
                rows = json.loads(raw)["rows"]
                chunk_rows = []
                for start in range(0, 691, 128):
                    chunk_name = f"{arm}/{key}/chunks/{start:04d}_{min(start+128,691):04d}.json"
                    chunk_raw = archive.read(chunk_name)
                    assert sha(chunk_raw) == progress["artifacts"][chunk_name]
                    chunk = json.loads(chunk_raw)
                    assert chunk["run_contract_sha256"] == sha(contract_bytes) and chunk["arm"] == arm
                    chunk_rows.extend(chunk["rows"])
                assert chunk_rows == rows
                csv_data = read_csv(archive.read(f"{arm}/{key}/predictions.csv"))
                assert len(rows) == len(csv_data) == len({row["relative_path"] for row in rows}) == 691
                old_variant = {row["relative_path"]: row for row in old_rows if row["variant_id"] == key}
                assert {row["relative_path"] for row in rows} == set(old_variant)
                assert len({row["patient_id"] for row in rows}) == 45
                assert Counter(row["true_leaf"] for row in rows) == Counter({"lung_aca": 280, "lung_bnt": 151, "lung_scc": 260})
                assert Counter(row["resolution"] for row in rows) == Counter({"20x": 359, "40x": 332})
                for row, csv_row in zip(rows, csv_data):
                    assert all(csv_row[field] == str(value) for field, value in row.items())
                    assert row["variant_id"] == key and row["view_count"] == variant["view_count"]
                    old_row = old_variant[row["relative_path"]]
                    for field in ("true_leaf", "patient_id", "resolution", "image_id", "superclass", "subclass", "differentiation"):
                        assert row[field] == old_row[field]
                    probs = json.loads(row["probabilities_json"])
                    restricted = json.loads(row["lung_probabilities_json"])
                    assert set(probs) == set(classes) and set(restricted) == set(leaves)
                    assert all(np.isfinite(v) and 0 <= v <= 1 for v in probs.values())
                    assert all(np.isfinite(v) and 0 <= v <= 1 for v in restricted.values())
                    assert abs(sum(probs.values()) - 1) < 1e-5 and abs(sum(restricted.values()) - 1) < 1e-5
                    assert max(classes, key=lambda leaf: probs[leaf]) == row["native_predicted_leaf"]
                    assert max(leaves, key=lambda leaf: restricted[leaf]) == row["restricted_predicted_leaf"]
                    close(probs[row["native_predicted_leaf"]], row["native_confidence"])
                    close(restricted[row["restricted_predicted_leaf"]], row["restricted_confidence"])
                    assert row["native_correct"] == (row["native_predicted_leaf"] == row["true_leaf"])
                    assert row["restricted_correct"] == (row["restricted_predicted_leaf"] == row["true_leaf"])
                    native_lung = np.array([probs[leaf] for leaf in leaves])
                    if native_lung.sum() > 1e-12:
                        assert np.max(np.abs(native_lung / native_lung.sum() - [restricted[leaf] for leaf in leaves])) < 1e-5
                for space, field in (("native_26_way", "native_predicted_leaf"), ("restricted_lung_3_way", "restricted_predicted_leaf")):
                    check_metrics(metrics(rows, field, leaves), result["metrics"][space])
                for subgroup in result["subgroups"]:
                    selected = [row for row in rows if row[subgroup["group"]] == subgroup["value"]]
                    assert len(selected) == subgroup["support"]
                    labels = [leaf for leaf in leaves if leaf in {row["true_leaf"] for row in selected}]
                    for prefix, field in (("native", "native_predicted_leaf"), ("restricted", "restricted_predicted_leaf")):
                        calculated = metrics(selected, field, labels)
                        close(calculated["accuracy"], subgroup[prefix + "_accuracy"])
                        close(calculated["macro_f1"], subgroup[prefix + "_macro_f1"])
                intervals = bootstrap(rows, leaves, classes, external["patient_cluster_bootstrap"])
                assert len(result["patient_cluster_bootstrap"]) == 6
                for interval in result["patient_cluster_bootstrap"]:
                    space, metric = interval["evaluation_space"], interval["metric"]
                    metric_index = ("accuracy", "macro_f1", "balanced_accuracy").index(metric)
                    close(interval["estimate"], result["metrics"][space][metric])
                    close(interval["lower"], intervals[space][0, metric_index])
                    close(interval["upper"], intervals[space][1, metric_index])
                    assert interval["replicates"] == 1000 and interval["unique_patient_count"] == 45
                assert json.loads(archive.read(f"{arm}/{key}/metrics.json")) == result
                compact.append({"model": arm, "variant": key,
                                "native_accuracy": result["metrics"]["native_26_way"]["accuracy"],
                                "native_macro_f1": result["metrics"]["native_26_way"]["macro_f1"],
                                "restricted_accuracy": result["metrics"]["restricted_lung_3_way"]["accuracy"],
                                "restricted_macro_f1": result["metrics"]["restricted_lung_3_way"]["macro_f1"],
                                "outside_lung_count": sum(row["native_predicted_leaf"] not in leaves for row in rows),
                                "top_native_predictions": dict(Counter(row["native_predicted_leaf"] for row in rows).most_common(4))})
                check.update(status="metric_bootstrap_verification_in_progress", verified_model_variants=len(compact))
                save(CHECKPOINT, check)
        for variant in external["view_variants"]:
            key = variant["id"]
            first = json.loads(archive.read(f"control/{key}/predictions.json"))["rows"]
            second = json.loads(archive.read(f"stain/{key}/predictions.json"))["rows"]
            a = np.array([r["native_predicted_leaf"] == r["true_leaf"] for r in first])
            b = np.array([r["native_predicted_leaf"] == r["true_leaf"] for r in second])
            assert summary["paired_native"][key] == {
                "both_correct": int((a & b).sum()), "control_only_correct": int((a & ~b).sum()),
                "stain_only_correct": int((~a & b).sum()), "both_wrong": int((~a & ~b).sum())}
        flat = read_csv(archive.read("comparison_metrics.csv"))
        assert len(flat) == 12
        for row in flat:
            result = next(item for item in summary["results"][row["model"]] if item["variant_id"] == row["variant"])
            for prefix, space in (("native", "native_26_way"), ("lung3", "restricted_lung_3_way")):
                for metric in ("accuracy", "macro_f1"):
                    close(row[prefix + "_" + metric], result["metrics"][space][metric])
        for name in names:
            if name in ("hash_manifest.json", "review_artifact_hashes.json"):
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
        check.update(status="full_scope_numeric_verification_complete_visual_review_pending",
                     source_artifacts_verified=len(inner["artifacts"]), review_artifacts_verified=len(outer["artifacts"]),
                     new_prediction_rows_verified=5528, unique_paths_per_variant=691, patient_count=45,
                     model_variants_verified=8, comparison_rows_verified=12,
                     patient_cluster_bootstrap_rows_reproduced=48, bootstrap_replicates_per_variant=1000,
                     checkpoints=expected, checkpoint_bytes_in_package=False, external_images_in_package=False,
                     did_not_train_or_reselect=True, compact_metrics=compact)
    save(CHECKPOINT, check)
    save(OUTPUT / "verification_summary.json", check)
    print(json.dumps(check, indent=2))


if __name__ == "__main__":
    main()
