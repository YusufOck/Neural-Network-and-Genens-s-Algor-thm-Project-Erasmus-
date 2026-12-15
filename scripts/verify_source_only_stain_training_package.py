"""Verify source-only stain training evidence; no model execution or reselection."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path("C:/Users/mehmet/Downloads/resnet18_source_only_stain_training_v1_review_package.zip")
OUTPUT = ROOT / "research/model_results/resnet18_source_only_stain_training_v1"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def csv_rows(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def close(first, second):
    assert math.isfinite(float(first)) and math.isfinite(float(second))
    assert abs(float(first) - float(second)) < 1e-12, (first, second)


def check_metrics(metrics, classes, supported, per_leaf):
    assert set(metrics["per_class"]) == set(classes)
    details = [metrics["per_class"][leaf] for leaf in classes]
    assert all(metrics["per_class"][leaf]["support"] == (per_leaf if leaf in supported else 0) for leaf in classes)
    assert metrics["prediction_choices"] == len(classes) == 26
    assert metrics["macro_average_over"] == [leaf for leaf in classes if leaf in supported]
    assert math.isfinite(metrics["loss"]) and metrics["loss"] >= 0
    details = [metrics["per_class"][leaf] for leaf in supported]
    for leaf in set(classes)-set(supported):
        close(metrics["per_class"][leaf]["f1"], 0)
    true_positives = []
    for row in details:
        for key in ("precision", "recall", "f1"):
            assert 0 <= row[key] <= 1
        precision, recall = row["precision"], row["recall"]
        close(row["f1"], 2 * precision * recall / (precision + recall) if precision + recall else 0)
        tp = recall * per_leaf
        assert abs(tp - round(tp)) < 1e-8
        true_positives.append(round(tp))
    close(metrics["accuracy"], sum(true_positives) / (len(supported) * per_leaf))
    close(metrics["balanced_accuracy"], sum(row["recall"] for row in details) / len(supported))
    close(metrics["macro_f1"], sum(row["f1"] for row in details) / len(supported))


def main():
    config_path = ROOT / "config/source_only_stain_training_v1.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert config["arms"] == ["control", "stain"] and config["epochs"] == 6
    assert config["evaluation_contract"]["external_training_or_selection"] is False
    live = json.loads((ROOT / config["live_config"]).read_text(encoding="utf-8"))
    classes = live["class_names"]
    split_bytes = (ROOT / config["split_manifest"]).read_bytes()
    assert sha(split_bytes) == config["split_sha256"]
    validation = [row for row in csv_rows(split_bytes) if row["split"] == "val"]
    validation_by_path = {row["relative_path"]: row for row in validation}
    with zipfile.ZipFile(PACKAGE) as archive:
        names = archive.namelist()
        manifest = json.loads(archive.read("evidence_hash_manifest.json"))
        assert len(names) == len(set(names))
        assert set(names) == {row["name"] for row in manifest["artifacts"]} | {"evidence_hash_manifest.json"}
        assert len(manifest["artifacts"]) == len({row["name"] for row in manifest["artifacts"]}) == 24
        for item in manifest["artifacts"]:
            raw = archive.read(item["name"])
            assert len(raw) == item["size_bytes"] and sha(raw) == item["sha256"], item["name"]
        snapshot = json.loads(archive.read("config_snapshot.json"))
        assert snapshot == config
        contract = json.loads(archive.read("training_contract.json"))
        contract_hash = sha(archive.read("training_contract.json"))
        assert contract["config_sha256"] == sha(config_path.read_bytes())
        assert contract["init_checkpoint_sha256"] == config["init_checkpoint_sha256"]
        assert contract["split_sha256"] == config["split_sha256"]
        for relative, expected in contract["dependencies"].items():
            path = (ROOT / relative).resolve()
            assert path.is_relative_to(ROOT.resolve()), relative
            assert sha(path.read_bytes()) == expected, relative
        proxy = csv_rows(archive.read("validation_proxy.csv"))
        assert len(proxy) == len({row["relative_path"] for row in proxy}) == 1200
        assert Counter(row["subclass"] for row in proxy) == Counter({leaf: 100 for leaf in config["histology_leaves"]})
        assert all(row == validation_by_path[row["relative_path"]] for row in proxy)
        selected = []
        for leaf in config["histology_leaves"]:
            candidates = [row for row in validation if row["subclass"] == leaf]
            candidates.sort(key=lambda row: sha(f"42|validation|{row['relative_path']}".encode()))
            selected.extend(candidates[:100])
        assert proxy == sorted(selected, key=lambda row: row["relative_path"])
        preflight = json.loads(archive.read("preflight_report.json"))
        assert (preflight["train"], preflight["validation"], preflight["stain_validation_proxy"],
                preflight["test_images_opened"], preflight["trainable_parameters"]) == (91000, 19500, 1200, 0, 8407066)
        assert preflight["training_contract_sha256"] == contract_hash
        assert preflight["external_images_used"] == 0 and preflight["prediction_choices"] == 26
        assert preflight["histology_training_images"] == 42000
        assert preflight["maximum_optimizer_updates_per_arm"] == 17064
        assert preflight["training_started"] is False
        assert preflight["arms"] == config["arms"] == ["control", "stain"]
        summary = json.loads(archive.read("training_summary.json"))
        assert summary["status"] == "source_only_stain_training_complete"
        assert summary["ready_for_comparison"] is True
        assert summary["test_evaluated"] is False and summary["external_evaluated"] is False
        assert summary["training_contract_sha256"] == contract_hash
        results = {}
        for arm in ("control", "stain"):
            history = csv_rows(archive.read(f"{arm}/history.csv"))
            assert [int(row["epoch"]) for row in history] == list(range(1, 7))
            candidates = []
            for row in history:
                clean = float(row["clean_validation_macro_f1"])
                corrupted = float(row["corrupted_validation_macro_f1"])
                close(row["selection_score"], .5 * clean + .5 * corrupted)
                eligible = clean >= config["clean_validation_macro_f1_floor"]
                assert (row["eligible"] == "True") == eligible
                if eligible:
                    candidates.append(row)
            chosen = max(candidates, key=lambda row: float(row["selection_score"]))
            arm_summary = json.loads(archive.read(f"{arm}/training_summary.json"))
            assert arm_summary == summary["arms"][arm]
            assert arm_summary["epochs_completed"] == 6 and arm_summary["eligible_checkpoint"] is True
            assert arm_summary["training_contract_sha256"] == contract_hash
            assert arm_summary["test_evaluated"] is False and arm_summary["external_evaluated"] is False
            best = arm_summary["best"]
            assert best["epoch"] == int(chosen["epoch"])
            for key, value in chosen.items():
                if key == "eligible":
                    assert best[key] is True
                else:
                    close(best[key], value)
            assert arm_summary["checkpoint_sha256"] == best["checkpoint_sha256"]
            assert best["checkpoint_file"] == f"selected_epoch_{best['epoch']:02d}.pth"
            assert len(best["checkpoint_sha256"]) == 64
            metrics = json.loads(archive.read(f"{arm}/best_validation_metrics.json"))
            assert metrics["selection"] == {key: best[key] for key in metrics["selection"]}
            check_metrics(metrics["clean"], classes, classes, 750)
            assert set(metrics["corrupted"]) == {row["id"] for row in config["validation_variants"]}
            for metric in metrics["corrupted"].values():
                check_metrics(metric, classes, config["histology_leaves"], 100)
            close(best["clean_validation_macro_f1"], metrics["clean"]["macro_f1"])
            close(best["corrupted_validation_macro_f1"], sum(row["macro_f1"] for row in metrics["corrupted"].values()) / 4)
            pointer = json.loads(archive.read(f"{arm}/last_checkpoint.json"))
            assert pointer["epoch"] == 7 and pointer["next_batch"] == 0
            assert pointer["file"] in ("checkpoint_a.pth", "checkpoint_b.pth")
            results[arm] = {"selected_epoch": best["epoch"], "epochs_completed": 6,
                            "clean_validation_accuracy": best["clean_validation_accuracy"],
                            "clean_validation_errors": round((1-best["clean_validation_accuracy"])*19500),
                            "clean_validation_macro_f1": best["clean_validation_macro_f1"],
                            "corrupted_validation_macro_f1": best["corrupted_validation_macro_f1"],
                            "selection_score": best["selection_score"], "checkpoint_sha256": best["checkpoint_sha256"],
                            "by_corruption": {key: value["macro_f1"] for key, value in metrics["corrupted"].items()}}
        preview = json.loads(archive.read("preview/preview_report.json"))
        assert preview["sample_count"] == 26 and preview["histology_count"] == 12
        assert preview["non_histology_max_mean_abs_change"] == 0
        assert preview["test_images_opened"] == preview["external_images_opened"] == 0
        assert preview["training_started"] is False and preview["config_sha256"] == contract["config_sha256"]
        preview_rows = csv_rows(archive.read("preview/preview_samples.csv"))
        split_all = {r["relative_path"]: r for r in csv_rows(split_bytes)}
        assert len(preview_rows) == 26
        assert Counter(r["subclass"] for r in preview_rows) == Counter(classes)
        for row in preview_rows:
            original = split_all[row["relative_path"]]
            assert original["split"] == row["split"] == "train"
            for key, value in original.items():
                assert row[key] == value
        for name in names:
            target = (OUTPUT / name).resolve()
            assert target.is_relative_to(OUTPUT.resolve())
            data = archive.read(name)
            if target.exists():
                assert target.read_bytes() == data, f"Existing evidence differs: {name}"
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
    verification = {"status": "source_only_stain_training_package_verified",
                    "package_sha256": sha(PACKAGE.read_bytes()), "artifact_count": 24,
                    "training_contract_sha256": contract_hash,
                    "histories_verified": 2, "epochs_per_arm": 6, "validation_proxy_rows_verified": 1200,
                    "proxy_selection_reproduced": True, "checkpoint_selection_reproduced": True,
                    "validation_aggregate_arithmetic_verified": True,
                    "checkpoint_bytes_in_package": False, "raw_validation_predictions_in_package": False,
                    "test_evaluated": False, "external_evaluated": False,
                    "limitations": ["Aggregate validation arithmetic was checked; per-image validation predictions are not packaged.",
                                    "Checkpoint bytes remain in Drive and will be SHA-256 verified by the comparison stage.",
                                    "The recorded source-image content digest was not recomputed in this package-only audit."],
                    "arms": results,
                    "stain_minus_control": {key: results["stain"][key] - results["control"][key]
                                             for key in ("clean_validation_accuracy", "clean_validation_macro_f1", "corrupted_validation_macro_f1", "selection_score")}}
    (OUTPUT / "verification_summary.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8", newline="\n")
    freeze = {
        "status": "validation_selected_checkpoints_frozen_for_comparison",
        "experiment_id": config["experiment_id"], "package_sha256": verification["package_sha256"],
        "training_contract_sha256": contract_hash, "config_sha256": contract["config_sha256"],
        "split_sha256": config["split_sha256"], "init_checkpoint_sha256": config["init_checkpoint_sha256"],
        "class_names": classes, "prediction_choices": 26, "organ_input": False,
        "arms": {arm: {"selected_epoch": results[arm]["selected_epoch"],
                       "drive_relative_path": f"NNGA_OUTPUTS/{config['experiment_id']}/{arm}/best_model.pth",
                       "checkpoint_sha256": results[arm]["checkpoint_sha256"]} for arm in config["arms"]},
        "test_evaluated": False, "external_evaluated": False,
        "checkpoint_bytes_reverified_locally": False,
        "next_stage_must_verify_drive_weights_against_these_hashes": True,
        "evaluation_scope": config["evaluation_contract"]["after_freeze_only"],
        "reselection_from_test_or_external": False
    }
    (OUTPUT / "selected_checkpoints_frozen.json").write_text(json.dumps(freeze, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
