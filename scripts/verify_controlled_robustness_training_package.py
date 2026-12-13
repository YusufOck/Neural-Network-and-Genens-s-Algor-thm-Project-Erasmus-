"""Verify the training review ZIP; no model execution or checkpoint selection changes."""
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
PACKAGE = Path("C:/Users/mehmet/Downloads/resnet18_controlled_robustness_training_v1_review_package.zip")
OUTPUT = ROOT / "research/model_results/resnet18_controlled_robustness_training_v1"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def csv_rows(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def close(first, second):
    assert math.isfinite(float(first)) and math.isfinite(float(second))
    assert abs(float(first) - float(second)) < 1e-12, (first, second)


def check_metrics(metrics, classes, per_leaf):
    assert set(metrics["per_class"]) == set(classes)
    details = [metrics["per_class"][leaf] for leaf in classes]
    assert all(row["support"] == per_leaf for row in details)
    true_positives = []
    for row in details:
        for key in ("precision", "recall", "f1"):
            assert 0 <= row[key] <= 1
        precision, recall = row["precision"], row["recall"]
        close(row["f1"], 2 * precision * recall / (precision + recall) if precision + recall else 0)
        tp = recall * per_leaf
        assert abs(tp - round(tp)) < 1e-8
        true_positives.append(round(tp))
    close(metrics["accuracy"], sum(true_positives) / (len(classes) * per_leaf))
    close(metrics["balanced_accuracy"], sum(row["recall"] for row in details) / len(classes))
    close(metrics["macro_f1"], sum(row["f1"] for row in details) / len(classes))


def main():
    config_path = ROOT / "config/robustness_training_resnet18_v1.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    live = json.loads((ROOT / config["live_config"]).read_text(encoding="utf-8"))
    classes = live["class_names"]
    split_bytes = (ROOT / config["split_manifest"]).read_bytes()
    assert sha(split_bytes) == config["split_sha256"]
    validation = [row for row in csv_rows(split_bytes) if row["split"] == "val"]
    validation_by_path = {row["relative_path"]: row for row in validation}
    with zipfile.ZipFile(PACKAGE) as archive:
        names = archive.namelist()
        manifest = json.loads(archive.read("review_artifact_hashes.json"))
        assert len(names) == len(set(names))
        assert set(names) == {row["name"] for row in manifest["artifacts"]} | {"review_artifact_hashes.json"}
        assert len(manifest["artifacts"]) == len({row["name"] for row in manifest["artifacts"]}) == 15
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
            assert sha((ROOT / relative).read_bytes()) == expected, relative
        proxy = csv_rows(archive.read("validation_proxy.csv"))
        assert len(proxy) == len({row["relative_path"] for row in proxy}) == 3900
        assert Counter(row["subclass"] for row in proxy) == Counter({leaf: 150 for leaf in classes})
        assert all(row == validation_by_path[row["relative_path"]] for row in proxy)
        selected = []
        for leaf in classes:
            candidates = [row for row in validation if row["subclass"] == leaf]
            candidates.sort(key=lambda row: sha(f"42|validation|{row['relative_path']}".encode()))
            selected.extend(candidates[:150])
        assert proxy == sorted(selected, key=lambda row: row["relative_path"])
        preflight = json.loads(archive.read("preflight_report.json"))
        assert (preflight["train"], preflight["validation"], preflight["corrupted_validation_proxy"],
                preflight["test_images_opened"], preflight["trainable_parameters"]) == (91000, 19500, 3900, 0, 8407066)
        assert preflight["training_contract_sha256"] == contract_hash
        summary = json.loads(archive.read("training_summary.json"))
        assert summary["status"] == "controlled_robustness_training_complete"
        assert summary["ready_for_comparison"] is True
        assert summary["test_evaluated"] is False and summary["external_evaluated"] is False
        assert summary["training_contract_sha256"] == contract_hash
        results = {}
        for arm in ("control", "robust"):
            history = csv_rows(archive.read(f"{arm}/history.csv"))
            assert [int(row["epoch"]) for row in history] == list(range(1, 13))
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
            assert arm_summary["epochs_completed"] == 12 and arm_summary["eligible_checkpoint"] is True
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
            metrics = json.loads(archive.read(f"{arm}/best_validation_metrics.json"))
            assert metrics["selection"] == {key: best[key] for key in metrics["selection"]}
            check_metrics(metrics["clean"], classes, 750)
            assert set(metrics["corrupted"]) == {row["id"] for row in config["validation_variants"]}
            for metric in metrics["corrupted"].values():
                check_metrics(metric, classes, 150)
            close(best["clean_validation_macro_f1"], metrics["clean"]["macro_f1"])
            close(best["corrupted_validation_macro_f1"], sum(row["macro_f1"] for row in metrics["corrupted"].values()) / 5)
            pointer = json.loads(archive.read(f"{arm}/last_checkpoint.json"))
            assert pointer["epoch"] == 13 and pointer["next_batch"] == 0
            assert pointer["file"] in ("checkpoint_a.pth", "checkpoint_b.pth")
            results[arm] = {"selected_epoch": best["epoch"], "epochs_completed": 12,
                            "clean_validation_macro_f1": best["clean_validation_macro_f1"],
                            "corrupted_validation_macro_f1": best["corrupted_validation_macro_f1"],
                            "selection_score": best["selection_score"], "checkpoint_sha256": best["checkpoint_sha256"],
                            "by_corruption": {key: value["macro_f1"] for key, value in metrics["corrupted"].items()}}
        for name in names:
            target = (OUTPUT / name).resolve()
            assert target.is_relative_to(OUTPUT.resolve())
            data = archive.read(name)
            if target.exists():
                assert target.read_bytes() == data, f"Existing evidence differs: {name}"
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
    verification = {"status": "training_package_verified_selected_visual_review_pending",
                    "package_sha256": sha(PACKAGE.read_bytes()), "artifact_count": 15,
                    "training_contract_sha256": contract_hash,
                    "histories_verified": 2, "epochs_per_arm": 12, "validation_proxy_rows_verified": 3900,
                    "proxy_selection_reproduced": True, "checkpoint_selection_reproduced": True,
                    "validation_aggregate_arithmetic_verified": True,
                    "checkpoint_bytes_in_package": False, "raw_validation_predictions_in_package": False,
                    "test_evaluated": False, "external_evaluated": False,
                    "limitations": ["Aggregate validation arithmetic was checked; per-image validation predictions are not packaged.",
                                    "Checkpoint bytes remain in Drive and will be SHA-256 verified by the comparison stage.",
                                    "The recorded source-image content digest was not recomputed in this package-only audit."],
                    "arms": results,
                    "robust_minus_control": {key: results["robust"][key] - results["control"][key]
                                             for key in ("clean_validation_macro_f1", "corrupted_validation_macro_f1", "selection_score")}}
    (OUTPUT / "verification_summary.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
