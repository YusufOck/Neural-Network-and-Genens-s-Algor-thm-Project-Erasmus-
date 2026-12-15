"""Audit the full frozen CRC comparison package without model inference or reselection."""
from __future__ import annotations

import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from source_only_review_support import sha, verify_contract, verify_package
from verify_external_crc7k_package import close, compare_metrics, csv_rows, metrics, save

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path("C:/Users/mehmet/Downloads/resnet18_source_only_stain_crc_v1_review_package.zip")
OUTPUT = ROOT / "research/model_results/resnet18_source_only_stain_crc_v1"


def main():
    settings = json.loads((ROOT / "config/external_crc7k_v1.json").read_bytes())
    classes = json.loads((ROOT / settings["live_config"]).read_bytes())["class_names"]
    targets = settings["target_leaves"]
    eligible = csv_rows((ROOT / settings["eligible_manifest"]).read_bytes())
    historical = json.loads((ROOT / "research/model_results/resnet18_external_crc7k_v1/summary.json").read_bytes())
    with zipfile.ZipFile(PACKAGE) as archive:
        manifest = verify_package(archive)
        summary = json.loads(archive.read("summary.json"))
        raw_contract = archive.read("run_contract.json")
        contract = json.loads(raw_contract)
        verify_contract(contract, summary, "crc")
        assert summary["status"] == "source_only_stain_crc_comparison_complete"
        assert summary["image_count"] == len(eligible) == 1974
        assert summary["leaf_counts"] == settings["dataset"]["expected_leaf_counts"]
        assert summary["excluded_image_count"] == 5206 and summary["all_eligible_images_retained"]
        assert not summary["organ_input"] and summary["does_not_train_or_select_a_model"]
        assert contract["archive_sha256"] == settings["dataset"]["archive_sha256"]
        assert contract["eligible_manifest_sha256"] == sha((ROOT / settings["eligible_manifest"]).read_bytes())
        assert summary["results"]["historical"]["native_26_way"] == historical["native_26_way_metrics"]
        assert summary["results"]["historical"]["restricted_colon_2_way_diagnostic"] == historical["restricted_colon_2_way_metrics"]
        all_rows, compact = {}, {}
        for arm in ("control", "stain"):
            payload = json.loads(archive.read(f"{arm}/predictions.json"))
            assert payload["class_names"] == classes
            rows = payload["rows"]
            assert len(rows) == len({r["relative_path"] for r in rows}) == 1974
            probabilities = np.array([r["probabilities"] for r in rows], dtype=float)
            conditional = np.array([r["restricted_probabilities"] for r in rows], dtype=float)
            assert probabilities.shape == (1974, 26) and conditional.shape == (1974, 2)
            for values in (probabilities, conditional):
                assert np.isfinite(values).all() and (values >= 0).all() and (values <= 1).all()
                assert np.allclose(values.sum(axis=1), 1, atol=1e-5, rtol=0)
            for i, (row, source) in enumerate(zip(rows, eligible)):
                assert (row["relative_path"], row["image_sha256"], row["source_label"], row["true_leaf"]) == (
                    source["relative_path"], source["sha256"], source["source_label"], source["mapped_leaf"])
                assert row["native_predicted_leaf"] == classes[int(probabilities[i].argmax())]
                assert row["restricted_predicted_leaf"] == targets[int(conditional[i].argmax())]
                assert row["native_correct"] == (row["true_leaf"] == row["native_predicted_leaf"])
                close(row["native_confidence"], probabilities[i].max())
            masses = probabilities[:, [classes.index(n) for n in targets]]
            stable = masses.sum(axis=1) > 1e-12
            assert np.allclose(masses[stable]/masses[stable].sum(axis=1, keepdims=True), conditional[stable], atol=1e-5, rtol=1e-5)
            token = sha(f"{sha(raw_contract)}|{arm}|{contract['checkpoint_sha256'][arm]}".encode())
            registry = json.loads(archive.read(f"{arm}/chunk_manifest.json"))
            assert registry["contract_sha256"] == token and len(registry["chunks"]) == 8
            chunks = []
            for name, entry in sorted(registry["chunks"].items()):
                content = archive.read(f"{arm}/{name}")
                assert sha(content) == entry["sha256"]
                part = json.loads(content)
                assert part["contract_sha256"] == token and len(part["rows"]) == entry["row_count"]
                chunks.extend(part["rows"])
            assert chunks == rows
            table = csv_rows(archive.read(f"{arm}/predictions.csv"))
            assert len(table) == len(rows)
            for first, second in zip(table, rows):
                assert set(first) == set(second)
                for key, value in second.items():
                    if isinstance(value, list):
                        assert json.loads(first[key]) == value
                    else:
                        assert first[key] == str(value)
            truth = [r["true_leaf"] for r in rows]
            predicted = [r["native_predicted_leaf"] for r in rows]
            diagnostic = [r["restricted_predicted_leaf"] for r in rows]
            result = summary["results"][arm]
            compare_metrics(metrics(truth, predicted, targets), result["native_26_way"])
            compare_metrics(metrics(truth, diagnostic, targets), result["restricted_colon_2_way_diagnostic"])
            assert json.loads(archive.read(f"{arm}/metrics.json")) == result
            outside = sum(p not in targets for p in predicted)
            assert result["native_predictions_outside_colon_leaves"] == outside and result["model_state_unchanged"]
            compact[arm] = {"native_accuracy": result["native_26_way"]["accuracy"],
                "native_macro_f1": result["native_26_way"]["macro_f1"],
                "native_balanced_accuracy": result["native_26_way"]["balanced_accuracy"],
                "native_correct": sum(t == p for t, p in zip(truth, predicted)), "outside_colon_count": outside,
                "top_native_predictions": dict(Counter(predicted).most_common(5))}
            all_rows[arm] = rows
        a = np.array([r["native_correct"] for r in all_rows["control"]])
        b = np.array([r["native_correct"] for r in all_rows["stain"]])
        assert summary["paired_native_control_vs_stain"] == {
            "both_correct": int((a & b).sum()), "control_only_correct": int((a & ~b).sum()),
            "stain_only_correct": int((~a & b).sum()), "both_wrong": int((~a & ~b).sum())}
        review = csv_rows(archive.read("review_index.csv"))
        source_review = csv_rows((ROOT / settings["review_manifest"]).read_bytes())
        assert len(review) == 8
        assert [r["relative_path"] for r in review] == [r["external_path"] for r in source_review]
        for name in archive.namelist():
            if name == "hash_manifest.json":
                continue
            path = (OUTPUT / name).resolve()
            assert path.is_relative_to(OUTPUT.resolve())
            raw = archive.read(name)
            if path.exists():
                assert path.read_bytes() == raw
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
        (OUTPUT / "source_hash_manifest.json").write_bytes(archive.read("hash_manifest.json"))
    verification = {"status": "full_scope_numeric_verification_complete_visual_review_pending",
        "package_sha256": sha(PACKAGE.read_bytes()), "source_artifacts_verified": len(manifest["artifacts"]),
        "new_native26_probability_vectors_verified": 3948, "new_prediction_rows_verified": 3948,
        "chunks_verified": 16, "review_paths_verified": 8, "organ_input": False,
        "all_eligible_images_retained": True, "checkpoints": contract["checkpoint_sha256"],
        "native_and_diagnostic_metrics_recomputed_separately": True, "paired_counts_verified": True,
        "checkpoint_bytes_in_package": False, "source_image_bytes_rehashed_locally": False,
        "no_local_model_inference_or_training": True, "compact_metrics": compact}
    save(OUTPUT / "verification_summary.json", verification)
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
