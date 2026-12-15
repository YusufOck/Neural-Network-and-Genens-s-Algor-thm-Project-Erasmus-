"""Inference-only source-only stain comparison, reusing frozen historical audit helpers.

Scaffolding adapted from compare_controlled_robustness.py. All new primary
results use unrestricted26-way predictions. No training or checkpoint reselection.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw

from evaluate_internal_robustness import (
    AXES, atomic_json as frozen_atomic_json, corrupt, evaluate_variant, load_shard, require_hash,
    run_variant as frozen_run_variant,
    runtime_environment, save_confusion_plot, selected_review_rows, test_image_digest,
    verify_manifest, write_csv,
)
from predict_image import load_font, read_json, resolve_project_path
from train import build_model, build_transforms
from evaluate_external_crc7k import state_digest
from training_support import sha256_file

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config/source_only_stain_comparison_v1.json"


def atomic_json(path, value):
    # Windows indexing/antivirus can briefly hold a replaced pointer file open.
    for attempt in range(5):
        try:
            return frozen_atomic_json(path, value)
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(.1 * (attempt+1))


def run_variant(*arguments):
    for attempt in range(5):
        try:
            values = frozen_run_variant(*arguments)
            # Also commit entries retained in memory after a transient pointer-write failure.
            atomic_json(arguments[-2] / "progress.json", arguments[-1])
            return values
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(.1 * (attempt+1))


def load_selected_model(path: Path, expected: str, classes: list[str], config: dict, device: str):
    require_hash(path, expected)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["class_names"] != classes:
        raise ValueError("Selected checkpoint class order mismatch")
    model = build_model("resnet18", len(classes), pretrained=False, fine_tune=True, dropout=config["dropout"])
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model.to(device).eval()


def freeze(args, stage: str):
    config_path = Path(args.config).resolve()
    config = read_json(config_path)
    training = Path(args.training_dir).resolve()
    record = resolve_project_path(config["training_evidence_dir"])
    selected_path = resolve_project_path(config["selected_checkpoints"])
    selected_record = read_json(selected_path)
    training_config_path = resolve_project_path(config["training_config"])
    training_config = read_json(training_config_path)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; select a T4 runtime")
    if config["arms"] != ["control", "stain"]:
        raise ValueError("Expected matched control/stain arms")
    require_hash(training / "training_summary.json", sha256_file(record / "training_summary.json"))
    require_hash(training / "training_contract.json", selected_record["training_contract_sha256"])
    require_hash(training / "evidence_hash_manifest.json", sha256_file(record / "evidence_hash_manifest.json"))
    summary = read_json(training / "training_summary.json")
    if summary["status"] != "source_only_stain_training_complete" or not summary["ready_for_comparison"]:
        raise ValueError("Both arms must complete with eligible validation-selected weights")
    if read_json(training / "config_snapshot.json") != training_config:
        raise ValueError("Training snapshot changed")
    contract = read_json(training / "training_contract.json")
    if contract["config_sha256"] != sha256_file(training_config_path):
        raise ValueError("Frozen training configuration changed")
    for relative, expected in contract["dependencies"].items():
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError("Unsafe training dependency")
        require_hash(path, expected)
    for item in read_json(training / "evidence_hash_manifest.json")["artifacts"]:
        path = (training / item["name"]).resolve()
        if not path.is_relative_to(training):
            raise ValueError("Unsafe training artifact")
        require_hash(path, item["sha256"])
        if path.stat().st_size != item["size_bytes"]:
            raise ValueError("Training artifact size mismatch")
    classes = read_json(resolve_project_path(config["live_config"]))["class_names"]
    if selected_record["class_names"] != classes or len(classes) != 26 or selected_record["organ_input"]:
        raise ValueError("The unrestricted26-class contract changed")
    for key in ("image_size", "dropout", "arms", "split_sha256", "init_checkpoint_sha256"):
        if config[key] != training_config[key]:
            raise ValueError(f"Comparison differs from training: {key}")
    selected = {}
    for arm in config["arms"]:
        expected = selected_record["arms"][arm]
        selected[arm] = expected["checkpoint_sha256"]
        if summary["arms"][arm]["checkpoint_sha256"] != selected[arm]:
            raise ValueError("A different checkpoint was substituted")
        if summary["arms"][arm]["best"]["epoch"] != expected["selected_epoch"]:
            raise ValueError("Selected epoch changed")
        require_hash(training / arm / "best_model.pth", selected[arm])
    output = training / "comparison/source_only_stain_v1" / stage
    output.mkdir(parents=True, exist_ok=True)
    dependencies = ["src/compare_source_only_stain.py", "src/evaluate_internal_robustness.py",
                    "src/evaluate_external_lunghist700.py", "src/evaluate_external_lunghist700_scale_sensitivity.py",
                    "src/evaluate_external_crc7k.py", config["training_config"], config["live_config"],
                    config["internal_audit_config"], config["external_audit_config"], config["crc_config"],
                    config["historical_internal_manifest"], config["historical_external_summary"],
                    config["historical_crc_summary"],
                    Path(config["historical_crc_summary"]).with_name("predictions.json").as_posix()]
    crc_config = read_json(resolve_project_path(config["crc_config"]))
    dependencies.extend(crc_config["dependencies"])
    frozen = {"training_summary_sha256": sha256_file(training / "training_summary.json"),
              "training_contract_sha256": selected_record["training_contract_sha256"],
              "selected_checkpoint_record_sha256": sha256_file(selected_path),
              "checkpoint_sha256": selected, "config_sha256": sha256_file(config_path),
              "comparison_code_sha256": sha256_file(Path(__file__)),
              "environment": runtime_environment(args.device), "stage": stage,
              "training_environment": contract["environment"],
              "comparison_dependencies": {name: sha256_file(resolve_project_path(name)) for name in sorted(set(dependencies))},
              "does_not_train_or_select_a_model": True, "prediction_choices": 26, "organ_input": False}
    return config, training, output, frozen

def bind_contract(output: Path, frozen: dict):
    path = output / "run_contract.json"
    if path.exists():
        if read_json(path) != frozen:
            raise ValueError("Comparison resume contract changed")
    else:
        if any(output.iterdir()):
            raise ValueError("Comparison output contains artifacts without a contract")
        atomic_json(path, frozen)
    return sha256_file(path)


def finish(output: Path, summary: dict):
    atomic_json(output / "summary.pending.json", summary)
    items = []
    for path in sorted(output.rglob("*")):
        if not path.is_file() or path.suffix == ".tmp" or path.name in ("hash_manifest.json", "summary.json"):
            continue
        name = "summary.json" if path.name == "summary.pending.json" else path.relative_to(output).as_posix()
        items.append({"name": name, "sha256": sha256_file(path), "size_bytes": path.stat().st_size})
    atomic_json(output / "hash_manifest.json", {"schema_version": 1, "artifacts": items})
    (output / "summary.pending.json").replace(output / "summary.json")


def paired_counts(first: np.ndarray, second: np.ndarray, truth: np.ndarray) -> dict:
    a, b = first.argmax(axis=1) == truth, second.argmax(axis=1) == truth
    return {"both_correct": int((a & b).sum()), "first_only_correct": int((a & ~b).sum()),
            "second_only_correct": int((~a & b).sum()), "both_wrong": int((~a & ~b).sum())}


def plot_internal(results: dict[str, list[dict]], output: Path):
    names = [row["variant_id"] for row in results["historical"]]
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
    for axis, metric in zip(axes, ("accuracy", "macro_f1")):
        for arm, entries in results.items():
            axis.plot(range(len(entries)), [row["leaf"][metric] for row in entries], marker="o", label=arm)
        axis.set(ylabel=metric, ylim=(0, 1.02))
        axis.legend()
        axis.grid(alpha=.25)
    axes[-1].set_xticks(range(len(names)), names, rotation=60, ha="right")
    fig.suptitle("Same fixed test images: historical baseline and matched augmentation ablation")
    fig.tight_layout()
    fig.savefig(output / "before_after_comparison.png", dpi=170)
    plt.close(fig)


def render_before_after(rows, root, classes, transform, variants, probabilities, output):
    folder = output / "before_after_panels"
    folder.mkdir(exist_ok=True)
    index = []
    for i in selected_review_rows(rows, classes, 42):
        row = rows[i]
        with Image.open(root / row["relative_path"]) as opened:
            clean = transform.transforms[0](opened.convert("RGB"))
        for axis in AXES:
            variant = max((item for item in variants if item["axis"] == axis), key=lambda item: item["severity"])
            canvas = Image.new("RGB", (1200, 355), "white")
            draw = ImageDraw.Draw(canvas)
            draw.text((8, 5), f"True: {row['subclass']} | {variant['id']} | {row['relative_path']}", fill="black", font=load_font(12))
            shown = [("original input", clean), ("same corrupted input", corrupt(clean, variant))]
            for j, (title, image) in enumerate(shown):
                canvas.paste(image, (j * 260 + 18, 35))
                draw.text((j * 260 + 10, 270), title, fill="black", font=load_font(15))
            for j, arm in enumerate(("historical", "control", "stain")):
                values = probabilities[arm][variant["id"]][i]
                predicted = classes[int(values.argmax())]
                y = 55 + j * 85
                draw.text((545, y), arm, fill="black", font=load_font(20))
                draw.text((545, y + 28), f"Prediction: {predicted} | confidence: {values.max():.4f}",
                          fill="#166534" if predicted == row["subclass"] else "#991b1b", font=load_font(17))
            name = f"before_after_panels/{row['subclass']}__{axis}.png"
            canvas.save(output / name)
            index.append({"true_leaf": row["subclass"], "relative_path": row["relative_path"], "variant": variant["id"], "panel": name})
    write_csv(output / "review_index.csv", index)


def internal(args):
    config, training, output, frozen = freeze(args, "internal")
    audit_config = read_json(resolve_project_path(config["internal_audit_config"]))
    classes = read_json(resolve_project_path(config["live_config"]))["class_names"]
    taxonomy_path = resolve_project_path(read_json(resolve_project_path(config["live_config"]))["taxonomy"])
    taxonomy = read_json(taxonomy_path)["labels"]
    split = resolve_project_path(config["split_manifest"])
    require_hash(split, config["split_sha256"])
    with split.open(encoding="utf-8-sig", newline="") as handle:
        rows = sorted([row for row in csv.DictReader(handle) if row["split"] == "test"], key=lambda row: row["relative_path"])
    if len(rows) != audit_config["image_count"]:
        raise ValueError("Test count mismatch")
    root = Path(args.data_dir).resolve()
    historical_dir = Path(args.original_audit_dir).resolve()
    source_manifest = resolve_project_path(config["historical_internal_manifest"])
    require_hash(historical_dir / "hash_manifest.json", sha256_file(source_manifest))
    entries = {item["name"]: item for item in read_json(source_manifest)["artifacts"]}
    require_hash(historical_dir / "summary.json", entries["summary.json"]["sha256"])
    require_hash(historical_dir / "run_contract.json", entries["run_contract.json"]["sha256"])
    historical = read_json(historical_dir / "summary.json")
    if historical["class_names"] != classes or historical["split_sha256"] != config["split_sha256"]:
        raise ValueError("Historical evaluation labels/split mismatch")
    frozen["test_images_content_sha256"] = test_image_digest(rows, root)
    if frozen["test_images_content_sha256"] != read_json(historical_dir / "run_contract.json")["test_images_content_sha256"]:
        raise ValueError("Test image bytes differ from the historical audit")
    frozen["historical_manifest_sha256"] = sha256_file(source_manifest)
    frozen["audit_config_sha256"] = sha256_file(resolve_project_path(config["internal_audit_config"]))
    contract_hash = bind_contract(output, frozen)
    if (output / "summary.json").exists():
        verify_manifest(output)
        print("Internal comparison already complete and verified.", flush=True)
        return
    _, transform = build_transforms(config["image_size"], "none", "imagenet")
    variants = audit_config["variants"]
    truth = np.array([classes.index(row["subclass"]) for row in rows])
    results = {"historical": historical["variants"]}
    probabilities = {arm: {} for arm in ("historical", *config["arms"])}
    for variant in variants:
        parts = []
        for start in range(0, len(rows), audit_config["chunk_size"]):
            stop = min(start + audit_config["chunk_size"], len(rows))
            name = f"chunks/{variant['id']}/{start:06d}_{stop:06d}.npz"
            parts.append(load_shard(historical_dir / name, entries[name], stop - start, len(classes)))
        probabilities["historical"][variant["id"]] = np.concatenate(parts)
    for arm in config["arms"]:
        folder = output / arm
        folder.mkdir(exist_ok=True)
        progress_path = folder / "progress.json"
        progress = read_json(progress_path) if progress_path.exists() else {"run_contract_sha256": contract_hash, "arm": arm, "artifacts": {}}
        if progress["run_contract_sha256"] != contract_hash or progress["arm"] != arm:
            raise ValueError("Internal probability cache belongs to another model/contract")
        model = load_selected_model(training / arm / "best_model.pth", frozen["checkpoint_sha256"][arm], classes, config, args.device)
        results[arm] = []
        initial_state = state_digest(model)
        for variant in variants:
            values = run_variant(model, transform, rows, root, variant, len(classes), config["batch_size"], config["workers"],
                                 audit_config["chunk_size"], folder, progress)
            probabilities[arm][variant["id"]] = values
            result = evaluate_variant(values, probabilities[arm]["clean"], truth, classes, taxonomy, variant)
            results[arm].append(result)
            variant_dir = folder / "variants" / variant["id"]
            atomic_json(variant_dir / "metrics.json", result)
            save_confusion_plot(result, classes, variant_dir / "leaf_confusion_matrix.png")
            write_csv(variant_dir / "predictions.csv", [{"relative_path": row["relative_path"], "true_leaf": row["subclass"],
                      "predicted_leaf": classes[int(values[i].argmax())], "confidence": float(values[i].max())} for i, row in enumerate(rows)])
            print(f"INTERNAL {arm} {variant['id']}: accuracy={result['leaf']['accuracy']:.6f}; macro-F1={result['leaf']['macro_f1']:.6f}", flush=True)
        if state_digest(model) != initial_state:
            raise ValueError("Model tensor state changed during internal inference")
        require_hash(training / arm / "best_model.pth", frozen["checkpoint_sha256"][arm])
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()
    paired = {variant["id"]: {
        "control_vs_stain": paired_counts(probabilities["control"][variant["id"]], probabilities["stain"][variant["id"]], truth),
        "historical_vs_stain": paired_counts(probabilities["historical"][variant["id"]], probabilities["stain"][variant["id"]], truth),
    } for variant in variants}
    flat = [{"model": arm, "variant": result["variant_id"],
             **{metric: result["leaf"][metric] for metric in ("accuracy", "macro_f1", "balanced_accuracy")},
             "parent_accuracy": result["parent"]["accuracy"]} for arm, rows_results in results.items() for result in rows_results]
    write_csv(output / "comparison_metrics.csv", flat)
    plot_internal(results, output)
    render_before_after(rows, root, classes, transform, variants, probabilities, output)
    finish(output, {"status": "source_only_stain_internal_comparison_complete", "image_count": len(rows),
                    "variant_count": len(variants), "new_prediction_count": len(rows) * len(variants) * 2,
                    "checkpoints": frozen["checkpoint_sha256"], "results": results, "paired_comparison": paired,
                    "report_all_variants": True, "limitations": config["limitations"],
                    "does_not_train_or_select_a_model": True, "model_state_unchanged": True,
                    "prediction_choices": len(classes), "organ_input": False})
    print("Internal comparison complete:", output / "summary.json", flush=True)


def paired_native_rows(first, second):
    if len(first) != len(second) or any((a["relative_path"], a["true_leaf"]) != (b["relative_path"], b["true_leaf"]) for a, b in zip(first, second)):
        raise ValueError("Paired rows have different inputs")
    a = np.array([r["native_predicted_leaf"] == r["true_leaf"] for r in first])
    b = np.array([r["native_predicted_leaf"] == r["true_leaf"] for r in second])
    return {"both_correct": int((a & b).sum()), "control_only_correct": int((a & ~b).sum()),
            "stain_only_correct": int((~a & b).sum()), "both_wrong": int((~a & ~b).sum())}


def validate_lung_rows(rows, records, classes, leaves, variant):
    from evaluate_internal_robustness import validate_probabilities
    if len(rows) != len(records):
        raise ValueError("Lung chunk row count mismatch")
    for row, record in zip(rows, records):
        if (row["relative_path"], row["true_leaf"], row["patient_id"], row["variant_id"]) != (record.relative_path, record.true_leaf, record.patient_id, variant["id"]):
            raise ValueError("Lung chunk input identity mismatch")
        probability = json.loads(row["probabilities_json"])
        if set(probability) != set(classes):
            raise ValueError("Lung class set mismatch")
        values = np.array([[probability[name] for name in classes]], dtype=float)
        validate_probabilities(values, 1, len(classes))
        if row["native_predicted_leaf"] != classes[int(values.argmax())] or row["native_correct"] != (row["native_predicted_leaf"] == record.true_leaf):
            raise ValueError("Lung native argmax/correctness mismatch")
        if abs(row["native_confidence"] - values.max()) > 1e-6:
            raise ValueError("Lung confidence mismatch")
        conditional = json.loads(row["lung_probabilities_json"])
        restricted = np.array([[conditional[name] for name in leaves]])
        validate_probabilities(restricted, 1, len(leaves))
        if row["restricted_predicted_leaf"] != leaves[int(restricted.argmax())]:
            raise ValueError("Lung diagnostic argmax mismatch")


def lung_chunks(records, model, transform, classes, leaves, variant, arm, config, output, progress, contract_hash):
    from evaluate_external_lunghist700_scale_sensitivity import run_variant_inference
    rows = []
    for start in range(0, len(records), config["lung_chunk_size"]):
        batch = records[start:start+config["lung_chunk_size"]]
        name = f"{arm}/{variant['id']}/chunks/{start:04d}_{start+len(batch):04d}.json"
        path = output / name
        if name in progress["artifacts"]:
            require_hash(path, progress["artifacts"][name])
            chunk = read_json(path)
            if chunk["run_contract_sha256"] != contract_hash or chunk["arm"] != arm:
                raise ValueError("Lung chunk belongs to another contract")
            current = chunk["rows"]
            print(f"RESUME lung {arm} {variant['id']} {start}:{start+len(batch)}: skipped", flush=True)
        else:
            current = run_variant_inference(batch, model, transform, classes, leaves, variant, 16, config["workers"])
            validate_lung_rows(current, batch, classes, leaves, variant)
            atomic_json(path, {"run_contract_sha256": contract_hash, "arm": arm, "rows": current})
            progress["artifacts"][name] = sha256_file(path)
            atomic_json(output / "progress.json", progress)
            print(f"CHECKPOINT lung {arm} {variant['id']} {start+len(batch)}/{len(records)}", flush=True)
        validate_lung_rows(current, batch, classes, leaves, variant)
        rows.extend(current)
    return rows


def external(args):
    from evaluate_external_lunghist700 import load_inventory, md5_file, save_confusion_matrices, subgroup_metrics
    from evaluate_external_lunghist700_scale_sensitivity import (
        evaluate_rows, patient_cluster_bootstrap, run_variant_inference,
    )
    config, training, output, frozen = freeze(args, "external")
    external_path = resolve_project_path(config["external_audit_config"])
    external_config = read_json(external_path)
    archive = Path(args.external_archive).resolve()
    expected = external_config["dataset"]
    if archive.stat().st_size != expected["archive_size_bytes"] or md5_file(archive) != expected["archive_md5"]:
        raise ValueError("LungHist700 archive integrity failure")
    dataset_root = Path(args.external_dir).resolve()
    metadata, records = load_inventory(dataset_root, external_config)
    historical_path = resolve_project_path(config["historical_external_summary"])
    historical = read_json(historical_path)
    if sha256_file(metadata) != historical["metadata_sha256"]:
        raise ValueError("LungHist700 metadata differs from the historical audit")
    frozen.update(external_config_sha256=sha256_file(external_path), historical_summary_sha256=sha256_file(historical_path),
                  metadata_sha256=sha256_file(metadata), external_image_content_sha256=test_image_digest(
                      [{"relative_path": record.relative_path} for record in records], dataset_root))
    contract_hash = bind_contract(output, frozen)
    if (output / "summary.json").exists():
        verify_manifest(output)
        print("External comparison already complete and verified.", flush=True)
        return
    live = read_json(resolve_project_path(config["live_config"]))
    classes = live["class_names"]
    leaves = [external_config["label_mapping"][key] for key in ("aca", "nor", "scc")]
    _, transform = build_transforms(config["image_size"], "none", "imagenet")
    progress_path = output / "progress.json"
    progress = read_json(progress_path) if progress_path.exists() else {"run_contract_sha256": contract_hash, "artifacts": {}}
    if progress["run_contract_sha256"] != contract_hash:
        raise ValueError("External cache contract mismatch")
    results = {"historical": historical["variants"]}
    prediction_rows = {}
    for arm in config["arms"]:
        model = load_selected_model(training / arm / "best_model.pth", frozen["checkpoint_sha256"][arm], classes, config, args.device)
        results[arm] = []
        initial_state = state_digest(model)
        prediction_rows[arm] = {}
        for variant in external_config["view_variants"]:
            name = f"{arm}/{variant['id']}/predictions.json"
            path = output / name
            if name in progress["artifacts"]:
                require_hash(path, progress["artifacts"][name])
                rows = read_json(path)["rows"]
            else:
                rows = lung_chunks(records, model, transform, classes, leaves, variant, arm, config, output, progress, contract_hash)
                atomic_json(path, {"rows": rows})
                progress["artifacts"][name] = sha256_file(path)
                atomic_json(progress_path, progress)
            validate_lung_rows(rows, records, classes, leaves, variant)
            prediction_rows[arm][variant["id"]] = rows
            folder = path.parent
            write_csv(folder / "predictions.csv", rows)
            metric = evaluate_rows(rows, leaves)
            bootstrap = external_config["patient_cluster_bootstrap"]
            item = {"variant_id": variant["id"], "metrics": metric,
                    "subgroups": subgroup_metrics(rows, leaves),
                    "patient_cluster_bootstrap": patient_cluster_bootstrap(rows, leaves, bootstrap["replicates"], bootstrap["confidence_level"], bootstrap["seed"])}
            atomic_json(folder / "metrics.json", item)
            save_confusion_matrices(rows, classes, leaves, folder)
            results[arm].append(item)
            print(f"EXTERNAL {arm} {variant['id']}: {json.dumps(metric)}", flush=True)
        if state_digest(model) != initial_state:
            raise ValueError("Model tensor state changed during lung inference")
        require_hash(training / arm / "best_model.pth", frozen["checkpoint_sha256"][arm])
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()
    flat = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for arm, entries in results.items():
        for i, item in enumerate(entries):
            flat.append({"model": arm, "variant": item["variant_id"],
                         "native_accuracy": item["metrics"]["native_26_way"]["accuracy"],
                         "native_macro_f1": item["metrics"]["native_26_way"]["macro_f1"],
                         "lung3_accuracy": item["metrics"]["restricted_lung_3_way"]["accuracy"],
                         "lung3_macro_f1": item["metrics"]["restricted_lung_3_way"]["macro_f1"]})
        for axis, (space, metric) in zip(axes.flat, (("native_26_way", "accuracy"), ("native_26_way", "macro_f1"))):
            axis.plot(range(4), [item["metrics"][space][metric] for item in entries], marker="o", label=arm)
            axis.set(title=f"{space}: {metric}", ylim=(0, 1.02), xticks=range(4))
            axis.legend()
    fig.suptitle("All691 LungHist700 images | primary unrestricted26-way outputs")
    fig.tight_layout()
    fig.savefig(output / "external_before_after_comparison.png", dpi=170)
    plt.close(fig)
    write_csv(output / "comparison_metrics.csv", flat)
    finish(output, {"status": "source_only_stain_lunghist_comparison_complete", "image_count": len(records),
                    "patient_count": len({record.patient_id for record in records}), "results": results,
                    "paired_native": {variant["id"]: paired_native_rows(prediction_rows["control"][variant["id"]], prediction_rows["stain"][variant["id"]]) for variant in external_config["view_variants"]},
                    "primary": config["primary_evaluation"], "restricted_metrics_are_diagnostic_only": True,
                    "checkpoints": frozen["checkpoint_sha256"], "report_all_variants": True,
                    "does_not_train_or_select_a_model": True, "limitations": config["limitations"]})
    print("External comparison complete:", output / "summary.json", flush=True)


def crc(args):
    from collections import Counter
    from evaluate_external_crc7k import (
        inference_chunks, prepare_inputs, review_records, targeted_metrics, validate_dependencies,
    )
    config, training, output, frozen = freeze(args, "crc")
    dataset_config = read_json(resolve_project_path(config["crc_config"]))
    validate_dependencies(dataset_config)
    root = Path(args.crc_dir).resolve()
    archive = Path(args.crc_archive).resolve()
    records = prepare_inputs(dataset_config, archive, root)
    selected = review_records(dataset_config, records)
    frozen.update(archive_sha256=sha256_file(archive),
                  eligible_manifest_sha256=sha256_file(resolve_project_path(dataset_config["eligible_manifest"])))
    contract_hash = bind_contract(output, frozen)
    if (output / "summary.json").exists():
        verify_manifest(output)
        print("CRC comparison already complete and verified.", flush=True)
        return
    classes = read_json(resolve_project_path(config["live_config"]))["class_names"]
    targets = dataset_config["target_leaves"]
    _, transform = build_transforms(config["image_size"], "none", "imagenet")
    historical = read_json(resolve_project_path(config["historical_crc_summary"]))
    results = {"historical": {"native_26_way": historical["native_26_way_metrics"],
                               "restricted_colon_2_way_diagnostic": historical["restricted_colon_2_way_metrics"],
                               "native_predictions_outside_colon_leaves": historical["native_predictions_outside_colon_leaves"]}}
    historical_rows = read_json(resolve_project_path(Path(config["historical_crc_summary"]).with_name("predictions.json").as_posix()))["rows"]
    probabilities = {"historical": historical_rows}
    for arm in config["arms"]:
        folder = output / arm
        model = load_selected_model(training / arm / "best_model.pth", frozen["checkpoint_sha256"][arm], classes, config, args.device)
        initial_state = state_digest(model)
        arm_contract = hashlib.sha256(f"{contract_hash}|{arm}|{frozen['checkpoint_sha256'][arm]}".encode()).hexdigest()
        rows = inference_chunks(model, transform, classes, records, root, folder,
                                dataset_config, config["workers"], arm_contract)
        if state_digest(model) != initial_state:
            raise ValueError("Model tensor state changed during CRC inference")
        require_hash(training / arm / "best_model.pth", frozen["checkpoint_sha256"][arm])
        truth = [row["true_leaf"] for row in rows]
        results[arm] = {
            "native_26_way": targeted_metrics(truth, [r["native_predicted_leaf"] for r in rows], targets),
            "restricted_colon_2_way_diagnostic": targeted_metrics(truth, [r["restricted_predicted_leaf"] for r in rows], targets),
            "native_predictions_outside_colon_leaves": sum(r["native_predicted_leaf"] not in targets for r in rows),
            "model_state_unchanged": True,
        }
        atomic_json(folder / "metrics.json", results[arm])
        atomic_json(folder / "predictions.json", {"rows": rows, "class_names": classes})
        write_csv(folder / "predictions.csv", [{**r, "probabilities": json.dumps(r["probabilities"]),
                    "restricted_probabilities": json.dumps(r["restricted_probabilities"])} for r in rows])
        probabilities[arm] = rows
        print(f"CRC PRIMARY native26 {arm}: {json.dumps(results[arm]['native_26_way'])}", flush=True)
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()
    paired = paired_native_rows(probabilities["control"], probabilities["stain"])
    flat = [{"model": arm, **{key: result["native_26_way"][key] for key in ("accuracy", "macro_f1", "balanced_accuracy")},
             "outside_colon_predictions": result["native_predictions_outside_colon_leaves"]} for arm, result in results.items()]
    write_csv(output / "primary_comparison_metrics.csv", flat)
    fig, axis = plt.subplots(figsize=(8, 4.5))
    for j, key in enumerate(("accuracy", "macro_f1", "balanced_accuracy")):
        axis.bar(np.arange(3)+j*.24, [results[arm]["native_26_way"][key] for arm in results], width=.24, label=key)
    axis.set(xticks=np.arange(3)+.24, xticklabels=list(results), ylim=(0, 1.02), ylabel="Score",
             title=f"All {len(records):,} eligible CRC images | unrestricted26-way inference")
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "primary_native26_comparison.png", dpi=160)
    plt.close(fig)
    by_arm = {arm: {r["relative_path"]: r for r in rows} for arm, rows in probabilities.items()}
    review_index = []
    for i, record in enumerate(selected, start=1):
        path = record["relative_path"]
        image_path = (root / path).resolve()
        if not image_path.is_relative_to(root):
            raise ValueError("Unsafe review path")
        canvas = Image.new("RGB", (1300, 350), "white")
        draw = ImageDraw.Draw(canvas)
        with Image.open(image_path) as image:
            canvas.paste(image.convert("RGB").resize((280, 280), Image.Resampling.BILINEAR), (12, 45))
        draw.text((12, 8), f"Known label: {record['mapped_leaf']} | frozen review sample {i:02d}", font=load_font(18), fill="black")
        for j, arm in enumerate(("historical", *config["arms"])):
            row = by_arm[arm][path]
            y = 55+j*85
            draw.text((320, y), arm, font=load_font(20), fill="black")
            draw.text((320, y+28), f"Native26 prediction: {row['native_predicted_leaf']} | confidence: {row['native_confidence']:.4f}",
                      font=load_font(18), fill="#166534" if row["native_predicted_leaf"] == record["mapped_leaf"] else "#991b1b")
        name = f"review_panels/sample_{i:02d}.png"
        (output / name).parent.mkdir(exist_ok=True)
        canvas.save(output / name)
        review_index.append({"relative_path": path, "true_leaf": record["mapped_leaf"], "panel": name})
    write_csv(output / "review_index.csv", review_index)
    finish(output, {"status": "source_only_stain_crc_comparison_complete", "image_count": len(records),
                    "leaf_counts": dict(Counter(r["mapped_leaf"] for r in records)),
                    "excluded_image_count": dataset_config["dataset"]["excluded_image_count"],
                    "primary": config["primary_evaluation"], "results": results,
                    "paired_native_control_vs_stain": paired, "checkpoints": frozen["checkpoint_sha256"],
                    "does_not_train_or_select_a_model": True, "organ_input": False,
                    "conditional_metrics_are_diagnostic_only": True, "all_eligible_images_retained": True,
                    "limitations": config["limitations"]+dataset_config["limitations"]})
    print("CRC comparison complete:", output / "summary.json", flush=True)


def preflight(args):
    config, training, output, frozen = freeze(args, "preflight")
    bind_contract(output, frozen)
    classes = read_json(resolve_project_path(config["live_config"]))["class_names"]
    for arm in config["arms"]:
        model = load_selected_model(training / arm / "best_model.pth", frozen["checkpoint_sha256"][arm], classes, config, args.device)
        del model
    if args.device == "cuda":
        torch.cuda.empty_cache()
    report = {"status": "source_only_stain_comparison_preflight_complete",
              "does_not_train_or_select_a_model": True, "image_inference_started": False,
              "prediction_choices": len(classes), "organ_input": False,
              "selected_checkpoint_bytes_verified": frozen["checkpoint_sha256"],
              "training_evidence_verified": True, "internal_images": 19500, "internal_conditions": 16,
              "crc_images": 1974, "lung_images": 691, "lung_variants": 4,
              "environment": frozen["environment"], "training_environment": frozen["training_environment"],
              "external_archives_or_original_dataset_required_for_this_preflight": False}
    atomic_json(output / "preflight_report.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preflight", "internal", "external", "crc"), required=True)
    parser.add_argument("--training-dir", required=True)
    parser.add_argument("--data-dir")
    parser.add_argument("--original-audit-dir")
    parser.add_argument("--external-dir")
    parser.add_argument("--external-archive")
    parser.add_argument("--crc-dir")
    parser.add_argument("--crc-archive")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.stage == "internal" and (not args.data_dir or not args.original_audit_dir):
        parser.error("Internal comparison needs --data-dir and --original-audit-dir")
    if args.stage == "external" and (not args.external_dir or not args.external_archive):
        parser.error("Lung comparison needs --external-dir and --external-archive")
    if args.stage == "crc" and (not args.crc_dir or not args.crc_archive):
        parser.error("CRC comparison needs --crc-dir and --crc-archive")
    {"preflight": preflight, "internal": internal, "external": external, "crc": crc}[args.stage](args)


if __name__ == "__main__":
    main()
