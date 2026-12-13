"""Evaluate validation-selected control/robust checkpoints and the historical baseline."""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw

from evaluate_internal_robustness import (
    AXES, atomic_json, corrupt, evaluate_variant, load_shard, require_hash, run_variant,
    runtime_environment, save_confusion_plot, selected_review_rows, test_image_digest,
    verify_manifest, write_csv,
)
from predict_image import load_font, read_json, resolve_project_path
from train import build_model, build_transforms
from train_controlled_robustness import DEFAULT_CONFIG
from training_support import sha256_file

ROOT = Path(__file__).resolve().parents[1]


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
    summary = read_json(training / "training_summary.json")
    if summary["status"] != "controlled_robustness_training_complete" or not summary["ready_for_comparison"]:
        raise ValueError("Both arms must complete with an eligible validation-selected checkpoint")
    require_hash(training / "training_contract.json", summary["training_contract_sha256"])
    contract = read_json(training / "training_contract.json")
    if contract["config_sha256"] != sha256_file(config_path):
        raise ValueError("Training configuration changed")
    if contract["environment"] != runtime_environment(args.device):
        raise ValueError("Comparison environment differs from the frozen training environment")
    for relative, expected in contract["dependencies"].items():
        require_hash(ROOT / relative, expected)
    selected = {}
    for arm in config["arms"]:
        selected[arm] = summary["arms"][arm]["checkpoint_sha256"]
        require_hash(training / arm / "best_model.pth", selected[arm])
    output = training / "comparison" / stage
    output.mkdir(parents=True, exist_ok=True)
    frozen = {"training_summary_sha256": sha256_file(training / "training_summary.json"),
              "checkpoint_sha256": selected, "config_sha256": sha256_file(config_path),
              "comparison_code_sha256": sha256_file(Path(__file__)),
              "environment": runtime_environment(args.device), "stage": stage}
    frozen["comparison_dependencies"] = {name: sha256_file(ROOT / name) for name in (
        "src/evaluate_external_lunghist700.py", "src/evaluate_external_lunghist700_scale_sensitivity.py")}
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
            for j, arm in enumerate(("historical", "control", "robust")):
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
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()
    paired = {variant["id"]: {
        "control_vs_robust": paired_counts(probabilities["control"][variant["id"]], probabilities["robust"][variant["id"]], truth),
        "historical_vs_robust": paired_counts(probabilities["historical"][variant["id"]], probabilities["robust"][variant["id"]], truth),
    } for variant in variants}
    flat = [{"model": arm, "variant": result["variant_id"],
             **{metric: result["leaf"][metric] for metric in ("accuracy", "macro_f1", "balanced_accuracy")},
             "parent_accuracy": result["parent"]["accuracy"]} for arm, rows_results in results.items() for result in rows_results]
    write_csv(output / "comparison_metrics.csv", flat)
    plot_internal(results, output)
    render_before_after(rows, root, classes, transform, variants, probabilities, output)
    finish(output, {"status": "controlled_robustness_internal_comparison_complete", "image_count": len(rows),
                    "variant_count": len(variants), "new_prediction_count": len(rows) * len(variants) * 2,
                    "checkpoints": frozen["checkpoint_sha256"], "results": results, "paired_comparison": paired,
                    "report_all_variants": True, "limitations": config["limitations"]})
    print("Internal comparison complete:", output / "summary.json", flush=True)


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
    for arm in config["arms"]:
        model = load_selected_model(training / arm / "best_model.pth", frozen["checkpoint_sha256"][arm], classes, config, args.device)
        results[arm] = []
        for variant in external_config["view_variants"]:
            name = f"{arm}/{variant['id']}/predictions.json"
            path = output / name
            if name in progress["artifacts"]:
                require_hash(path, progress["artifacts"][name])
                rows = read_json(path)["rows"]
            else:
                rows = run_variant_inference(records, model, transform, classes, leaves, variant, 16, config["workers"])
                atomic_json(path, {"rows": rows})
                progress["artifacts"][name] = sha256_file(path)
                atomic_json(progress_path, progress)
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
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()
    flat = []
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for arm, entries in results.items():
        for i, item in enumerate(entries):
            flat.append({"model": arm, "variant": item["variant_id"],
                         "native_accuracy": item["metrics"]["native_26_way"]["accuracy"],
                         "native_macro_f1": item["metrics"]["native_26_way"]["macro_f1"],
                         "lung3_accuracy": item["metrics"]["restricted_lung_3_way"]["accuracy"],
                         "lung3_macro_f1": item["metrics"]["restricted_lung_3_way"]["macro_f1"]})
        for axis, (space, metric) in zip(axes.flat, (("native_26_way", "accuracy"), ("native_26_way", "macro_f1"),
                                                   ("restricted_lung_3_way", "accuracy"), ("restricted_lung_3_way", "macro_f1"))):
            axis.plot(range(4), [item["metrics"][space][metric] for item in entries], marker="o", label=arm)
            axis.set(title=f"{space}: {metric}", ylim=(0, 1.02), xticks=range(4))
            axis.legend()
    fig.tight_layout()
    fig.savefig(output / "external_before_after_comparison.png", dpi=170)
    plt.close(fig)
    write_csv(output / "comparison_metrics.csv", flat)
    finish(output, {"status": "controlled_robustness_external_comparison_complete", "image_count": len(records),
                    "patient_count": len({record.patient_id for record in records}), "results": results,
                    "checkpoints": frozen["checkpoint_sha256"], "report_all_variants": True,
                    "does_not_train_or_select_a_model": True, "limitations": config["limitations"]})
    print("External comparison complete:", output / "summary.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("internal", "external"), required=True)
    parser.add_argument("--training-dir", required=True)
    parser.add_argument("--data-dir")
    parser.add_argument("--original-audit-dir")
    parser.add_argument("--external-dir")
    parser.add_argument("--external-archive")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.stage == "internal":
        if not args.data_dir or not args.original_audit_dir:
            parser.error("Internal comparison needs --data-dir and --original-audit-dir")
        internal(args)
    else:
        if not args.external_dir or not args.external_archive:
            parser.error("External comparison needs --external-dir and --external-archive")
        external(args)


if __name__ == "__main__":
    main()
