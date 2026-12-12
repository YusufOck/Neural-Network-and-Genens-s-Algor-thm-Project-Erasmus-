from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

from evaluate_external_lunghist700 import (
    ExternalRecord,
    load_font,
    load_inventory,
    save_confusion_matrices,
    subgroup_metrics,
    targeted_metrics,
    validate_frozen_inputs,
    write_csv,
)
from predict_image import load_runtime, read_json, resolve_project_path
from training_support import sha256_file


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "external_lunghist700_scale_sensitivity_v2.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a frozen, no-training LungHist700 scale/preprocessing sensitivity audit "
            "for the fixed 26-leaf ResNet18 checkpoint."
        )
    )
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--confirm-full-run")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.workers < 0:
        parser.error("--workers cannot be negative")
    return args


def center_square(image: Image.Image) -> Image.Image:
    width, height = image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return image.crop((left, top, left + side, top + side))


def fixed_five_crops(image: Image.Image, crop_size: int) -> list[Image.Image]:
    width, height = image.size
    if width < crop_size or height < crop_size:
        raise ValueError(
            f"Image {width}x{height} is smaller than the frozen {crop_size}x{crop_size} crop"
        )
    right = width - crop_size
    bottom = height - crop_size
    center_left = right // 2
    center_top = bottom // 2
    coordinates = [
        (0, 0),
        (right, 0),
        (0, bottom),
        (right, bottom),
        (center_left, center_top),
    ]
    if len(set(coordinates)) != 5:
        raise ValueError("Frozen five-crop coordinates are not unique for this image")
    return [
        image.crop((left, top, left + crop_size, top + crop_size))
        for left, top in coordinates
    ]


def build_variant_views(image: Image.Image, variant: dict[str, Any]) -> list[Image.Image]:
    variant_id = str(variant["id"])
    if variant_id == "direct_resize_224":
        views = [image]
    elif variant_id == "center_square_1200":
        views = [center_square(image)]
    elif variant_id == "five_crop_768_mean_logits":
        views = fixed_five_crops(image, int(variant["crop_size"]))
    elif variant_id == "full_plus_five_crop_768_mean_logits":
        views = [image, *fixed_five_crops(image, int(variant["crop_size"]))]
    else:
        raise ValueError(f"Unsupported frozen view variant: {variant_id}")
    if len(views) != int(variant["view_count"]):
        raise ValueError(f"View-count contract failed for {variant_id}")
    return views


class MultiViewExternalDataset(Dataset):
    def __init__(
        self,
        records: Sequence[ExternalRecord],
        transform: Any,
        variant: dict[str, Any],
    ) -> None:
        self.records = list(records)
        self.transform = transform
        self.variant = dict(variant)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.records[index].image_path) as opened:
            image = opened.convert("RGB")
        views = build_variant_views(image, self.variant)
        tensors = [self.transform(view) for view in views]
        return torch.stack(tensors, dim=0), index


def run_variant_inference(
    records: Sequence[ExternalRecord],
    model: torch.nn.Module,
    transform: Any,
    class_names: Sequence[str],
    target_leaves: Sequence[str],
    variant: dict[str, Any],
    batch_size: int,
    workers: int,
) -> list[dict[str, Any]]:
    dataset = MultiViewExternalDataset(records, transform, variant)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=next(model.parameters()).device.type == "cuda",
    )
    device = next(model.parameters()).device
    target_indices = torch.tensor(
        [class_names.index(name) for name in target_leaves], device=device
    )
    rows: list[dict[str, Any]] = []
    processed = 0
    with torch.inference_mode():
        for inputs, record_indices in loader:
            batch, view_count, channels, height, width = inputs.shape
            flat_inputs = inputs.reshape(batch * view_count, channels, height, width)
            flat_logits = model(flat_inputs.to(device, non_blocking=True))
            logits = flat_logits.reshape(batch, view_count, len(class_names)).mean(dim=1)
            probabilities = torch.softmax(logits, dim=1)
            native_confidence, native_indices = probabilities.max(dim=1)
            restricted_logits = logits.index_select(1, target_indices)
            restricted_probabilities = torch.softmax(restricted_logits, dim=1)
            restricted_confidence, restricted_indices = restricted_probabilities.max(dim=1)
            for offset, record_index in enumerate(record_indices.tolist()):
                record = records[record_index]
                native_index = int(native_indices[offset].item())
                restricted_index = int(restricted_indices[offset].item())
                vector = probabilities[offset].detach().cpu().tolist()
                target_vector = restricted_probabilities[offset].detach().cpu().tolist()
                rows.append(
                    {
                        "variant_id": str(variant["id"]),
                        "view_count": int(variant["view_count"]),
                        "relative_path": record.relative_path,
                        "image_id": record.image_id,
                        "patient_id": record.patient_id,
                        "superclass": record.superclass,
                        "subclass": record.subclass,
                        "differentiation": record.differentiation,
                        "resolution": record.resolution,
                        "true_leaf": record.true_leaf,
                        "native_predicted_leaf": class_names[native_index],
                        "native_confidence": float(native_confidence[offset].item()),
                        "native_correct": class_names[native_index] == record.true_leaf,
                        "restricted_predicted_leaf": target_leaves[restricted_index],
                        "restricted_confidence": float(restricted_confidence[offset].item()),
                        "restricted_correct": target_leaves[restricted_index] == record.true_leaf,
                        "lung_probabilities_json": json.dumps(
                            dict(zip(target_leaves, target_vector, strict=True)),
                            separators=(",", ":"),
                        ),
                        "probabilities_json": json.dumps(
                            dict(zip(class_names, vector, strict=True)),
                            separators=(",", ":"),
                        ),
                    }
                )
            processed += len(record_indices)
            print(f"{variant['id']}: {processed}/{len(records)}")
    return rows


def evaluate_rows(
    rows: Sequence[dict[str, Any]], target_leaves: Sequence[str]
) -> dict[str, Any]:
    true_labels = [str(row["true_leaf"]) for row in rows]
    native = targeted_metrics(
        true_labels,
        [str(row["native_predicted_leaf"]) for row in rows],
        target_leaves,
    )
    restricted = targeted_metrics(
        true_labels,
        [str(row["restricted_predicted_leaf"]) for row in rows],
        target_leaves,
    )
    return {"native_26_way": native, "restricted_lung_3_way": restricted}


def check_baseline_gate(metrics: dict[str, Any], gate: dict[str, Any]) -> dict[str, Any]:
    tolerance = float(gate["absolute_tolerance"])
    observed = {
        "native_accuracy": float(metrics["native_26_way"]["accuracy"]),
        "native_macro_f1": float(metrics["native_26_way"]["macro_f1"]),
        "restricted_accuracy": float(metrics["restricted_lung_3_way"]["accuracy"]),
        "restricted_macro_f1": float(metrics["restricted_lung_3_way"]["macro_f1"]),
    }
    differences = {
        name: abs(value - float(gate[name])) for name, value in observed.items()
    }
    return {
        "passed": all(difference <= tolerance for difference in differences.values()),
        "absolute_tolerance": tolerance,
        "observed": observed,
        "expected": {name: float(gate[name]) for name in observed},
        "absolute_differences": differences,
    }


def patient_cluster_bootstrap(
    rows: Sequence[dict[str, Any]],
    target_leaves: Sequence[str],
    replicates: int,
    confidence_level: float,
    seed: int,
) -> list[dict[str, Any]]:
    patient_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        patient_rows[str(row["patient_id"])].append(row)
    patients = sorted(patient_rows)
    rng = random.Random(seed)
    spaces = {
        "native_26_way": "native_predicted_leaf",
        "restricted_lung_3_way": "restricted_predicted_leaf",
    }
    samples: dict[tuple[str, str], list[float]] = defaultdict(list)
    for _ in range(replicates):
        sampled_patients = [rng.choice(patients) for _ in patients]
        sampled_rows = [row for patient in sampled_patients for row in patient_rows[patient]]
        true_labels = [str(row["true_leaf"]) for row in sampled_rows]
        for space, prediction_field in spaces.items():
            metrics = targeted_metrics(
                true_labels,
                [str(row[prediction_field]) for row in sampled_rows],
                target_leaves,
            )
            for metric in ("accuracy", "macro_f1", "balanced_accuracy"):
                samples[(space, metric)].append(float(metrics[metric]))
    alpha = 1.0 - confidence_level
    point = evaluate_rows(rows, target_leaves)
    results: list[dict[str, Any]] = []
    for space in spaces:
        for metric in ("accuracy", "macro_f1", "balanced_accuracy"):
            values = np.asarray(samples[(space, metric)], dtype=np.float64)
            results.append(
                {
                    "evaluation_space": space,
                    "metric": metric,
                    "estimate": float(point[space][metric]),
                    "lower": float(np.quantile(values, alpha / 2.0)),
                    "upper": float(np.quantile(values, 1.0 - alpha / 2.0)),
                    "replicates": replicates,
                    "confidence_level": confidence_level,
                    "sampling_unit": "patient_id",
                    "unique_patient_count": len(patients),
                }
            )
    return results


def save_comparison_plot(
    variant_metrics: Sequence[dict[str, Any]], output_path: Path
) -> None:
    labels = [str(item["variant_id"]) for item in variant_metrics]
    x = np.arange(len(labels))
    width = 0.19
    series = [
        ("Native accuracy", [item["metrics"]["native_26_way"]["accuracy"] for item in variant_metrics]),
        ("Native macro-F1", [item["metrics"]["native_26_way"]["macro_f1"] for item in variant_metrics]),
        ("Lung-3 accuracy", [item["metrics"]["restricted_lung_3_way"]["accuracy"] for item in variant_metrics]),
        ("Lung-3 macro-F1", [item["metrics"]["restricted_lung_3_way"]["macro_f1"] for item in variant_metrics]),
    ]
    fig, axis = plt.subplots(figsize=(13.5, 6.0))
    offsets = (-1.5, -0.5, 0.5, 1.5)
    for offset, (name, values) in zip(offsets, series, strict=True):
        bars = axis.bar(x + offset * width, values, width, label=name)
        axis.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    axis.set_ylim(0.0, 1.0)
    axis.set_ylabel("Score")
    axis.set_xticks(x, labels, rotation=18, ha="right")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def selected_review_indices(
    rows: Sequence[dict[str, Any]],
    target_leaves: Sequence[str],
    samples_per_class: int,
    seed: int,
) -> list[int]:
    by_leaf: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_leaf[str(row["true_leaf"])].append(index)
    rng = random.Random(seed)
    selected: list[int] = []
    for leaf in target_leaves:
        candidates = sorted(by_leaf[leaf], key=lambda index: rows[index]["relative_path"])
        selected.extend(sorted(rng.sample(candidates, samples_per_class)))
    return selected


def save_variant_contact_sheet(
    records: Sequence[ExternalRecord],
    rows_by_variant: dict[str, Sequence[dict[str, Any]]],
    target_leaves: Sequence[str],
    variants: Sequence[dict[str, Any]],
    samples_per_class: int,
    seed: int,
    output_path: Path,
) -> list[str]:
    baseline_id = str(variants[0]["id"])
    baseline_rows = rows_by_variant[baseline_id]
    selected = selected_review_indices(
        baseline_rows, target_leaves, samples_per_class, seed
    )
    tile_width, image_height, text_height = 500, 330, 170
    columns = 3
    row_count = math.ceil(len(selected) / columns)
    canvas = Image.new(
        "RGB", (columns * tile_width, row_count * (image_height + text_height)), "white"
    )
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(16)
    small_font = load_font(12)
    selected_paths: list[str] = []
    for position, selected_index in enumerate(selected):
        record = records[selected_index]
        with Image.open(record.image_path) as opened:
            image = opened.convert("RGB")
        image.thumbnail((tile_width - 12, image_height - 12), Image.Resampling.LANCZOS)
        column = position % columns
        row_index = position // columns
        x = column * tile_width
        y = row_index * (image_height + text_height)
        canvas.paste(
            image,
            (x + (tile_width - image.width) // 2, y + (image_height - image.height) // 2),
        )
        baseline = baseline_rows[selected_index]
        text_y = y + image_height + 2
        draw.text(
            (x + 7, text_y),
            f"True: {baseline['true_leaf']} | {baseline['resolution']} | "
            f"{baseline['differentiation']} | patient {baseline['patient_id']}",
            fill="#111827",
            font=title_font,
        )
        for line, variant in enumerate(variants, start=1):
            result = rows_by_variant[str(variant["id"])][selected_index]
            native_mark = "OK" if result["native_correct"] else "X"
            lung_mark = "OK" if result["restricted_correct"] else "X"
            draw.text(
                (x + 7, text_y + 25 * line),
                f"{variant['id']}: N={result['native_predicted_leaf']}({native_mark}) | "
                f"L3={result['restricted_predicted_leaf']}({lung_mark})",
                fill="#166534" if result["restricted_correct"] else "#991b1b",
                font=small_font,
            )
        selected_paths.append(str(baseline["relative_path"]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=94)
    return selected_paths


def recursive_hash_manifest(output_dir: Path) -> dict[str, Any]:
    artifacts = []
    for path in sorted(output_dir.rglob("*")):
        if not path.is_file() or path.name == "hash_manifest.json":
            continue
        artifacts.append(
            {
                "name": path.relative_to(output_dir).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    payload = {"schema_version": 1, "artifact_count": len(artifacts), "artifacts": artifacts}
    (output_dir / "hash_manifest.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir).resolve()
    archive_path = Path(args.archive).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    config_path = Path(args.config).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config = read_json(config_path)
    if not bool(config.get("does_not_train_or_change_weights")):
        raise ValueError("Scale sensitivity contract must forbid training and weight changes")
    if config["reporting_contract"]["selection_rule"] != "none_report_all_variants":
        raise ValueError("Frozen reporting contract must require all variants")

    frozen_inputs = validate_frozen_inputs(
        archive_path, checkpoint_path, config_path, config
    )
    metadata_path, records = load_inventory(dataset_dir, config)
    live_config_path = resolve_project_path(config["model"]["live_demo_config"])
    model, transform, class_names, _taxonomy, runtime_metadata = load_runtime(
        checkpoint_path, live_config_path, args.device
    )
    target_leaves = [config["label_mapping"][name] for name in ("aca", "nor", "scc")]
    variants = list(config["view_variants"])
    if [variant["id"] for variant in variants] != [
        "direct_resize_224",
        "center_square_1200",
        "five_crop_768_mean_logits",
        "full_plus_five_crop_768_mean_logits",
    ]:
        raise ValueError("Frozen view-variant order or identity changed")

    preflight = {
        "schema_version": 1,
        "status": "lunghist700_scale_sensitivity_v2_preflight_complete",
        "does_not_train_or_change_weights": True,
        "does_not_select_or_replace_the_model": True,
        **frozen_inputs,
        "metadata_sha256": sha256_file(metadata_path),
        "image_count": len(records),
        "patient_count": len({record.patient_id for record in records}),
        "resolution_counts": dict(sorted(Counter(record.resolution for record in records).items())),
        "variant_ids": [str(variant["id"]) for variant in variants],
        "variant_view_counts": {
            str(variant["id"]): int(variant["view_count"]) for variant in variants
        },
        "device": runtime_metadata["device"],
        "authorization_token": config["authorization_token"],
    }
    (output_dir / "preflight_report.json").write_text(
        json.dumps(preflight, indent=2), encoding="utf-8"
    )
    print(json.dumps(preflight, indent=2))
    if args.preflight_only:
        print("Controlled stop after preflight; no LungHist700 image was opened for inference.")
        return
    if args.confirm_full_run != config["authorization_token"]:
        raise ValueError("Full sensitivity audit is locked; authorization token is missing")
    if (output_dir / "summary.json").exists():
        raise FileExistsError("Completed v2 summary will not be overwritten")

    rows_by_variant: dict[str, list[dict[str, Any]]] = {}
    variant_metrics: list[dict[str, Any]] = []

    baseline_variant = variants[0]
    baseline_rows = run_variant_inference(
        records,
        model,
        transform,
        class_names,
        target_leaves,
        baseline_variant,
        args.batch_size,
        args.workers,
    )
    baseline_metrics = evaluate_rows(baseline_rows, target_leaves)
    baseline_gate = check_baseline_gate(
        baseline_metrics, config["baseline_reproduction_gate"]
    )
    (output_dir / "baseline_reproduction_gate.json").write_text(
        json.dumps(baseline_gate, indent=2), encoding="utf-8"
    )
    if not baseline_gate["passed"]:
        raise RuntimeError(
            "Direct-resize v1 baseline was not reproduced; new variants were not run"
        )
    rows_by_variant[str(baseline_variant["id"])] = baseline_rows
    variant_metrics.append(
        {"variant_id": str(baseline_variant["id"]), "metrics": baseline_metrics}
    )

    for variant in variants[1:]:
        variant_rows = run_variant_inference(
            records,
            model,
            transform,
            class_names,
            target_leaves,
            variant,
            args.batch_size,
            args.workers,
        )
        rows_by_variant[str(variant["id"])] = variant_rows
        variant_metrics.append(
            {"variant_id": str(variant["id"]), "metrics": evaluate_rows(variant_rows, target_leaves)}
        )

    all_rows = [
        row for variant in variants for row in rows_by_variant[str(variant["id"])]
    ]
    write_csv(output_dir / "predictions_all_variants.csv", all_rows)

    subgroup_rows: list[dict[str, Any]] = []
    bootstrap_rows: list[dict[str, Any]] = []
    bootstrap_config = config["patient_cluster_bootstrap"]
    for variant in variants:
        variant_id = str(variant["id"])
        for row in subgroup_metrics(rows_by_variant[variant_id], target_leaves):
            subgroup_rows.append({"variant_id": variant_id, **row})
        for row in patient_cluster_bootstrap(
            rows_by_variant[variant_id],
            target_leaves,
            int(bootstrap_config["replicates"]),
            float(bootstrap_config["confidence_level"]),
            int(bootstrap_config["seed"]),
        ):
            bootstrap_rows.append({"variant_id": variant_id, **row})
        confusion_dir = output_dir / "confusion_matrices" / variant_id
        confusion_dir.mkdir(parents=True, exist_ok=True)
        save_confusion_matrices(
            rows_by_variant[variant_id], class_names, target_leaves, confusion_dir
        )
    write_csv(output_dir / "subgroup_metrics_all_variants.csv", subgroup_rows)
    write_csv(output_dir / "patient_cluster_bootstrap.csv", bootstrap_rows)
    save_comparison_plot(variant_metrics, output_dir / "variant_metric_comparison.png")
    review_paths = save_variant_contact_sheet(
        records,
        rows_by_variant,
        target_leaves,
        variants,
        int(config["review_sampling"]["samples_per_true_class"]),
        int(config["seed"]),
        output_dir / "seeded_variant_review_contact_sheet.jpg",
    )

    summary = {
        "schema_version": 1,
        "status": "lunghist700_scale_sensitivity_v2_complete",
        "experiment_type": config["experiment_type"],
        "post_hoc_sensitivity_followup": True,
        "does_not_train_or_change_weights": True,
        "does_not_select_or_replace_the_model": True,
        **frozen_inputs,
        "metadata_sha256": sha256_file(metadata_path),
        "image_count": len(records),
        "patient_count": len({record.patient_id for record in records}),
        "variant_count": len(variants),
        "prediction_row_count": len(all_rows),
        "baseline_reproduction_gate": baseline_gate,
        "variants": variant_metrics,
        "patient_cluster_bootstrap": bootstrap_rows,
        "seeded_review_relative_paths": review_paths,
        "reporting_contract": config["reporting_contract"],
        "limitations": config["limitations"],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    manifest = recursive_hash_manifest(output_dir)
    print(json.dumps(summary, indent=2))
    print(
        f"Artifact manifest: {output_dir / 'hash_manifest.json'} "
        f"({manifest['artifact_count']} files)"
    )


if __name__ == "__main__":
    main()
