from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Dataset

from predict_image import load_runtime, read_json, resolve_project_path
from training_support import sha256_file


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "external_lunghist700_v1.json"


@dataclass(frozen=True)
class ExternalRecord:
    image_path: Path
    relative_path: str
    image_id: str
    patient_id: str
    superclass: str
    subclass: str
    resolution: str
    true_leaf: str

    @property
    def differentiation(self) -> str:
        return self.subclass if self.subclass else "normal"


class ExternalDataset(Dataset):
    def __init__(self, records: Sequence[ExternalRecord], transform: Any) -> None:
        self.records = list(records)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        record = self.records[index]
        with Image.open(record.image_path) as opened:
            image = opened.convert("RGB")
        return self.transform(image), index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the frozen 26-leaf ResNet18 on LungHist700 without training, "
            "fine-tuning or checkpoint selection."
        )
    )
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.workers < 0:
        parser.error("--workers cannot be negative")
    return args


def md5_file(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_cell(value: str | None) -> str:
    if value is None:
        return ""
    value = str(value).strip()
    return "" if value.lower() in {"nan", "none", "null"} else value


def normalize_identifier(value: str | None) -> str:
    value = normalize_cell(value)
    return value[:-2] if value.endswith(".0") and value[:-2].isdigit() else value


def locate_metadata(dataset_dir: Path) -> Path:
    candidates = sorted(dataset_dir.rglob("data.csv"))
    if len(candidates) != 1:
        raise ValueError(
            f"Expected exactly one LungHist700 data.csv, found {len(candidates)}: "
            f"{[str(path) for path in candidates]}"
        )
    return candidates[0]


def expected_image_path(metadata_path: Path, row: dict[str, str]) -> Path:
    superclass = normalize_cell(row.get("superclass"))
    subclass = normalize_cell(row.get("subclass"))
    resolution = normalize_cell(row.get("resolution"))
    image_id = normalize_identifier(row.get("image_id"))
    class_slug = superclass if not subclass else f"{superclass}_{subclass}"
    filename = f"{class_slug}_{resolution}_{image_id}.jpg"
    return metadata_path.parent / "images" / class_slug / filename


def load_inventory(dataset_dir: Path, config: dict[str, Any]) -> tuple[Path, list[ExternalRecord]]:
    metadata_path = locate_metadata(dataset_dir)
    required = {"image_id", "patient_id", "superclass", "subclass", "resolution"}
    mapping = dict(config["label_mapping"])
    records: list[ExternalRecord] = []
    with metadata_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        missing = sorted(required - fields)
        if missing:
            raise ValueError(f"LungHist700 metadata columns missing: {missing}")
        for row_number, row in enumerate(reader, start=2):
            superclass = normalize_cell(row.get("superclass"))
            if superclass not in mapping:
                raise ValueError(
                    f"Unsupported superclass at metadata row {row_number}: {superclass!r}"
                )
            image_path = expected_image_path(metadata_path, row).resolve()
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Metadata image missing at row {row_number}: {image_path}"
                )
            records.append(
                ExternalRecord(
                    image_path=image_path,
                    relative_path=image_path.relative_to(dataset_dir.resolve()).as_posix(),
                    image_id=normalize_identifier(row.get("image_id")),
                    patient_id=normalize_identifier(row.get("patient_id")),
                    superclass=superclass,
                    subclass=normalize_cell(row.get("subclass")),
                    resolution=normalize_cell(row.get("resolution")),
                    true_leaf=mapping[superclass],
                )
            )
    validate_inventory(records, config)
    return metadata_path, records


def validate_inventory(records: Sequence[ExternalRecord], config: dict[str, Any]) -> None:
    dataset_config = config["dataset"]
    expected_images = int(dataset_config["expected_image_count"])
    if len(records) != expected_images:
        raise ValueError(f"Image count mismatch: {len(records)} != {expected_images}")
    if len({record.relative_path for record in records}) != len(records):
        raise ValueError("Duplicate relative image paths in LungHist700 inventory")
    # Official LungHist700 metadata reuses image_id across class/magnification rows.
    # The unique row key is the full relative image path, which is checked above.
    patient_count = len({record.patient_id for record in records})
    if patient_count != int(dataset_config["expected_patient_count"]):
        raise ValueError(
            f"Patient count mismatch: {patient_count} != "
            f"{dataset_config['expected_patient_count']}"
        )
    actual_resolution = Counter(record.resolution for record in records)
    expected_resolution = Counter(
        {key: int(value) for key, value in dataset_config["expected_resolution_counts"].items()}
    )
    if actual_resolution != expected_resolution:
        raise ValueError(
            f"Resolution counts mismatch: {dict(actual_resolution)} != "
            f"{dict(expected_resolution)}"
        )
    actual_superclass = Counter(record.superclass for record in records)
    expected_superclass = Counter(
        {key: int(value) for key, value in dataset_config["expected_superclass_counts"].items()}
    )
    if actual_superclass != expected_superclass:
        raise ValueError(
            f"Superclass counts mismatch: {dict(actual_superclass)} != "
            f"{dict(expected_superclass)}"
        )


def targeted_metrics(
    true_labels: Sequence[str],
    predicted_labels: Sequence[str],
    expected_labels: Sequence[str],
) -> dict[str, Any]:
    if not true_labels or len(true_labels) != len(predicted_labels):
        raise ValueError("Metrics require non-empty, equal-length label sequences")
    expected = list(expected_labels)
    if set(true_labels) - set(expected):
        raise ValueError("True labels contain values outside the declared evaluation labels")
    per_class: dict[str, dict[str, float | int]] = {}
    recalls: list[float] = []
    f1_values: list[float] = []
    for label in expected:
        tp = sum(t == label and p == label for t, p in zip(true_labels, predicted_labels))
        fp = sum(t != label and p == label for t, p in zip(true_labels, predicted_labels))
        fn = sum(t == label and p != label for t, p in zip(true_labels, predicted_labels))
        support = sum(t == label for t in true_labels)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "support": support,
            "true_positive": tp,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        if support:
            recalls.append(recall)
            f1_values.append(f1)
    return {
        "support": len(true_labels),
        "accuracy": sum(t == p for t, p in zip(true_labels, predicted_labels))
        / len(true_labels),
        "macro_f1": sum(f1_values) / len(f1_values),
        "balanced_accuracy": sum(recalls) / len(recalls),
        "per_class": per_class,
    }


def subgroup_metrics(rows: Sequence[dict[str, Any]], expected_labels: Sequence[str]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for field in ("resolution", "differentiation"):
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            groups[str(row[field])].append(row)
        for value in sorted(groups):
            group = groups[value]
            true_labels = [str(row["true_leaf"]) for row in group]
            available = [label for label in expected_labels if label in set(true_labels)]
            native = targeted_metrics(
                true_labels,
                [str(row["native_predicted_leaf"]) for row in group],
                available,
            )
            restricted = targeted_metrics(
                true_labels,
                [str(row["restricted_predicted_leaf"]) for row in group],
                available,
            )
            results.append(
                {
                    "group": field,
                    "value": value,
                    "support": len(group),
                    "native_accuracy": native["accuracy"],
                    "native_macro_f1": native["macro_f1"],
                    "restricted_accuracy": restricted["accuracy"],
                    "restricted_macro_f1": restricted["macro_f1"],
                }
            )
    return results


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_inference(
    records: Sequence[ExternalRecord],
    model: torch.nn.Module,
    transform: Any,
    class_names: Sequence[str],
    target_leaves: Sequence[str],
    batch_size: int,
    workers: int,
) -> list[dict[str, Any]]:
    dataset = ExternalDataset(records, transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=next(model.parameters()).device.type == "cuda",
    )
    target_indices = torch.tensor(
        [class_names.index(name) for name in target_leaves],
        device=next(model.parameters()).device,
    )
    rows: list[dict[str, Any]] = []
    processed = 0
    with torch.inference_mode():
        for inputs, record_indices in loader:
            inputs = inputs.to(next(model.parameters()).device, non_blocking=True)
            logits = model(inputs)
            probabilities = torch.softmax(logits, dim=1)
            native_confidence, native_indices = probabilities.max(dim=1)
            restricted_logits = logits.index_select(1, target_indices)
            restricted_probabilities = torch.softmax(restricted_logits, dim=1)
            restricted_confidence, restricted_local_indices = restricted_probabilities.max(dim=1)
            for offset, record_index in enumerate(record_indices.tolist()):
                record = records[record_index]
                native_index = int(native_indices[offset].item())
                restricted_local = int(restricted_local_indices[offset].item())
                vector = probabilities[offset].detach().cpu().tolist()
                target_vector = restricted_probabilities[offset].detach().cpu().tolist()
                rows.append(
                    {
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
                        "restricted_predicted_leaf": target_leaves[restricted_local],
                        "restricted_confidence": float(restricted_confidence[offset].item()),
                        "restricted_correct": target_leaves[restricted_local] == record.true_leaf,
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
            print(f"Inference: {processed}/{len(records)}")
    return rows


def save_confusion_matrices(
    rows: Sequence[dict[str, Any]],
    class_names: Sequence[str],
    target_leaves: Sequence[str],
    output_dir: Path,
) -> None:
    target_index = {name: index for index, name in enumerate(target_leaves)}
    all_index = {name: index for index, name in enumerate(class_names)}
    native = np.zeros((len(target_leaves), len(class_names)), dtype=np.int64)
    restricted = np.zeros((len(target_leaves), len(target_leaves)), dtype=np.int64)
    for row in rows:
        true_index = target_index[str(row["true_leaf"])]
        native[true_index, all_index[str(row["native_predicted_leaf"])]] += 1
        restricted[true_index, target_index[str(row["restricted_predicted_leaf"])]] += 1

    fig, axis = plt.subplots(figsize=(19, 4.8))
    image = axis.imshow(native, cmap="Blues", aspect="auto")
    axis.set_xticks(range(len(class_names)), class_names, rotation=70, ha="right", fontsize=7)
    axis.set_yticks(range(len(target_leaves)), target_leaves)
    axis.set(xlabel="Native 26-way predicted leaf", ylabel="True LungHist700 mapping")
    for row_index in range(native.shape[0]):
        for column_index in range(native.shape[1]):
            if native[row_index, column_index]:
                axis.text(column_index, row_index, str(native[row_index, column_index]), ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=axis, shrink=0.8)
    fig.tight_layout()
    fig.savefig(output_dir / "native_26way_confusion_matrix.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(6.3, 5.4))
    image = axis.imshow(restricted, cmap="Blues")
    axis.set_xticks(range(len(target_leaves)), target_leaves, rotation=25, ha="right")
    axis.set_yticks(range(len(target_leaves)), target_leaves)
    axis.set(xlabel="Restricted lung predicted leaf", ylabel="True LungHist700 mapping")
    for row_index in range(restricted.shape[0]):
        for column_index in range(restricted.shape[1]):
            axis.text(column_index, row_index, str(restricted[row_index, column_index]), ha="center", va="center")
    fig.colorbar(image, ax=axis, shrink=0.8)
    fig.tight_layout()
    fig.savefig(output_dir / "restricted_lung_confusion_matrix.png", dpi=180)
    plt.close(fig)


def save_subgroup_plot(rows: Sequence[dict[str, Any]], output_path: Path) -> None:
    labels = [f"{row['group']}={row['value']}" for row in rows]
    x = np.arange(len(rows))
    width = 0.36
    fig, axis = plt.subplots(figsize=(max(9.0, len(rows) * 1.2), 5.0))
    axis.bar(x - width / 2, [row["native_accuracy"] for row in rows], width, label="Native 26-way")
    axis.bar(x + width / 2, [row["restricted_accuracy"] for row in rows], width, label="Restricted lung-3")
    axis.set_ylim(0.0, 1.0)
    axis.set_ylabel("Accuracy")
    axis.set_xticks(x, labels, rotation=30, ha="right")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def load_font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def save_seeded_contact_sheet(
    records: Sequence[ExternalRecord],
    rows: Sequence[dict[str, Any]],
    target_leaves: Sequence[str],
    samples_per_class: int,
    seed: int,
    output_path: Path,
) -> list[str]:
    by_leaf: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_leaf[str(row["true_leaf"])].append(index)
    rng = random.Random(seed)
    selected: list[int] = []
    for leaf in target_leaves:
        candidates = sorted(by_leaf[leaf], key=lambda index: rows[index]["relative_path"])
        if len(candidates) < samples_per_class:
            raise ValueError(f"Not enough contact-sheet samples for {leaf}")
        selected.extend(sorted(rng.sample(candidates, samples_per_class)))

    tile_width, image_height, text_height = 360, 270, 105
    columns = 3
    rows_count = math.ceil(len(selected) / columns)
    canvas = Image.new("RGB", (columns * tile_width, rows_count * (image_height + text_height)), "white")
    draw = ImageDraw.Draw(canvas)
    font = load_font(17)
    small = load_font(14)
    sample_paths: list[str] = []
    for position, selected_index in enumerate(selected):
        record = records[selected_index]
        result = rows[selected_index]
        with Image.open(record.image_path) as opened:
            image = opened.convert("RGB")
        image.thumbnail((tile_width - 12, image_height - 12), Image.Resampling.LANCZOS)
        column = position % columns
        row_index = position // columns
        x = column * tile_width
        y = row_index * (image_height + text_height)
        canvas.paste(image, (x + (tile_width - image.width) // 2, y + (image_height - image.height) // 2))
        text_y = y + image_height + 3
        draw.text((x + 8, text_y), f"True: {result['true_leaf']}", fill="#111827", font=font)
        draw.text((x + 8, text_y + 25), f"Native: {result['native_predicted_leaf']}", fill="#166534" if result["native_correct"] else "#b91c1c", font=small)
        draw.text((x + 8, text_y + 48), f"Lung-3: {result['restricted_predicted_leaf']}", fill="#166534" if result["restricted_correct"] else "#b91c1c", font=small)
        draw.text((x + 8, text_y + 71), f"{result['resolution']} | {result['differentiation']} | ID {result['image_id']}", fill="#374151", font=small)
        sample_paths.append(str(result["relative_path"]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=94)
    return sample_paths


def hash_manifest(output_dir: Path) -> dict[str, Any]:
    artifacts = []
    for path in sorted(output_dir.iterdir()):
        if not path.is_file() or path.name == "hash_manifest.json":
            continue
        artifacts.append(
            {
                "name": path.name,
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    payload = {"schema_version": 1, "artifact_count": len(artifacts), "artifacts": artifacts}
    (output_dir / "hash_manifest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def validate_frozen_inputs(
    archive_path: Path,
    checkpoint_path: Path,
    config_path: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    if not archive_path.is_file():
        raise FileNotFoundError(archive_path)
    if archive_path.stat().st_size != int(config["dataset"]["archive_size_bytes"]):
        raise ValueError("LungHist700 archive size differs from frozen Figshare metadata")
    archive_md5 = md5_file(archive_path)
    if archive_md5 != config["dataset"]["archive_md5"]:
        raise ValueError(
            f"LungHist700 archive MD5 mismatch: {archive_md5} != "
            f"{config['dataset']['archive_md5']}"
        )
    checkpoint_hash = sha256_file(checkpoint_path)
    if checkpoint_hash != config["model"]["checkpoint_sha256"]:
        raise ValueError("Checkpoint SHA-256 differs from frozen external-audit contract")
    return {
        "config_sha256": sha256_file(config_path),
        "archive_md5": archive_md5,
        "archive_size_bytes": archive_path.stat().st_size,
        "checkpoint_sha256": checkpoint_hash,
    }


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
        raise ValueError("External audit contract must forbid training and weight changes")

    frozen_inputs = validate_frozen_inputs(archive_path, checkpoint_path, config_path, config)
    metadata_path, records = load_inventory(dataset_dir, config)
    live_config_path = resolve_project_path(config["model"]["live_demo_config"])
    model, transform, class_names, _taxonomy, runtime_metadata = load_runtime(
        checkpoint_path, live_config_path, args.device
    )
    target_leaves = [config["label_mapping"][name] for name in ("aca", "nor", "scc")]
    if len(set(target_leaves)) != 3 or not set(target_leaves).issubset(class_names):
        raise ValueError("Frozen LungHist700 leaf mapping is invalid for the checkpoint")

    preflight = {
        "schema_version": 1,
        "status": "lunghist700_external_generalization_v1_preflight_complete",
        "does_not_train_or_change_weights": True,
        **frozen_inputs,
        "metadata_path": str(metadata_path),
        "metadata_sha256": sha256_file(metadata_path),
        "image_count": len(records),
        "unique_relative_path_count": len({record.relative_path for record in records}),
        "unique_image_id_value_count": len({record.image_id for record in records}),
        "patient_count": len({record.patient_id for record in records}),
        "resolution_counts": dict(sorted(Counter(record.resolution for record in records).items())),
        "superclass_counts": dict(sorted(Counter(record.superclass for record in records).items())),
        "label_mapping": config["label_mapping"],
        "device": runtime_metadata["device"],
    }
    (output_dir / "preflight_report.json").write_text(json.dumps(preflight, indent=2), encoding="utf-8")
    print(json.dumps(preflight, indent=2))
    if args.preflight_only:
        print("Controlled stop after preflight; no external image was opened for inference.")
        return

    summary_path = output_dir / "summary.json"
    if summary_path.exists():
        raise FileExistsError(f"Completed summary will not be overwritten: {summary_path}")
    rows = run_inference(
        records,
        model,
        transform,
        class_names,
        target_leaves,
        args.batch_size,
        args.workers,
    )
    write_csv(output_dir / "predictions.csv", rows)
    true_labels = [str(row["true_leaf"]) for row in rows]
    native_predictions = [str(row["native_predicted_leaf"]) for row in rows]
    restricted_predictions = [str(row["restricted_predicted_leaf"]) for row in rows]
    native_metrics = targeted_metrics(true_labels, native_predictions, target_leaves)
    restricted_metrics = targeted_metrics(true_labels, restricted_predictions, target_leaves)
    subgroup_rows = subgroup_metrics(rows, target_leaves)
    write_csv(output_dir / "subgroup_metrics.csv", subgroup_rows)
    save_confusion_matrices(rows, class_names, target_leaves, output_dir)
    save_subgroup_plot(subgroup_rows, output_dir / "subgroup_accuracy.png")
    sample_paths = save_seeded_contact_sheet(
        records,
        rows,
        target_leaves,
        int(config["review_sampling"]["samples_per_true_class"]),
        int(config["seed"]),
        output_dir / "seeded_review_contact_sheet.jpg",
    )
    summary = {
        "schema_version": 1,
        "status": "lunghist700_external_generalization_v1_complete",
        "experiment_type": config["experiment_type"],
        "does_not_train_or_change_weights": True,
        **frozen_inputs,
        "metadata_sha256": sha256_file(metadata_path),
        "image_count": len(rows),
        "patient_count": len({record.patient_id for record in records}),
        "class_names": target_leaves,
        "label_mapping": config["label_mapping"],
        "native_26_way_metrics": native_metrics,
        "restricted_lung_3_way_metrics": restricted_metrics,
        "seeded_review_relative_paths": sample_paths,
        "review_selection_depends_on_prediction_outcome": False,
        "limitations": config["limitations"],
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    manifest = hash_manifest(output_dir)
    print(json.dumps(summary, indent=2))
    print(f"Artifact manifest: {output_dir / 'hash_manifest.json'} ({manifest['artifact_count']} files)")


if __name__ == "__main__":
    main()
