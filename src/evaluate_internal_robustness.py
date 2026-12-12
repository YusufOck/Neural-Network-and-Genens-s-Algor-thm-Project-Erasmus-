"""Inference-only corruption audit with verified, resumable probability shards."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
import time
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import PIL
import sklearn
import torch
import torchvision
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, Dataset

from predict_image import load_font, load_runtime, read_json, resolve_project_path
from training_support import sha256_file

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config/internal_robustness_resnet18_v1.json"
AXES = ("blur", "resolution", "jpeg", "brightness", "saturation")


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def require_hash(path: Path, expected: str) -> str:
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path}; expected={expected}; actual={actual}")
    return actual


def test_image_digest(rows: list[dict], root: Path) -> str:
    """Bind resumed shards to actual image bytes as well as manifest membership."""
    digest = hashlib.sha256()
    for i, row in enumerate(rows, start=1):
        relative = row["relative_path"]
        digest.update((relative + "\0" + sha256_file(root / relative) + "\n").encode("utf-8"))
        if i % 2500 == 0:
            print(f"Test image integrity: {i}/{len(rows)}", flush=True)
    return digest.hexdigest()


def load_test_rows(split_path: Path, reference_path: Path, root: Path,
                   classes: list[str], config: dict) -> tuple[list[dict], list[dict]]:
    with split_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == "test"]
    rows.sort(key=lambda row: row["relative_path"])
    paths = [row["relative_path"] for row in rows]
    if len(rows) != config["image_count"] or len(set(paths)) != len(paths):
        raise ValueError("Test count or uniqueness mismatch")
    expected = Counter({leaf: config["images_per_leaf"] for leaf in classes})
    if Counter(row["subclass"] for row in rows) != expected:
        raise ValueError("Test leaf counts mismatch")
    resolved_root = root.resolve()
    for row in rows:
        path = (root / row["relative_path"]).resolve()
        if not path.is_relative_to(resolved_root) or not path.is_file():
            raise ValueError(f"Missing or unsafe test path: {row['relative_path']}")
    with reference_path.open(encoding="utf-8-sig", newline="") as handle:
        reference = list(csv.DictReader(handle))
    by_path = {row["relative_path"]: row for row in reference}
    if len(reference) != len(by_path) or set(by_path) != set(paths):
        raise ValueError("Reference predictions do not match test membership")
    reference = [by_path[path] for path in paths]
    for row, original in zip(rows, reference):
        if original["true_leaf"] != row["subclass"]:
            raise ValueError("Reference truth mismatch")
        if original["predicted_leaf"] not in classes:
            raise ValueError("Unknown reference predicted label")
        confidence = float(original["confidence"])
        if not np.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("Invalid reference confidence")
    return rows, reference


def corrupt(image: Image.Image, variant: dict) -> Image.Image:
    """Apply exactly one deterministic perturbation to the resized RGB model input."""
    axis, value = variant["axis"], variant["value"]
    if axis == "clean":
        return image.copy()
    if axis == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=float(value)))
    if axis == "resolution":
        return image.resize((int(value), int(value)), Image.Resampling.BILINEAR).resize(
            image.size, Image.Resampling.BILINEAR)
    if axis == "jpeg":
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=int(value), subsampling=2)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB")
    if axis == "brightness":
        return ImageEnhance.Brightness(image).enhance(float(value))
    if axis == "saturation":
        return ImageEnhance.Color(image).enhance(float(value))
    raise ValueError(f"Unknown corruption axis: {axis}")


def prepare_tensor(image: Image.Image, transform: Any, variant: dict) -> torch.Tensor:
    resized = transform.transforms[0](image)
    result = corrupt(resized, variant)
    for step in transform.transforms[1:]:
        result = step(result)
    return result


class CorruptionDataset(Dataset):
    def __init__(self, rows: list[dict], root: Path, transform: Any, variant: dict):
        self.rows, self.root, self.transform, self.variant = rows, root, transform, variant

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(self.root / self.rows[index]["relative_path"]) as opened:
            return prepare_tensor(opened.convert("RGB"), self.transform, self.variant)


def validate_probabilities(values: np.ndarray, count: int, class_count: int) -> None:
    if values.shape != (count, class_count) or not np.isfinite(values).all():
        raise ValueError("Probability shape or finite-value failure")
    if (values < 0).any() or (values > 1).any() or not np.allclose(
            values.sum(axis=1), 1.0, atol=1e-5, rtol=0):
        raise ValueError("Invalid probability values or sums")


def load_shard(path: Path, entry: dict, count: int, class_count: int) -> np.ndarray:
    require_hash(path, entry["sha256"])
    if path.stat().st_size != entry["size_bytes"]:
        raise ValueError(f"Shard size mismatch: {path}")
    with np.load(path, allow_pickle=False) as archive:
        probabilities = archive["probabilities"].copy()
    validate_probabilities(probabilities, count, class_count)
    return probabilities


def run_variant(model: torch.nn.Module, transform: Any, rows: list[dict], root: Path,
                variant: dict, class_count: int, batch_size: int, workers: int,
                chunk_size: int, output: Path, progress: dict) -> np.ndarray:
    parts = []
    device = next(model.parameters()).device
    for start in range(0, len(rows), chunk_size):
        stop = min(start + chunk_size, len(rows))
        name = f"chunks/{variant['id']}/{start:06d}_{stop:06d}.npz"
        path = output / name
        if name in progress["artifacts"]:
            values = load_shard(path, progress["artifacts"][name], stop - start, class_count)
            print(f"RESUME {variant['id']} {start}:{stop}: hash verified, skipped", flush=True)
        else:
            began = time.perf_counter()
            loader = DataLoader(
                CorruptionDataset(rows[start:stop], root, transform, variant),
                batch_size=batch_size, shuffle=False, num_workers=workers,
                pin_memory=device.type == "cuda")
            batches = []
            with torch.inference_mode():
                for images in loader:
                    probabilities = torch.softmax(model(images.to(device)), dim=1)
                    batches.append(probabilities.cpu().numpy())
            values = np.concatenate(batches).astype(np.float32)
            validate_probabilities(values, stop - start, class_count)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".npz.tmp")
            with temporary.open("wb") as handle:
                np.savez_compressed(handle, probabilities=values)
            temporary.replace(path)
            progress["artifacts"][name] = {
                "sha256": sha256_file(path), "size_bytes": path.stat().st_size,
                "seconds": time.perf_counter() - began,
            }
            atomic_json(output / "progress.json", progress)
            print(f"SAVED {variant['id']} {stop}/{len(rows)} "
                  f"({progress['artifacts'][name]['seconds']:.1f}s)", flush=True)
        parts.append(values)
    return np.concatenate(parts)


def baseline_gate(values: np.ndarray, reference: list[dict], classes: list[str],
                  tolerance: float) -> dict:
    predicted = values.argmax(axis=1)
    mismatches = [row["relative_path"] for i, row in enumerate(reference)
                  if classes[int(predicted[i])] != row["predicted_leaf"]]
    difference = max(abs(float(values[i, predicted[i]]) - float(row["confidence"]))
                     for i, row in enumerate(reference))
    return {"passed": not mismatches and difference <= tolerance,
            "image_count": len(reference), "leaf_prediction_mismatches": len(mismatches),
            "mismatch_paths": mismatches, "max_confidence_abs_difference": difference,
            "confidence_tolerance": tolerance}


def metrics_from_matrix(matrix: np.ndarray, names: list[str]) -> dict:
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    tp = matrix.diagonal()
    recall = np.divide(tp, support, out=np.zeros(len(names), dtype=float), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros(len(names), dtype=float), where=predicted > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(len(names), dtype=float), where=(precision + recall) > 0)
    return {"accuracy": float(tp.sum() / matrix.sum()), "macro_f1": float(f1.mean()),
            "balanced_accuracy": float(recall[support > 0].mean()),
            "per_class": {name: {"support": int(support[i]), "precision": float(precision[i]),
                                  "recall": float(recall[i]), "f1": float(f1[i])}
                          for i, name in enumerate(names)}}


def evaluate_variant(values: np.ndarray, clean: np.ndarray, truth: np.ndarray,
                     classes: list[str], taxonomy: dict, variant: dict) -> dict:
    prediction = values.argmax(axis=1)
    parents = sorted({taxonomy[name]["parent_group"] for name in classes})
    mapping = np.array([parents.index(taxonomy[name]["parent_group"]) for name in classes])
    leaf_matrix = confusion_matrix(truth, prediction, labels=np.arange(len(classes)))
    parent_matrix = confusion_matrix(mapping[truth], mapping[prediction], labels=np.arange(len(parents)))
    clean_correct = clean.argmax(axis=1) == truth
    correct = prediction == truth
    return {"variant_id": variant["id"], "axis": variant["axis"],
            "severity": variant["severity"], "value": variant["value"],
            "leaf": metrics_from_matrix(leaf_matrix, classes),
            "parent": metrics_from_matrix(parent_matrix, parents),
            "leaf_confusion_matrix": leaf_matrix.tolist(),
            "parent_confusion_matrix": parent_matrix.tolist(), "parent_class_names": parents,
            "paired_with_clean": {
                "both_correct": int((clean_correct & correct).sum()),
                "clean_only_correct": int((clean_correct & ~correct).sum()),
                "corrupted_only_correct": int((~clean_correct & correct).sum()),
                "both_wrong": int((~clean_correct & ~correct).sum()),
                "prediction_changed": int((prediction != clean.argmax(axis=1)).sum()),
            }, "mean_confidence": float(values.max(axis=1).mean())}


def selected_review_rows(rows: list[dict], classes: list[str], seed: int) -> list[int]:
    return [min((i for i, row in enumerate(rows) if row["subclass"] == leaf),
                key=lambda i: hashlib.sha256(
                    f"{seed}|{rows[i]['relative_path']}".encode()).hexdigest())
            for leaf in classes]


def save_figures(results: list[dict], output: Path, classes: list[str], image_count: int) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey=True)
    for axis, name in zip(axes.flat, AXES):
        entries = [results[0]] + [item for item in results if item["axis"] == name]
        for metric, label in (("accuracy", "Leaf accuracy"), ("macro_f1", "Leaf macro-F1"),
                              ("balanced_accuracy", "Balanced accuracy")):
            axis.plot(range(4), [item["leaf"][metric] for item in entries], marker="o", label=label)
        axis.set(title=name, xlabel="Severity (0 = clean)", ylim=(0, 1.02), xticks=range(4))
        axis.set_xticklabels(["clean"] + [str(item["value"]) for item in entries[1:]])
        axis.grid(alpha=0.25)
    axes.flat[5].axis("off")
    axes.flat[5].legend(*axes.flat[0].get_legend_handles_labels(), loc="center")
    fig.suptitle(f"Fixed model: synthetic corruption sensitivity on the same {image_count:,} test images")
    fig.tight_layout()
    fig.savefig(output / "robustness_curves.png", dpi=170)
    plt.close(fig)
    recalls = [[item["leaf"]["per_class"][leaf]["recall"] for item in results] for leaf in classes]
    fig, axis = plt.subplots(figsize=(13, 10))
    plot = axis.imshow(recalls, vmin=0, vmax=1, aspect="auto", cmap="Blues")
    axis.set_xticks(range(len(results)), [item["variant_id"] for item in results], rotation=65, ha="right")
    axis.set_yticks(range(len(classes)), classes)
    fig.colorbar(plot, ax=axis, label="Leaf recall")
    fig.tight_layout()
    fig.savefig(output / "per_class_recall_heatmap.png", dpi=170)
    plt.close(fig)


def save_confusion_plot(result: dict, classes: list[str], output: Path) -> None:
    matrix = np.asarray(result["leaf_confusion_matrix"])
    fig, axis = plt.subplots(figsize=(11, 10))
    plot = axis.imshow(matrix, cmap="Blues", vmin=0)
    axis.set_xticks(range(len(classes)), classes, rotation=70, ha="right", fontsize=7)
    axis.set_yticks(range(len(classes)), classes, fontsize=7)
    axis.set(xlabel="Predicted leaf", ylabel="True leaf", title=result["variant_id"])
    for (row, column), value in np.ndenumerate(matrix):
        if value:
            axis.text(column, row, str(value), ha="center", va="center", fontsize=6,
                      color="white" if value > matrix.max() * .5 else "black")
    fig.colorbar(plot, ax=axis, label="Image count")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def render_review(rows: list[dict], root: Path, selected: list[int], variants: list[dict],
                  predictions: dict[str, np.ndarray], classes: list[str], transform: Any,
                  output: Path) -> list[dict]:
    index = []
    folder = output / "review_panels"
    folder.mkdir(exist_ok=True)
    for row_index in selected:
        row = rows[row_index]
        with Image.open(root / row["relative_path"]) as opened:
            base = transform.transforms[0](opened.convert("RGB"))
        for axis in AXES:
            group = [variants[0]] + [item for item in variants if item["axis"] == axis]
            canvas = Image.new("RGB", (1200, 348), "white")
            draw = ImageDraw.Draw(canvas)
            draw.text((8, 5), f"True: {row['subclass']} | {row['relative_path']}",
                      fill="black", font=load_font(13))
            for column, variant in enumerate(group):
                x = column * 300
                canvas.paste(corrupt(base, variant), (x + 38, 35))
                probabilities = predictions[variant["id"]][row_index]
                predicted = classes[int(probabilities.argmax())]
                draw.text((x + 8, 267), variant["id"], fill="black", font=load_font(14))
                draw.text((x + 8, 290), f"Pred: {predicted}",
                          fill="#166534" if predicted == row["subclass"] else "#991b1b", font=load_font(14))
                draw.text((x + 8, 313), f"Confidence: {probabilities.max():.4f}",
                          fill="black", font=load_font(14))
            name = f"review_panels/{row['subclass']}__{axis}.png"
            canvas.save(output / name)
            index.append({"true_leaf": row["subclass"], "relative_path": row["relative_path"],
                          "axis": axis, "panel": name})
    return index


def runtime_environment(device: str) -> dict:
    return {"python": platform.python_version(), "torch": torch.__version__,
            "torchvision": torchvision.__version__, "numpy": np.__version__,
            "pillow": PIL.__version__, "sklearn": sklearn.__version__,
            "matplotlib": matplotlib.__version__, "device": device,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None}


def run(args: argparse.Namespace) -> None:
    config_path = Path(args.config).resolve()
    config = read_json(config_path)
    if config["does_not_train_or_select_a_model"] is not True or config["selection_rule"] != "report_all_variants":
        raise ValueError("Inference-only reporting contract missing")
    if args.batch_size < 1 or args.workers < 0 or config["chunk_size"] < 1:
        raise ValueError("Invalid batch/worker/chunk value")
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; select a T4 runtime")
    torch.manual_seed(config["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    live_path = resolve_project_path(config["live_config"])
    live = read_json(live_path)
    if live["checkpoint_sha256"] != config["checkpoint_sha256"] or live["image_size"] != config["image_size"]:
        raise ValueError("Model configuration mismatch")
    split = resolve_project_path(config["split_manifest"])
    checkpoint = Path(args.checkpoint).resolve()
    reference = Path(args.reference_predictions).resolve()
    for path, digest in ((split, config["split_sha256"]),
                         (checkpoint, config["checkpoint_sha256"]),
                         (reference, config["reference_predictions_sha256"])):
        require_hash(path, digest)
    classes = live["class_names"]
    root = Path(args.data_dir).resolve()
    rows, reference_rows = load_test_rows(split, reference, root, classes, config)
    image_digest = test_image_digest(rows, root)
    variants = config["variants"]
    if variants[0]["id"] != "clean" or variants[0]["axis"] != "clean":
        raise ValueError("First condition must be clean")
    if len({item["id"] for item in variants}) != len(variants):
        raise ValueError("Duplicate variant IDs")
    for item in variants:
        if Path(item["id"]).name != item["id"] or item["axis"] not in ("clean", *AXES):
            raise ValueError("Unsafe variant ID or unknown axis")
    dependencies = [Path(__file__).resolve(), ROOT / "src/predict_image.py", ROOT / "src/train.py",
                    ROOT / "src/training_support.py", ROOT / "src/data_index.py", ROOT / "src/fixed_split_manifest.py",
                    live_path, resolve_project_path(live["taxonomy"])]
    contract = {"config_sha256": sha256_file(config_path), "checkpoint_sha256": config["checkpoint_sha256"],
                "split_sha256": config["split_sha256"], "reference_sha256": config["reference_predictions_sha256"],
                "test_images_content_sha256": image_digest,
                "environment": runtime_environment(device), "batch_size": args.batch_size, "workers": args.workers,
                "dependencies": {path.relative_to(ROOT).as_posix(): sha256_file(path) for path in dependencies}}
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    contract_path = output / "run_contract.json"
    if contract_path.exists() and read_json(contract_path) != contract:
        raise ValueError("Resume contract changed (code/config/environment/inputs); preserve this run and review the mismatch")
    if not contract_path.exists():
        if any(output.iterdir()):
            raise ValueError("Output contains files without a run contract")
        atomic_json(contract_path, contract)
    selected = selected_review_rows(rows, classes, config["seed"])
    selection = {"seed": config["seed"], "rule": config["review_rule"],
                 "relative_paths": [rows[i]["relative_path"] for i in selected]}
    selection_path = output / "review_selection.json"
    if selection_path.exists() and read_json(selection_path) != selection:
        raise ValueError("Review selection changed")
    atomic_json(selection_path, selection)
    preflight = {"status": "resnet18_internal_robustness_v1_preflight_complete",
                 "image_count": len(rows), "class_count": len(classes), "variant_count": len(variants),
                 "total_predictions": len(rows) * len(variants), "does_not_train_or_select_a_model": True,
                 "test_images_content_sha256": image_digest,
                 "environment": contract["environment"], "review_image_count": len(selected)}
    atomic_json(output / "preflight_report.json", preflight)
    print(json.dumps(preflight, indent=2), flush=True)
    if args.preflight_only:
        print("PREFLIGHT PASSED. No image inference started.", flush=True)
        return
    progress_path = output / "progress.json"
    progress = read_json(progress_path) if progress_path.exists() else {
        "run_contract_sha256": sha256_file(contract_path), "artifacts": {}}
    if progress["run_contract_sha256"] != sha256_file(contract_path):
        raise ValueError("Progress belongs to a different contract")
    if (output / "summary.json").exists():
        verify_manifest(output)
        print("Completed audit verified; nothing recalculated.", flush=True)
        return
    model, transform, loaded_classes, taxonomy, _ = load_runtime(checkpoint, live_path, device)
    if loaded_classes != classes:
        raise ValueError("Runtime class order mismatch")
    predictions: dict[str, np.ndarray] = {}
    results = []
    truth = np.array([classes.index(row["subclass"]) for row in rows])
    for variant in variants:
        values = run_variant(model, transform, rows, root, variant, len(classes), args.batch_size,
                             args.workers, config["chunk_size"], output, progress)
        if variant["id"] == "clean":
            gate = baseline_gate(values, reference_rows, classes, config["baseline_confidence_tolerance"])
            atomic_json(output / "clean_reproduction_gate.json", gate)
            print("Clean reproduction:", json.dumps({key: value for key, value in gate.items()
                                                       if key != "mismatch_paths"}), flush=True)
            if not gate["passed"]:
                raise RuntimeError("Clean reproduction failed; corrupted conditions were not evaluated")
        predictions[variant["id"]] = values
        result = evaluate_variant(values, predictions["clean"], truth, classes, taxonomy, variant)
        clean_leaf = results[0]["leaf"] if results else result["leaf"]
        result["change_from_clean"] = {key: result["leaf"][key] - clean_leaf[key]
                                       for key in ("accuracy", "macro_f1", "balanced_accuracy")}
        results.append(result)
        variant_dir = output / "variants" / variant["id"]
        variant_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(variant_dir / "metrics.json", result)
        exported = []
        for i, row in enumerate(rows):
            leaf = classes[int(values[i].argmax())]
            exported.append({"relative_path": row["relative_path"], "true_leaf": row["subclass"],
                             "predicted_leaf": leaf, "confidence": float(values[i].max()),
                             "true_parent": taxonomy[row["subclass"]]["parent_group"],
                             "predicted_parent": taxonomy[leaf]["parent_group"],
                             "leaf_correct": leaf == row["subclass"]})
        write_csv(variant_dir / "predictions.csv", exported)
        save_confusion_plot(result, classes, variant_dir / "leaf_confusion_matrix.png")
        print(f"COMPLETE {variant['id']}: {result['leaf']['accuracy']:.6f} accuracy; "
              f"{result['leaf']['macro_f1']:.6f} macro-F1", flush=True)
    save_figures(results, output, classes, len(rows))
    review_index = render_review(rows, root, selected, variants, predictions, classes, transform, output)
    write_csv(output / "review_index.csv", review_index)
    write_csv(output / "variant_metrics.csv", [
        {"variant_id": item["variant_id"], "axis": item["axis"], "value": item["value"],
         **{f"leaf_{key}": item["leaf"][key] for key in ("accuracy", "macro_f1", "balanced_accuracy")},
         "parent_accuracy": item["parent"]["accuracy"],
         "accuracy_change_from_clean": item["change_from_clean"]["accuracy"],
         **item["paired_with_clean"]} for item in results])
    summary = {"schema_version": 1, "status": "resnet18_internal_robustness_v1_complete",
               "experiment_type": config["experiment_type"], "does_not_train_or_select_a_model": True,
               "image_count": len(rows), "class_names": classes, "variant_count": len(variants),
               "total_prediction_count": len(rows) * len(variants),
               "checkpoint_sha256": config["checkpoint_sha256"], "split_sha256": config["split_sha256"],
               "clean_reproduction_gate": read_json(output / "clean_reproduction_gate.json"),
               "variants": results, "review_panel_count": len(review_index),
               "limitations": config["limitations"]}
    # Summary is the completion marker, published after the full hash manifest is durable.
    atomic_json(output / "summary.pending.json", summary)
    artifacts = []
    for path in sorted(output.rglob("*")):
        if not path.is_file() or path.suffix == ".tmp" or path.name in ("hash_manifest.json", "summary.json"):
            continue
        name = "summary.json" if path.name == "summary.pending.json" else path.relative_to(output).as_posix()
        artifacts.append({"name": name, "sha256": sha256_file(path), "size_bytes": path.stat().st_size})
    atomic_json(output / "hash_manifest.json", {"schema_version": 1, "artifacts": artifacts})
    (output / "summary.pending.json").replace(output / "summary.json")
    print("AUDIT COMPLETE:", output / "summary.json", flush=True)


def verify_manifest(output: Path) -> None:
    for item in read_json(output / "hash_manifest.json")["artifacts"]:
        path = (output / item["name"]).resolve()
        if not path.is_relative_to(output.resolve()):
            raise ValueError("Unsafe artifact path")
        require_hash(path, item["sha256"])
        if path.stat().st_size != item["size_bytes"]:
            raise ValueError(f"Artifact size mismatch: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--reference-predictions", required=True)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--preflight-only", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
