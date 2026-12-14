"""Frozen ResNet18 external evaluation on the pre-audited known-label CRC subset.

No training, image selection by prediction, crop search or new split is performed.
Only prepare/preflight stages may run before separate inference authorization.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
import sys
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import PIL
import torch
import torchvision
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Dataset

from predict_image import load_runtime
from evaluate_external_lunghist700 import targeted_metrics

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from audit_external_crc7k_compatibility import download

DEFAULT_CONFIG = ROOT / "config/external_crc7k_v1.json"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
    temporary.replace(path)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def validate_dependencies(config):
    for relative, expected in config["dependencies"].items():
        if sha(ROOT / relative) != expected:
            raise ValueError(f"Frozen dependency hash mismatch: {relative}")
    live = read_json(ROOT / config["live_config"])
    if live["checkpoint_sha256"] != config["checkpoint_sha256"] or len(live["class_names"]) != 26:
        raise ValueError("Live-model contract does not match the frozen CRC experiment")


def validate_eligible(records, source, config):
    mapping = config["label_mapping"]
    if mapping != {"TUM": "colon_aca", "NORM": "colon_bnt"}:
        raise ValueError("CRC mapping must use only the two pre-audited known labels")
    paths = [row["relative_path"] for row in records]
    source_paths = [row["relative_path"] for row in source]
    if len(set(paths)) != len(paths) or len(set(source_paths)) != len(source_paths):
        raise ValueError("Duplicate image paths in the frozen inventory")
    if len(source) != config["dataset"]["source_image_count"]:
        raise ValueError("Source image count mismatch")
    if dict(Counter(row["source_label"] for row in source)) != config["dataset"]["source_label_counts"]:
        raise ValueError("Source label counts mismatch")
    expected = {row["relative_path"]: row for row in source if row["source_label"] in mapping}
    if set(paths) != set(expected) or len(records) != config["dataset"]["eligible_image_count"]:
        raise ValueError("Eligible cohort must contain all and only the frozen matching labels")
    if dict(Counter(row["mapped_leaf"] for row in records)) != config["dataset"]["expected_leaf_counts"]:
        raise ValueError("Eligible class counts mismatch")
    for row in records:
        relative = PurePosixPath(row["relative_path"])
        if relative.is_absolute() or ".." in relative.parts or relative.parent.name != row["source_label"]:
            raise ValueError("Unsafe or mismatched eligible image path")
        if row["mapped_leaf"] != mapping.get(row["source_label"]) or row != expected[row["relative_path"]]:
            raise ValueError("Eligible label/signature does not match the source inventory")


def prepare_inputs(config, archive_path, data_dir):
    download(archive_path)
    if archive_path.stat().st_size != config["dataset"]["archive_size_bytes"] or sha(archive_path) != config["dataset"]["archive_sha256"]:
        raise ValueError("CRC archive size/SHA-256 mismatch")
    records = read_csv(ROOT / config["eligible_manifest"])
    source = read_csv(ROOT / config["source_inventory"])
    validate_eligible(records, source, config)
    data_dir = data_dir.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        images = [item.filename for item in archive.infolist() if not item.is_dir()
                  and PurePosixPath(item.filename).suffix.lower() in {".tif", ".tiff", ".jpg", ".jpeg", ".png"}]
        if len(images) != len(source) or set(images) != {row["relative_path"] for row in source}:
            raise ValueError("Archive member set differs from the frozen source inventory")
        for index, row in enumerate(records):
            path = data_dir / row["relative_path"]
            path.resolve().relative_to(data_dir)
            if not path.is_file():
                content = archive.read(row["relative_path"])
                if hashlib.sha256(content).hexdigest() != row["sha256"]:
                    raise ValueError("Archived eligible image hash mismatch")
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(path.suffix + ".tmp")
                temporary.write_bytes(content)
                temporary.replace(path)
            if sha(path) != row["sha256"]:
                raise ValueError(f"Extracted image hash mismatch; file left unchanged: {path}")
            with Image.open(path) as image:
                if image.size != (224, 224) or image.mode != "RGB" or image.format != "TIFF":
                    raise ValueError("Eligible image dimensions/mode/format differ from audit")
                image.load()
            if (index + 1) % 500 == 0:
                print(f"Eligible image integrity: {index + 1}/{len(records)}", flush=True)
    return records


def review_records(config, records):
    by_path = {row["relative_path"]: row for row in records}
    selected = read_csv(ROOT / config["review_manifest"])
    paths = [row["external_path"] for row in selected]
    if len(paths) != config["review_count"] or len(set(paths)) != len(paths) or set(paths) - by_path.keys():
        raise ValueError("Frozen visual review sample does not match the eligible cohort")
    return [by_path[path] for path in paths]


def state_digest(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class ImageRecords(Dataset):
    def __init__(self, rows, data_dir, transform):
        self.rows, self.data_dir, self.transform = rows, data_dir, transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        with Image.open(self.data_dir / self.rows[index]["relative_path"]) as image:
            return self.transform(image.convert("RGB"))


def validate_predictions(rows, expected, class_names, targets):
    if len(rows) != len(expected):
        raise ValueError("Prediction chunk row count mismatch")
    target_indices = [class_names.index(leaf) for leaf in targets]
    for row, record in zip(rows, expected):
        if row["relative_path"] != record["relative_path"] or row["true_leaf"] != record["mapped_leaf"] or row["image_sha256"] != record["sha256"]:
            raise ValueError("Prediction row does not match its frozen input")
        probability = np.asarray(row["probabilities"], dtype=np.float64)
        restricted = np.asarray(row["restricted_probabilities"], dtype=np.float64)
        if probability.shape != (len(class_names),) or restricted.shape != (len(targets),):
            raise ValueError("Probability vector length mismatch")
        for vector in (probability, restricted):
            if not np.isfinite(vector).all() or (vector < 0).any() or (vector > 1).any() or abs(vector.sum() - 1) > 1e-5:
                raise ValueError("Invalid probability vector")
        if row["native_predicted_leaf"] != class_names[int(probability.argmax())] or row["restricted_predicted_leaf"] != targets[int(restricted.argmax())]:
            raise ValueError("Stored prediction does not match its probability argmax")
        if row["native_correct"] != (row["native_predicted_leaf"] == row["true_leaf"]):
            raise ValueError("Stored correctness flag mismatch")
        if not np.isclose(row["native_confidence"], probability.max(), atol=1e-7, rtol=0):
            raise ValueError("Stored confidence mismatch")
        if probability[target_indices].sum() > 1e-12:
            normalized = probability[target_indices] / probability[target_indices].sum()
            if not np.allclose(normalized, restricted, atol=1e-5, rtol=1e-5):
                raise ValueError("Restricted probabilities do not match the native target logits")


def inference_chunks(model, transform, class_names, records, data_dir, output, config, workers, contract_sha):
    output.mkdir(parents=True, exist_ok=True)
    registry_path = output / "chunk_manifest.json"
    registry = read_json(registry_path) if registry_path.exists() else {"contract_sha256": contract_sha, "chunks": {}}
    if registry["contract_sha256"] != contract_sha:
        raise ValueError("Chunk registry belongs to a different run contract")
    device = next(model.parameters()).device
    target_indices = [class_names.index(leaf) for leaf in config["target_leaves"]]
    all_rows = []
    model.eval()
    for start in range(0, len(records), config["chunk_size"]):
        batch_records = records[start:start + config["chunk_size"]]
        name = f"chunks/predictions_{start:05d}_{start + len(batch_records):05d}.json"
        path = output / name
        if name in registry["chunks"]:
            if not path.is_file() or sha(path) != registry["chunks"][name]["sha256"]:
                raise ValueError(f"Completed chunk integrity failure: {name}")
            rows = read_json(path)["rows"]
            validate_predictions(rows, batch_records, class_names, config["target_leaves"])
            print(f"RESUME: verified and skipped {name}", flush=True)
        else:
            rows = []
            loader = DataLoader(ImageRecords(batch_records, data_dir, transform), batch_size=config["batch_size"],
                                num_workers=workers, shuffle=False, pin_memory=device.type == "cuda")
            with torch.inference_mode():
                for images in loader:
                    logits = model(images.to(device))
                    probabilities = logits.softmax(1).cpu().numpy()
                    restricted_probabilities = logits[:, target_indices].softmax(1).cpu().numpy()
                    for probability, restricted in zip(probabilities, restricted_probabilities):
                        record = batch_records[len(rows)]
                        native_leaf = class_names[int(probability.argmax())]
                        rows.append({"relative_path": record["relative_path"], "source_label": record["source_label"],
                            "true_leaf": record["mapped_leaf"], "image_sha256": record["sha256"],
                            "native_predicted_leaf": native_leaf, "native_correct": native_leaf == record["mapped_leaf"],
                            "native_confidence": float(probability.max()), "probabilities": probability.tolist(),
                            "restricted_predicted_leaf": config["target_leaves"][int(restricted.argmax())],
                            "restricted_probabilities": restricted.tolist()})
            validate_predictions(rows, batch_records, class_names, config["target_leaves"])
            atomic_json(path, {"contract_sha256": contract_sha, "rows": rows})
            registry["chunks"][name] = {"sha256": sha(path), "row_count": len(rows)}
            atomic_json(registry_path, registry)
            print(f"CHECKPOINT: {start + len(rows)}/{len(records)} predictions saved", flush=True)
        all_rows.extend(rows)
    return all_rows


def save_figures(rows, classes, targets, output, summary):
    true = [row["true_leaf"] for row in rows]
    for mode, labels, key in (("native_26way", classes, "native_predicted_leaf"),
                              ("restricted_colon_2way", targets, "restricted_predicted_leaf")):
        matrix = np.zeros((len(targets), len(labels)), dtype=int)
        for row in rows:
            matrix[targets.index(row["true_leaf"]), labels.index(row[key])] += 1
        write_csv(output / f"{mode}_confusion_counts.csv", [{"true_leaf": target, **dict(zip(labels, matrix[index].tolist()))}
            for index, target in enumerate(targets)])
        fig, axis = plt.subplots(figsize=(19, 4.5) if len(labels) > 2 else (6, 4.5))
        image = axis.imshow(matrix, cmap="Blues", aspect="auto")
        axis.set_xticks(range(len(labels)), labels, rotation=65, ha="right")
        axis.set_yticks(range(len(targets)), targets)
        axis.set(xlabel="Predicted leaf", ylabel="True leaf", title=f"CRC-VAL-HE-7K: {mode}")
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                axis.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=8,
                          color="white" if matrix[i, j] > matrix.max() / 2 else "black")
        fig.colorbar(image, ax=axis)
        fig.tight_layout()
        fig.savefig(output / f"{mode}_confusion_matrix.png", dpi=160)
        plt.close(fig)
    fig, axis = plt.subplots(figsize=(9, 4.5))
    metrics = ["accuracy", "macro_f1", "balanced_accuracy"]
    x = np.arange(len(metrics))
    for offset, key, label in ((-.18, "native_26_way_metrics", "Primary: native26"),
                                (.18, "restricted_colon_2_way_metrics", "Conditional: colon2")):
        axis.bar(x + offset, [summary[key][metric] for metric in metrics], width=.36, label=label)
    axis.set_xticks(x, ["Accuracy", "Macro-F1 (two supported leaves)", "Balanced accuracy"])
    axis.set_ylim(0, 1.08)
    axis.set_ylabel("Score")
    axis.set_title("Fixed ResNet18 on all 1,974 eligible external images")
    axis.legend()
    fig.tight_layout()
    fig.savefig(output / "evaluation_metrics.png", dpi=160)
    plt.close(fig)


def save_review_panels(selected, rows, data_dir, classes, output):
    by_path = {row["relative_path"]: row for row in rows}
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 23)
    except OSError:
        try:
            font = ImageFont.truetype("arial.ttf", 23)
        except OSError:
            font = ImageFont.load_default()
    index = []
    sheet = Image.new("RGB", (1300, len(selected) * 285), "white")
    for i, record in enumerate(selected):
        row = by_path[record["relative_path"]]
        panel = Image.new("RGB", (1300, 570), "white")
        draw = ImageDraw.Draw(panel)
        with Image.open(data_dir / record["relative_path"]) as image:
            panel.paste(image.convert("RGB").resize((448, 448), Image.Resampling.NEAREST), (20, 45))
        top = sorted(zip(classes, row["probabilities"]), key=lambda pair: pair[1], reverse=True)[:3]
        text = [f"Known source label: {record['source_label']}", f"True leaf: {row['true_leaf']}",
                f"Native26 prediction: {row['native_predicted_leaf']}", f"Correct: {row['native_correct']}",
                f"Native confidence: {row['native_confidence']:.6f}", "Top three native probabilities:",
                *[f"{name}: {probability:.6f}" for name, probability in top],
                f"Conditional colon2: {row['restricted_predicted_leaf']}"]
        for line, text_line in enumerate(text):
            draw.text((490, 35 + line * 38), text_line, fill="#172b4d", font=font)
        draw.text((20, 510), f"Frozen review sample {i + 1}/8; source image224px, enlarged only for display.", fill="black", font=font)
        name = f"review_panels/sample_{i + 1:02d}.png"
        (output / name).parent.mkdir(exist_ok=True)
        panel.save(output / name)
        sheet.paste(panel.resize((650, 285), Image.Resampling.LANCZOS), (0, i * 285))
        index.append({"panel": name, "relative_path": row["relative_path"], "true_leaf": row["true_leaf"],
                      "native_predicted_leaf": row["native_predicted_leaf"], "native_correct": row["native_correct"]})
    sheet = sheet.crop((0, 0, 650, len(selected) * 285))
    sheet.save(output / "seeded_prediction_contact_sheet.jpg", quality=92)
    write_csv(output / "review_panel_index.csv", index)


def environment(device):
    return {"python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
            "numpy": np.__version__, "pillow": PIL.__version__, "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}


def verify_artifacts(output):
    manifest = read_json(output / "hash_manifest.json")
    for name, item in manifest.items():
        path = output / name
        path.resolve().relative_to(output.resolve())
        if not path.is_file() or path.stat().st_size != item["bytes"] or sha(path) != item["sha256"]:
            raise ValueError(f"Completed result artifact integrity failure: {name}")
    return manifest


def main(args):
    config = read_json(args.config)
    validate_dependencies(config)
    records = prepare_inputs(config, args.archive, args.dataset_dir)
    selected = review_records(config, records)
    if args.stage == "prepare":
        atomic_json(args.dataset_dir / "preparation_report.json", {
            "status": "crc7k_data_preparation_complete", "config_sha256": sha(args.config),
            "evaluator_sha256": sha(Path(__file__)), "model_loaded": False,
            "image_inference_performed": False, "eligible_image_count": len(records),
            "leaf_counts": dict(Counter(row["mapped_leaf"] for row in records)),
            "archive_sha256": config["dataset"]["archive_sha256"],
            "excluded_image_count": config["dataset"]["excluded_image_count"]})
        print("DATA_READY: 1974 eligible images verified/extracted; 5206 excluded. No model loaded.", flush=True)
        return
    if not args.checkpoint:
        raise ValueError("--checkpoint is required for preflight/evaluate")
    if sha(args.checkpoint) != config["checkpoint_sha256"]:
        raise ValueError("Original frozen last-block checkpoint SHA-256 mismatch")
    model, transform, classes, taxonomy, metadata = load_runtime(args.checkpoint, ROOT / config["live_config"], args.device)
    config_hash = sha(args.config)
    contract = {"schema_version": 1, "experiment_id": config["experiment_id"], "config_sha256": config_hash,
                "evaluator_sha256": sha(Path(__file__)), "checkpoint_sha256": config["checkpoint_sha256"],
                "class_names": classes, "dependencies": config["dependencies"],
                "environment": environment(next(model.parameters()).device)}
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    contract_path = output / "run_contract.json"
    if contract_path.exists():
        if read_json(contract_path) != contract:
            raise ValueError("Run contract differs (code/config/model/environment); existing evidence preserved")
    else:
        if any(output.iterdir()):
            raise ValueError("Output is nonempty without a run contract; existing files preserved")
        atomic_json(contract_path, contract)
    if (output / "summary.json").exists() and (output / "hash_manifest.json").exists():
        verify_artifacts(output)
        print("COMPLETE: existing result verified; no repeated inference.", flush=True)
        return
    atomic_json(output / "preflight_report.json", {"status": "resnet18_external_crc7k_v1_preflight_complete",
        "does_not_train_or_change_weights": True, "image_count": len(records),
        "leaf_counts": dict(Counter(row["mapped_leaf"] for row in records)), "excluded_image_count": 5206,
        "review_image_count": len(selected), "checkpoint_sha256": metadata["checkpoint_sha256"],
        "config_sha256": config_hash, "contract_sha256": sha(contract_path), "environment": contract["environment"],
        "primary": config["primary_evaluation"], "inference_started_in_this_preflight": False})
    if args.stage == "preflight":
        print(json.dumps(read_json(output / "preflight_report.json"), indent=2), flush=True)
        print("PREFLIGHT PASSED. No image inference started. Cell4 is ready.", flush=True)
        return
    if args.confirm != "FROZEN_CRC7K_1974":
        raise ValueError("Inference requires --confirm FROZEN_CRC7K_1974")
    initial_state = state_digest(model)
    rows = inference_chunks(model, transform, classes, records, args.dataset_dir, output,
                            config, args.workers, sha(contract_path))
    if initial_state != state_digest(model) or sha(args.checkpoint) != config["checkpoint_sha256"]:
        raise ValueError("Model tensor state or checkpoint bytes changed during inference")
    true = [row["true_leaf"] for row in rows]
    summary = {"status": "resnet18_external_crc7k_v1_complete", "experiment_type": "frozen_known_class_external_evaluation",
        "does_not_train_or_select_a_model": True, "model_state_unchanged": True,
        "image_count": len(rows), "class_names": classes, "target_leaves": config["target_leaves"],
        "leaf_counts": dict(Counter(true)), "excluded_image_count": 5206,
        "checkpoint_sha256": config["checkpoint_sha256"], "config_sha256": config_hash,
        "contract_sha256": sha(contract_path), "model_state_sha256": initial_state,
        "archive_sha256": config["dataset"]["archive_sha256"],
        "native_26_way_metrics": targeted_metrics(true, [row["native_predicted_leaf"] for row in rows], config["target_leaves"]),
        "restricted_colon_2_way_metrics": targeted_metrics(true, [row["restricted_predicted_leaf"] for row in rows], config["target_leaves"]),
        "majority_class_baseline": targeted_metrics(true, ["colon_aca"] * len(rows), config["target_leaves"]),
        "native_predictions_outside_colon_leaves": sum(row["native_predicted_leaf"] not in config["target_leaves"] for row in rows),
        "macro_average_scope": config["macro_average_scope"],
        "review_selection_depends_on_prediction_outcome": False,
        "seeded_review_paths": [row["relative_path"] for row in selected], "limitations": config["limitations"]}
    write_csv(output / "predictions.csv", [{**row, "probabilities": json.dumps(row["probabilities"]),
                                            "restricted_probabilities": json.dumps(row["restricted_probabilities"])} for row in rows])
    atomic_json(output / "predictions.json", {"class_names": classes, "target_leaves": config["target_leaves"], "rows": rows})
    save_figures(rows, classes, config["target_leaves"], output, summary)
    save_review_panels(selected, rows, args.dataset_dir, classes, output)
    atomic_json(output / "summary.json", summary)
    atomic_json(output / "hash_manifest.json", {path.relative_to(output).as_posix(): {"sha256": sha(path), "bytes": path.stat().st_size}
        for path in sorted(output.rglob("*")) if path.is_file() and path.name != "hash_manifest.json" and not path.name.endswith(".tmp")})
    verify_artifacts(output)
    print("Native26:", summary["native_26_way_metrics"], flush=True)
    print("Conditional colon2:", summary["restricted_colon_2_way_metrics"], flush=True)
    print("COMPLETE: model state unchanged; all artifacts verified.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["prepare", "preflight", "evaluate"], default="preflight")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--confirm", default="")
    arguments = parser.parse_args()
    if arguments.workers < 0:
        parser.error("--workers must be nonnegative")
    main(arguments)
