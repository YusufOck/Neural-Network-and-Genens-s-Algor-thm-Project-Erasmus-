"""User-supplied organ/specimen inference using unchanged frozen ResNet18 weights."""
from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from evaluate_external_crc7k import (
    ROOT, atomic_json, download, read_csv, read_json, sha, state_digest, validate_dependencies,
)
from predict_image import load_font, load_runtime

DEFAULT_CONFIG = ROOT / "config/organ_aware_demo_v1.json"


def load_config(path=DEFAULT_CONFIG):
    config = read_json(path)
    config["_source_sha256"] = sha(path)
    crc_path = ROOT / config["crc_protocol"]
    if sha(crc_path) != config["crc_protocol_sha256"] or sha(ROOT / "src/evaluate_external_crc7k.py") != config["crc_evaluator_sha256"]:
        raise ValueError("Frozen underlying inference protocol changed")
    crc = read_json(crc_path)
    validate_dependencies(crc)
    if config["checkpoint_sha256"] != crc["checkpoint_sha256"]:
        raise ValueError("Organ-aware mode must use the same original checkpoint")
    classes = read_json(ROOT / crc["live_config"])["class_names"]
    flattened = [leaf for group in config["groups"].values() for leaf in group]
    if len(flattened) != 26 or len(set(flattened)) != 26 or set(flattened) != set(classes):
        raise ValueError("Each original leaf must belong to exactly one supported group")
    return config, crc


def select_group(logits, classes, group, config):
    if group not in config["groups"]:
        raise ValueError(f"Unsupported user-supplied group: {group}")
    if logits.ndim != 1 or len(logits) != len(classes) or not torch.isfinite(logits).all():
        raise ValueError("Expected one finite logit vector in the frozen class order")
    allowed = config["groups"][group]
    indices = [classes.index(leaf) for leaf in allowed]
    probability = logits.softmax(0).detach().cpu()
    conditional = logits[indices].softmax(0).detach().cpu()
    native_index = int(probability.argmax())
    chosen = int(conditional.argmax())
    ranked = sorted(zip(allowed, conditional.tolist()), key=lambda pair: pair[1], reverse=True)
    return {"selected_group": group, "group_supplied_by": "user", "automatic_organ_detection": False,
            "supported_leaves": allowed, "predicted_leaf": allowed[chosen],
            "conditional_score": float(conditional[chosen]), "conditional_probabilities": conditional.tolist(),
            "native_predicted_leaf": classes[native_index], "native_confidence": float(probability[native_index]),
            "native_probability_mass_for_selected_group": float(probability[indices].sum()),
            "native_probabilities": probability.tolist(),
            "ranked_group_outputs": [{"leaf": leaf, "score": score} for leaf, score in ranked]}


def predict(image_path, group, model, transform, classes, config, expected_leaf=None):
    if expected_leaf is not None and expected_leaf not in config["groups"].get(group, []):
        raise ValueError("Known image label is incompatible with the supplied group")
    with Image.open(image_path) as image:
        tensor = transform(image.convert("RGB")).unsqueeze(0).to(next(model.parameters()).device)
    model.eval()
    before = state_digest(model)
    with torch.inference_mode():
        logits = model(tensor)[0]
    result = select_group(logits, classes, group, config)
    if before != state_digest(model):
        raise ValueError("Model tensor state changed during the demo")
    return {"status": "organ_aware_demo_prediction_complete", "does_not_train_or_change_weights": True,
            "model_state_unchanged": True, "checkpoint_sha256": config["checkpoint_sha256"],
            "predictor_sha256": sha(Path(__file__)), "organ_config_sha256": config.get("_source_sha256"),
            "expected_label_used_for_inference": False,
            "image_sha256": sha(image_path), "expected_leaf_when_known": expected_leaf,
            "correct_when_known": result["predicted_leaf"] == expected_leaf if expected_leaf is not None else None,
            "group_note": config["group_notes"][group], **result}


def render_card(image_path, result, destination):
    canvas = Image.new("RGB", (1400, 660), "white")
    draw = ImageDraw.Draw(canvas)
    title_font, font = load_font(28), load_font(22)
    with Image.open(image_path) as image:
        display = image.convert("RGB")
        factor = min(430 / display.width, 430 / display.height)
        display = display.resize((max(1, round(display.width * factor)), max(1, round(display.height * factor))), Image.Resampling.LANCZOS)
        canvas.paste(display, (25, 115))
    draw.text((25, 20), "Organ-specified classification — unchanged ResNet18", fill="#17324d", font=title_font)
    lines = [f"Group supplied by user: {result['selected_group']}",
             f"Prediction within group: {result['predicted_leaf']}",
             f"Conditional model score: {result['conditional_score']:.6f}",
             "Score assumes the supplied group is correct.",
             f"Known label: {result['expected_leaf_when_known'] or 'not supplied'}",
             f"Correct when known: {result['correct_when_known']}",
             "", "Unrestricted native26 reference:",
             f"{result['native_predicted_leaf']} (score {result['native_confidence']:.6f})"]
    for i, line in enumerate(lines):
        draw.text((490, 115 + i * 40), line, fill="#17324d", font=font)
    draw.text((25, 585), "The organ is an input supplied by the user; this mode does not detect it automatically.", fill="#555555", font=font)
    draw.text((25, 620), "Image resized for display; model preprocessing is unchanged.", fill="#555555", font=font)
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)


def crc_review_records(crc):
    inventory = {row["relative_path"]: row for row in read_csv(ROOT / crc["eligible_manifest"])}
    return [inventory[row["external_path"]] for row in read_csv(ROOT / crc["review_manifest"])]


def ensure_crc_examples(archive_path, data_dir, crc, records):
    missing = []
    for row in records:
        path = data_dir / row["relative_path"]
        path.resolve().relative_to(data_dir.resolve())
        if path.is_file():
            if sha(path) != row["sha256"]:
                raise ValueError("Existing demo image has a different hash; preserved unchanged")
        else:
            missing.append(row)
    if missing:
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        download(archive_path)
        if sha(archive_path) != crc["dataset"]["archive_sha256"]:
            raise ValueError("Official CRC archive SHA-256 mismatch")
        with zipfile.ZipFile(archive_path) as archive:
            for row in missing:
                data = archive.read(row["relative_path"])
                if hashlib.sha256(data).hexdigest() != row["sha256"]:
                    raise ValueError("Demo member differs from the frozen source manifest")
                path = data_dir / row["relative_path"]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)


def verify_crc_replay(model, transform, classes, config, crc, archive_path, data_dir, output):
    reference_path = ROOT / config["reference_predictions"]
    if sha(reference_path) != config["reference_predictions_sha256"]:
        raise ValueError("Saved reference predictions changed")
    payload = read_json(reference_path)
    if payload["class_names"] != classes or payload["target_leaves"] != config["groups"]["Colon"]:
        raise ValueError("Reference and runtime class orders differ")
    reference = {row["relative_path"]: row for row in payload["rows"]}
    records = crc_review_records(crc)
    ensure_crc_examples(archive_path, data_dir, crc, records)
    output.mkdir(parents=True, exist_ok=True)
    results = []
    maximum_difference = 0.0
    correct = 0
    for i, record in enumerate(records):
        image_path = data_dir / record["relative_path"]
        result = predict(image_path, "Colon", model, transform, classes, config, record["mapped_leaf"])
        saved = reference[record["relative_path"]]
        if result["image_sha256"] != saved["image_sha256"] or record["mapped_leaf"] != saved["true_leaf"]:
            raise ValueError("Reference image identity or label mismatch")
        if result["native_predicted_leaf"] != saved["native_predicted_leaf"] or result["predicted_leaf"] != saved["restricted_predicted_leaf"]:
            raise ValueError(f"Frozen reference leaf mismatch: {record['relative_path']}")
        # Both target lists use colon_aca, colon_bnt in this order.
        differences = [abs(a - b) for a, b in zip(result["conditional_probabilities"], saved["restricted_probabilities"])]
        differences.append(abs(result["native_confidence"] - saved["native_confidence"]))
        maximum_difference = max(maximum_difference, max(differences))
        if maximum_difference > config["confidence_absolute_tolerance"]:
            raise ValueError("Reference probability reproduction exceeded the frozen tolerance")
        result["relative_path"] = record["relative_path"]
        results.append(result)
        correct += int(result["correct_when_known"])
        atomic_json(output / f"sample_{i + 1:02d}.json", result)
        render_card(image_path, result, output / f"sample_{i + 1:02d}.png")
        print(f"Reference reproduced: {i + 1}/{len(records)}; known-label correct={result['correct_when_known']}", flush=True)
    report = {"status": "organ_aware_crc_reference_replay_complete", "reference_count": len(records),
        "reference_predictions_reproduced": len(results), "maximum_score_abs_difference": maximum_difference,
        "actual_correct_among_illustrative_samples": correct,
        "reference_reproduction_is_not_classification_accuracy": True,
        "new_benchmark_or_training": False, "group_supplied_by": "user", "selected_group": "Colon",
        "predictor_sha256": sha(Path(__file__)), "organ_config_sha256": config.get("_source_sha256"),
        "checkpoint_sha256": config["checkpoint_sha256"], "results": results}
    atomic_json(output / "verification_report.json", report)
    return report
