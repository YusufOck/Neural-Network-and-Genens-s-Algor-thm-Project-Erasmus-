"""Matched source-only H&E augmentation experiment; unrestricted26-class inference.

Training/resume scaffolding adapted from this project\'s frozen
train_controlled_robustness.py. Historical trainers and results are unchanged.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

from evaluate_internal_robustness import (
    AXES, atomic_json, corrupt, metrics_from_matrix, prepare_tensor, require_hash,
    runtime_environment, write_csv,
)
from predict_image import read_json, resolve_project_path
from train import build_model, build_transforms, save_last_checkpoint, validate_initial_checkpoint
from training_support import set_training_mode, sha256_file
from stain_augmentation import perturb_stain, random_stain

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config/source_only_stain_training_v1.json"
CLEAN = {"id": "clean", "axis": "clean", "severity": 0, "value": 0}


def keyed_rng(seed: int, epoch: int, path: str, purpose: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}|{epoch}|{path}|{purpose}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def training_image(image: Image.Image, row: dict, config: dict, epoch: int, arm: str,
                   transform) -> Image.Image:
    if arm not in config["arms"]:
        raise ValueError(f"Unknown training arm: {arm}")
    image = transform.transforms[0](image)
    rng = keyed_rng(config["seed"], epoch, row["relative_path"], "orientation")
    if rng.random() < 0.5:
        image = ImageOps.mirror(image)
    image = image.rotate(rng.uniform(-5, 5), resample=Image.Resampling.NEAREST, fillcolor=0)
    if arm == "stain" and row["subclass"] in config["histology_leaves"]:
        rng = keyed_rng(config["seed"], epoch, row["relative_path"], "source_only_stain")
        if rng.random() < config["stain_policy"]["probability"]:
            image = random_stain(image, rng, config)
    return image

class ExperimentDataset(Dataset):
    def __init__(self, rows: list[dict], root: Path, classes: list[str], transform,
                 config: dict, arm: str | None = None, epoch: int = 0, variant: dict | None = None):
        self.rows, self.root, self.classes, self.transform = rows, root, classes, transform
        self.config, self.arm, self.epoch, self.variant = config, arm, epoch, variant

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["relative_path"]) as opened:
            image = opened.convert("RGB")
        if self.arm is not None:
            image = training_image(image, row, self.config, self.epoch, self.arm, self.transform)
            for step in self.transform.transforms[1:]:
                image = step(image)
            tensor = image
        else:
            image = self.transform.transforms[0](image)
            variant = self.variant or CLEAN
            if variant["id"] != "clean" and row["subclass"] in self.config["histology_leaves"]:
                image = perturb_stain(image, variant["gains"], variant["biases"])
            for step in self.transform.transforms[1:]:
                image = step(image)
            tensor = image
        return tensor, self.classes.index(row["subclass"])


def validation_proxy(rows: list[dict], classes: list[str], per_leaf: int, seed: int) -> list[dict]:
    selected = []
    for leaf in classes:
        candidates = [row for row in rows if row["subclass"] == leaf and row["split"] == "val"]
        candidates.sort(key=lambda row: hashlib.sha256(f"{seed}|validation|{row['relative_path']}".encode()).hexdigest())
        if len(candidates) < per_leaf:
            raise ValueError("Insufficient validation rows for proxy")
        selected.extend(candidates[:per_leaf])
    return sorted(selected, key=lambda row: row["relative_path"])


def content_digest(rows: list[dict], root: Path) -> str:
    digest = hashlib.sha256()
    for i, row in enumerate(rows, start=1):
        relative = row["relative_path"]
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError(f"Missing/unsafe training-validation image: {relative}")
        digest.update((relative + "\0" + sha256_file(path) + "\n").encode())
        if i % 10000 == 0:
            print(f"Train/validation image integrity: {i}/{len(rows)}", flush=True)
    return digest.hexdigest()


def model_from_initial(checkpoint: Path, config: dict, classes: list[str], device: str):
    initial, _ = validate_initial_checkpoint(checkpoint, config["init_checkpoint_sha256"],
                                            "resnet18", "subclass", classes)
    torch.manual_seed(config["seed"])
    model = build_model("resnet18", len(classes), pretrained=False, fine_tune=True,
                        dropout=config["dropout"])
    model.load_state_dict(initial["model_state_dict"], strict=True)
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith(("layer4.", "fc."))
    model.to(device)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if count != config["trainable_parameter_count"]:
        raise ValueError(f"Unexpected trainable parameter count: {count}")
    return model


def prepare(args) -> dict:
    config_path = Path(args.config).resolve()
    config = read_json(config_path)
    if config["arms"] != ["control", "stain"] or config["model"] != "resnet18":
        raise ValueError("Expected the source-only two-arm ResNet18 contract")
    policy = config["stain_policy"]
    if not 0 <= policy["probability"] <= 1 or len(config["validation_variants"]) != 4:
        raise ValueError("Invalid stain probability/validation variants")
    if config["evaluation_contract"]["external_training_or_selection"] is not False:
        raise ValueError("External training/selection is forbidden by this experiment")
    root = Path(args.data_dir).resolve()
    output = Path(args.output_dir).resolve()
    checkpoint = Path(args.init_checkpoint).resolve()
    split = resolve_project_path(config["split_manifest"])
    require_hash(split, config["split_sha256"])
    require_hash(checkpoint, config["init_checkpoint_sha256"])
    live = read_json(resolve_project_path(config["live_config"]))
    classes = live["class_names"]
    with split.open(encoding="utf-8-sig", newline="") as handle:
        # Test rows are read as manifest metadata only; no test path is opened here.
        rows = [row for row in csv.DictReader(handle) if row["split"] in ("train", "val")]
    if len({row["relative_path"] for row in rows}) != len(rows):
        raise ValueError("Duplicate train/validation paths")
    partitions = {key: sorted([row for row in rows if row["split"] == key], key=lambda r: r["relative_path"])
                  for key in ("train", "val")}
    for key, count_key, per_leaf in (("train", "train_count", "train_per_leaf"),
                                     ("val", "validation_count", "validation_per_leaf")):
        if len(partitions[key]) != config[count_key] or Counter(row["subclass"] for row in partitions[key]) != Counter({leaf: config[per_leaf] for leaf in classes}):
            raise ValueError(f"{key} membership/count mismatch")
    if not config["histology_leaves"] or not set(config["histology_leaves"]).issubset(classes):
        raise ValueError("Histology leaves must be a nonempty subset of the output classes")
    proxy = validation_proxy(partitions["val"], config["histology_leaves"], config["validation_proxy_per_leaf"], config["seed"])
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; select a T4 runtime")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    files = [Path(__file__).resolve(), config_path,
             ROOT / "src/evaluate_internal_robustness.py", ROOT / "src/train.py",
             ROOT / "src/training_support.py", ROOT / "src/predict_image.py",
             ROOT / "src/data_index.py", ROOT / "src/fixed_split_manifest.py", ROOT / "src/stain_augmentation.py",
             resolve_project_path(config["live_config"]), resolve_project_path(live["taxonomy"])]
    contract = {"experiment_id": config["experiment_id"], "config_sha256": sha256_file(config_path),
                "init_checkpoint_sha256": config["init_checkpoint_sha256"], "split_sha256": config["split_sha256"],
                "train_validation_content_sha256": content_digest(sorted(rows, key=lambda r: r["relative_path"]), root),
                "environment": runtime_environment(args.device),
                "dependencies": {str(path.relative_to(ROOT)): sha256_file(path) for path in files}}
    contract_path = output / "training_contract.json"
    if contract_path.exists():
        if read_json(contract_path) != contract:
            raise ValueError("Training resume contract changed; retain the old run and inspect the mismatch")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Nonempty training output has no contract")
        atomic_json(contract_path, contract)
    atomic_json(output / "config_snapshot.json", config)
    write_csv(output / "validation_proxy.csv", proxy)
    return {"config": config, "classes": classes, "root": root, "output": output,
            "init": checkpoint, "partitions": partitions, "proxy": proxy,
            "contract_hash": sha256_file(contract_path), "device": args.device}


def make_loader(dataset, config: dict, device: str):
    return DataLoader(dataset, batch_size=config["batch_size"], shuffle=False,
                      num_workers=config["workers"], pin_memory=device == "cuda",
                      generator=torch.Generator().manual_seed(config["seed"] + 100000))


def supported_metrics(matrix: np.ndarray, classes: list[str]) -> dict:
    metrics = metrics_from_matrix(matrix, classes)
    supported = [name for i, name in enumerate(classes) if matrix[i].sum() > 0]
    metrics["macro_f1"] = float(np.mean([metrics["per_class"][name]["f1"] for name in supported]))
    metrics["macro_average_over"] = supported
    metrics["prediction_choices"] = len(classes)
    return metrics


def evaluate(model, rows: list[dict], context: dict, transform, variant: dict) -> dict:
    config, classes = context["config"], context["classes"]
    matrix = np.zeros((len(classes), len(classes)), dtype=np.int64)
    dataset = ExperimentDataset(rows, context["root"], classes, transform, config, variant=variant)
    model.eval()
    loss_sum = 0.
    with torch.inference_mode():
        for images, target in make_loader(dataset, config, context["device"]):
            outputs = model(images.to(context["device"]))
            loss_sum += float(torch.nn.functional.cross_entropy(outputs, target.to(context["device"]), reduction="sum"))
            prediction = outputs.argmax(dim=1).cpu().numpy()
            np.add.at(matrix, (target.numpy(), prediction), 1)
    result = supported_metrics(matrix, classes)
    result["loss"] = loss_sum / len(rows)
    return result


def selection(clean_f1: float, corrupted_f1: list[float], floor: float) -> tuple[bool, float]:
    if len(corrupted_f1) != 4 or not np.isfinite([clean_f1, *corrupted_f1]).all():
        raise ValueError("Four finite stain-validation scores required")
    return clean_f1 >= floor, .5 * clean_f1 + .5 * sum(corrupted_f1) / 4

def train_batches(model, optimizer, rows, context, transform, arm, state, persist) -> None:
    config, classes = context["config"], context["classes"]
    epoch = state["epoch"]
    order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(config["seed"] + epoch)).tolist()
    ordered = [rows[i] for i in order]
    offset = state["next_batch"] * config["batch_size"]
    dataset = ExperimentDataset(ordered[offset:], context["root"], classes, transform, config, arm=arm, epoch=epoch)
    if state["next_batch"]:
        torch.set_rng_state(state["torch_rng"])
        if context["device"] == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    else:
        torch.manual_seed(config["seed"] + epoch)
        if context["device"] == "cuda":
            torch.cuda.manual_seed_all(config["seed"] + epoch)
    set_training_mode(model, True)
    criterion = torch.nn.CrossEntropyLoss()
    total_batches = math.ceil(len(rows) / config["batch_size"])
    matrix = np.array(state["train_matrix"], dtype=np.int64)
    for images, target in make_loader(dataset, config, context["device"]):
        images, target = images.to(context["device"]), target.to(context["device"])
        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = criterion(outputs, target)
        loss.backward()
        optimizer.step()
        prediction = outputs.detach().argmax(dim=1).cpu().numpy()
        np.add.at(matrix, (target.cpu().numpy(), prediction), 1)
        state["train_loss_sum"] += float(loss.detach()) * len(target)
        state["next_batch"] += 1
        state["train_matrix"] = matrix.tolist()
        if state["next_batch"] % 50 == 0 or state["next_batch"] == total_batches:
            print(f"{arm} epoch {epoch}/{config['epochs']} batch {state['next_batch']}/{total_batches}", flush=True)
        if state["next_batch"] % config["checkpoint_every_batches"] == 0 or state["next_batch"] == total_batches:
            persist()
            print(f"CHECKPOINT {arm} epoch={epoch} completed_batches={state['next_batch']}", flush=True)


def history_plot(history: list[dict], output: Path, arm: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for key in ("train_macro_f1", "clean_validation_macro_f1", "corrupted_validation_macro_f1"):
        axes[0].plot([r["epoch"] for r in history], [r[key] for r in history], label=key)
    axes[0].set(ylim=(0, 1.01), xlabel="Epoch", ylabel="Macro-F1", title=arm)
    axes[0].legend(fontsize=7)
    axes[1].plot([r["epoch"] for r in history], [r["selection_score"] for r in history], marker="o")
    axes[1].set(xlabel="Epoch", ylabel="Validation selection score")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def train_arm(context: dict, arm: str) -> dict:
    config, classes = context["config"], context["classes"]
    folder = context["output"] / arm
    folder.mkdir(exist_ok=True)
    summary_path = folder / "training_summary.json"
    if summary_path.exists():
        summary = read_json(summary_path)
        if summary["training_contract_sha256"] != context["contract_hash"]:
            raise ValueError("Completed arm belongs to another contract")
        if summary["eligible_checkpoint"]:
            require_hash(folder / "best_model.pth", summary["checkpoint_sha256"])
        print(f"RESUME {arm}: completed arm verified and skipped", flush=True)
        return summary
    model = model_from_initial(context["init"], config, classes, context["device"])
    _, transform = build_transforms(config["image_size"], "none", "imagenet")
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", **config["scheduler"])
    pointer = folder / "last_checkpoint.json"
    state = {"epoch": 1, "next_batch": 0, "train_loss_sum": 0.0,
             "train_matrix": np.zeros((len(classes), len(classes)), dtype=int).tolist(),
             "history": [], "best": None}
    active_slot = None
    if pointer.exists():
        entry = read_json(pointer)
        if entry["file"] not in ("checkpoint_a.pth", "checkpoint_b.pth"):
            raise ValueError("Invalid checkpoint pointer")
        active_slot = entry["file"]
        require_hash(folder / active_slot, entry["sha256"])
        payload = torch.load(folder / active_slot, map_location="cpu", weights_only=True)
        if payload["training_contract_sha256"] != context["contract_hash"] or payload["arm"] != arm:
            raise ValueError("Last checkpoint contract/arm mismatch")
        model.load_state_dict(payload["model_state_dict"])
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        scheduler.load_state_dict(payload["scheduler_state_dict"])
        state = payload["state"]
        print(f"RESUME {arm}: epoch={state['epoch']}, completed_batches={state['next_batch']}", flush=True)

    def persist():
        nonlocal active_slot
        state["torch_rng"] = torch.get_rng_state()
        state["cuda_rng"] = torch.cuda.get_rng_state_all() if context["device"] == "cuda" else []
        # Two slots keep the previously committed checkpoint recoverable if saving is interrupted.
        slot = "checkpoint_b.pth" if active_slot == "checkpoint_a.pth" else "checkpoint_a.pth"
        save_last_checkpoint(folder / slot, {"training_contract_sha256": context["contract_hash"], "arm": arm,
                                   "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                                   "scheduler_state_dict": scheduler.state_dict(), "state": state})
        atomic_json(pointer, {"file": slot, "sha256": sha256_file(folder / slot),
                              "epoch": state["epoch"], "next_batch": state["next_batch"]})
        active_slot = slot

    while state["epoch"] <= config["epochs"]:
        train_batches(model, optimizer, context["partitions"]["train"], context, transform, arm, state, persist)
        clean = evaluate(model, context["partitions"]["val"], context, transform, CLEAN)
        corrupted = {}
        for variant in config["validation_variants"]:
            corrupted[variant["id"]] = evaluate(model, context["proxy"], context, transform, variant)
            print(f"VALIDATION {arm} {variant['id']}: {corrupted[variant['id']]['macro_f1']:.6f}", flush=True)
        eligible, score = selection(clean["macro_f1"], [m["macro_f1"] for m in corrupted.values()],
                                    config["clean_validation_macro_f1_floor"])
        train_metrics = metrics_from_matrix(np.array(state["train_matrix"]), classes)
        row = {"epoch": state["epoch"], "train_loss": state["train_loss_sum"] / config["train_count"],
               "train_accuracy": train_metrics["accuracy"], "train_macro_f1": train_metrics["macro_f1"],
               "clean_validation_macro_f1": clean["macro_f1"],
               "clean_validation_loss": clean["loss"], "clean_validation_accuracy": clean["accuracy"],
               "corrupted_validation_macro_f1": sum(m["macro_f1"] for m in corrupted.values()) / 4,
               "selection_score": score, "eligible": eligible,
               "learning_rate": optimizer.param_groups[0]["lr"]}
        state["history"].append(row)
        if eligible and (state["best"] is None or score > state["best"]["selection_score"]):
            best_path = folder / f"selected_epoch_{state['epoch']:02d}.pth"
            save_last_checkpoint(best_path, {"class_names": classes, "model_state_dict": model.state_dict(),
                "training_contract_sha256": context["contract_hash"], "epoch": state["epoch"],
                "args": {"model": "resnet18", "target_level": "subclass", "image_size": config["image_size"],
                         "normalization": "imagenet", "dropout": config["dropout"], "fine_tune": True}})
            state["best"] = {**row, "checkpoint_file": best_path.name, "checkpoint_sha256": sha256_file(best_path)}
            atomic_json(folder / "best_validation_metrics.json", {"clean": clean, "corrupted": corrupted, "selection": row})
        scheduler.step(score)
        print("EPOCH COMPLETE:", arm, json.dumps(row), flush=True)
        state.update(epoch=state["epoch"] + 1, next_batch=0, train_loss_sum=0.0,
                     train_matrix=np.zeros((len(classes), len(classes)), dtype=int).tolist())
        persist()
        write_csv(folder / "history.csv", state["history"])
    if state["best"] is not None:
        selected = folder / state["best"]["checkpoint_file"]
        require_hash(selected, state["best"]["checkpoint_sha256"])
        temporary = folder / "best_model.pth.tmp"
        shutil.copyfile(selected, temporary)
        temporary.replace(folder / "best_model.pth")
        require_hash(folder / "best_model.pth", state["best"]["checkpoint_sha256"])
    write_csv(folder / "history.csv", state["history"])
    history_plot(state["history"], folder / "learning_curves.png", arm)
    summary = {"status": "source_only_stain_arm_training_complete", "arm": arm,
               "training_contract_sha256": context["contract_hash"], "epochs_completed": len(state["history"]),
               "eligible_checkpoint": state["best"] is not None, "best": state["best"],
               "checkpoint_sha256": state["best"]["checkpoint_sha256"] if state["best"] else None,
               "test_evaluated": False, "external_evaluated": False}
    atomic_json(summary_path, summary)
    return summary


def preview(args) -> None:
    """Open one deterministic training example per class, with no model or inference."""
    config = read_json(Path(args.config))
    split = resolve_project_path(config["split_manifest"])
    require_hash(split, config["split_sha256"])
    classes = read_json(resolve_project_path(config["live_config"]))["class_names"]
    with split.open(encoding="utf-8-sig", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["split"] == "train"]
    if Counter(r["subclass"] for r in rows) != Counter({leaf: config["train_per_leaf"] for leaf in classes}):
        raise ValueError("Training preview membership/count mismatch")
    selected = [min((r for r in rows if r["subclass"] == leaf),
                    key=lambda r: hashlib.sha256(f"{config['seed']}|preview|{r['relative_path']}".encode()).hexdigest())
                for leaf in classes]
    root, folder = Path(args.data_dir).resolve(), Path(args.output_dir).resolve()
    digest = content_digest(selected, root)
    folder.mkdir(parents=True, exist_ok=True)
    _, transform = build_transforms(config["image_size"], "none", "imagenet")
    changes = []
    for start in range(0, len(selected), 4):
        batch = selected[start:start+4]
        fig, axes = plt.subplots(len(batch), 6, figsize=(15, len(batch)*2.5), squeeze=False)
        for i, row in enumerate(batch):
            with Image.open(root / row["relative_path"]) as opened:
                image = transform.transforms[0](opened.convert("RGB"))
            active = row["subclass"] in config["histology_leaves"]
            examples = [("source", image)]
            for variant in config["validation_variants"]:
                changed = perturb_stain(image, variant["gains"], variant["biases"]) if active else image
                examples.append((variant["id"], changed))
            sampled = random_stain(image, keyed_rng(config["seed"], 0, row["relative_path"], "preview"), config) if active else image
            examples.append(("sampled style", sampled))
            mean_delta = float(np.abs(np.asarray(image, dtype=float)-np.asarray(sampled, dtype=float)).mean())
            changes.append({**row, "stain_policy_applied": active, "mean_abs_rgb_change": mean_delta})
            for j, (title, shown) in enumerate(examples):
                axes[i, j].imshow(shown)
                axes[i, j].set_title(title if i == 0 else "", fontsize=9)
                axes[i, j].axis("off")
            axes[i, 0].set_ylabel(row["subclass"], fontsize=8)
            axes[i, 0].text(0, -0.07, row["subclass"], transform=axes[i, 0].transAxes, fontsize=8)
        fig.suptitle("TRAINING examples only | fixed H&E styles; other modalities unchanged", fontsize=11)
        fig.tight_layout()
        fig.savefig(folder / f"stain_preview_{start//4+1:02d}.png", dpi=130)
        plt.close(fig)
    write_csv(folder / "preview_samples.csv", changes)
    atomic_json(folder / "preview_report.json", {
        "status": "source_only_stain_training_preview_complete", "training_started": False,
        "config_sha256": sha256_file(Path(args.config)), "split_sha256": config["split_sha256"],
        "train_only_image_content_sha256": digest, "sample_count": len(selected),
        "histology_count": sum(r["stain_policy_applied"] for r in changes),
        "non_histology_max_mean_abs_change": max((r["mean_abs_rgb_change"] for r in changes if not r["stain_policy_applied"]), default=0.),
        "test_images_opened": 0, "external_images_opened": 0,
        "purpose": "Color policy QC only; not training, model inference or medical validation."
    })
    print("TRAINING-ONLY PREVIEW:", folder, flush=True)


def run(args) -> None:
    if args.stage == "preview":
        preview(args)
        return
    context = prepare(args)
    config = context["config"]
    if args.stage == "preflight":
        model = model_from_initial(context["init"], config, context["classes"], context["device"])
        report = {"status": "source_only_stain_training_preflight_complete",
                  "train": len(context["partitions"]["train"]), "validation": len(context["partitions"]["val"]),
                  "stain_validation_proxy": len(context["proxy"]), "test_images_opened": 0,
                  "external_images_used": 0, "prediction_choices": len(context["classes"]),
                  "histology_training_images": sum(r["subclass"] in config["histology_leaves"] for r in context["partitions"]["train"]),
                  "maximum_optimizer_updates_per_arm": math.ceil(config["train_count"] / config["batch_size"]) * config["epochs"],
                  "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                  "arms": config["arms"], "epochs_per_arm": config["epochs"],
                  "clean_macro_f1_floor": config["clean_validation_macro_f1_floor"],
                  "training_started": False, "training_contract_sha256": context["contract_hash"]}
        atomic_json(context["output"] / "preflight_report.json", report)
        print(json.dumps(report, indent=2), flush=True)
        return
    preflight_path = context["output"] / "preflight_report.json"
    if not preflight_path.is_file() or read_json(preflight_path)["training_contract_sha256"] != context["contract_hash"]:
        raise ValueError("Run preflight with this exact contract before training")
    summaries = {arm: train_arm(context, arm) for arm in config["arms"]}
    report = {"status": "source_only_stain_training_complete", "arms": summaries,
              "training_contract_sha256": context["contract_hash"], "test_evaluated": False,
              "external_evaluated": False,
              "ready_for_comparison": all(row["eligible_checkpoint"] for row in summaries.values())}
    atomic_json(context["output"] / "training_summary.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preview", "preflight", "train"), required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--init-checkpoint", default="", help="Required for preflight/train, not preview")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
