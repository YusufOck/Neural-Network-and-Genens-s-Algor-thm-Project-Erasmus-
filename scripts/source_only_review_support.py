"""Read-only package integrity and source-contract checks shared by the three audits."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def verify_package(archive):
    names = archive.namelist()
    assert len(names) == len(set(names))
    manifest = json.loads(archive.read("hash_manifest.json"))
    items = manifest["artifacts"]
    assert len(items) == len({row["name"] for row in items})
    assert set(names) == {row["name"] for row in items} | {"hash_manifest.json"}
    for item in items:
        path = (ROOT / item["name"]).resolve()
        assert path.is_relative_to(ROOT.resolve()), item["name"]
        with archive.open(item["name"]) as handle:
            digest = hashlib.sha256()
            size = 0
            while block := handle.read(1024*1024):
                digest.update(block)
                size += len(block)
        assert size == item["size_bytes"] and digest.hexdigest() == item["sha256"], item["name"]
    return manifest


def verify_contract(contract, summary, stage):
    config_path = ROOT / "config/source_only_stain_comparison_v1.json"
    config = json.loads(config_path.read_bytes())
    selected_path = ROOT / config["selected_checkpoints"]
    selected = json.loads(selected_path.read_bytes())
    training = ROOT / config["training_evidence_dir"]
    assert contract["stage"] == stage and not contract["organ_input"]
    assert contract["does_not_train_or_select_a_model"] and contract["prediction_choices"] == 26
    assert contract["checkpoint_sha256"] == summary["checkpoints"] == {
        arm: selected["arms"][arm]["checkpoint_sha256"] for arm in ("control", "stain")}
    assert contract["training_contract_sha256"] == selected["training_contract_sha256"]
    assert contract["training_summary_sha256"] == sha((training / "training_summary.json").read_bytes())
    assert contract["selected_checkpoint_record_sha256"] == sha(selected_path.read_bytes())
    assert contract["config_sha256"] == sha(config_path.read_bytes())
    assert contract["comparison_code_sha256"] == sha((ROOT / "src/compare_source_only_stain.py").read_bytes())
    for relative, expected in contract["comparison_dependencies"].items():
        path = (ROOT / relative).resolve()
        assert path.is_relative_to(ROOT.resolve())
        assert sha(path.read_bytes()) == expected, relative
    assert contract["environment"]["device"] == "cuda"
    return config
