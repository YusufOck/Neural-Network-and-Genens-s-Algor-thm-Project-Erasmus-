"""Build a restart-safe inference-only comparison notebook; historical notebooks are read only."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "notebooks/resnet18_source_only_stain_comparison_colab.ipynb"


def build(destination=DESTINATION):
    config = json.loads((ROOT / "config/source_only_stain_comparison_v1.json").read_text())
    training = json.loads((ROOT / config["training_config"]).read_text())
    contract = json.loads((ROOT / config["training_evidence_dir"] / "training_contract.json").read_text())
    crc_config = json.loads((ROOT / config["crc_config"]).read_text())
    paths = set(contract["dependencies"]) | set(crc_config["dependencies"]) | {
        "src/compare_source_only_stain.py", "src/evaluate_external_crc7k.py",
        "src/evaluate_external_lunghist700_scale_sensitivity.py", "config/source_only_stain_comparison_v1.json",
        config["selected_checkpoints"], config["training_config"], config["internal_audit_config"],
        config["external_audit_config"], config["crc_config"], config["split_manifest"],
        config["historical_internal_manifest"], config["historical_external_summary"], config["historical_crc_summary"],
        Path(config["historical_crc_summary"]).with_name("predictions.json").as_posix(),
        (Path(config["training_evidence_dir"]) / "training_summary.json").as_posix(),
        (Path(config["training_evidence_dir"]) / "evidence_hash_manifest.json").as_posix(),
    }
    pins = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sorted(paths)}
    cells = []
    def add(kind, text):
        cell = {"cell_type": kind, "id": f"stain-compare-{len(cells):02d}", "metadata": {},
                "source": text.strip().splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add("markdown", """
# Source-only stain training: frozen-model comparison
**Mehmet Yusuf Ocak — Erasmus | Neural Networks and Genetic Algorithms**

No training occurs here. The control epoch2 and stain epoch5 checkpoints were selected using
validation only and are fixed before these evaluations. Both predict freely among **all26
classes**, without a supplied organ. Report every declared cohort and variant.

Run **code cells1–3** first: mount Drive, verify pinned code/evidence and both checkpoint bytes,
then run a model-loading preflight without image inference. The large Multi Cancer ZIP is
not needed for this preflight or either external stage.

| Code cell | Action |
|---|---|
|4|CRC: all1,974 eligible colon images, unrestricted26-way primary predictions|
|5|Download the CRC review package|
|6|LungHist700: all691 images and all four declared input variants|
|7|Download the LungHist700 review package|
|8|Internal test: all19,500 images under all16 conditions; requires original Multi Cancer ZIP|
|9|Download the internal review package|

Each inference stage has its own False flag. Enable the stage you intend to run after preflight.
CRC/Lung stages save every256/128 images; internal stages save every1,500 images. On a runtime
reset, rerun1–3 then the interrupted stage. Hash-verified completed chunks/stages are skipped.
Downloads and extraction can take minutes; the full16-condition internal comparison is longer.

The historical model is context; the matched control/stain comparison measures this intervention.
The previous external cohorts have already been observed, so this is exploratory follow-up.
High source validation scores do not establish independent-source generalization. Conditional
two-/three-leaf diagnostics remain secondary data and never replace primary26-way scores.
""")
    add("markdown", "## 1. Connect the original project Drive")
    add("code", """
from pathlib import Path
import csv, hashlib, json, shutil, subprocess, sys, time, zipfile
assert 'google.colab' in sys.modules, 'Run this notebook in Google Colab.'
from google.colab import drive, files
MY_DRIVE = Path('/content/drive/MyDrive')
if not MY_DRIVE.is_dir():
    drive.mount('/content/drive')
assert MY_DRIVE.is_dir(), 'Drive authorization did not complete.'
print('Drive connected:', MY_DRIVE)
""")
    add("markdown", "## 2. Verify code and both fixed model files; no dataset extraction yet")
    add("code", """
PROJECT_ROOT = Path('/content/NNGA')
REPOSITORY_URL = 'https://github.com/YusufOck/Neural-Network-and-Genens-s-Algor-thm-Project-Erasmus-.git'
if (PROJECT_ROOT / '.git').is_dir():
    subprocess.run(['git', '-C', str(PROJECT_ROOT), 'pull', '--ff-only'], check=True)
else:
    subprocess.run(['git', 'clone', REPOSITORY_URL, str(PROJECT_ROOT)], check=True)

def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

PINNED = """ + repr(pins) + """
for name, expected in PINNED.items():
    assert file_hash(PROJECT_ROOT / name) == expected, f'Frozen dependency mismatch: {name}. Open the current GitHub notebook.'
CONFIG_PATH = PROJECT_ROOT / 'config/source_only_stain_comparison_v1.json'
CONFIG = json.loads(CONFIG_PATH.read_text())
SELECTION = json.loads((PROJECT_ROOT / CONFIG['selected_checkpoints']).read_text())
TRAINING_ROOT = MY_DRIVE / 'NNGA_OUTPUTS/resnet18_source_only_stain_training_v1'
COMPARISON_ROOT = TRAINING_ROOT / 'comparison/source_only_stain_v1'
for arm in CONFIG['arms']:
    path = TRAINING_ROOT / arm / 'best_model.pth'
    assert path.is_file(), f'Missing selected model: {path}'
    assert file_hash(path) == SELECTION['arms'][arm]['checkpoint_sha256'], f'Selected checkpoint mismatch: {arm}'
    print(arm, '| frozen selected epoch:', SELECTION['arms'][arm]['selected_epoch'], '| checkpoint hash VERIFIED')
print('Git commit:', subprocess.check_output(['git', '-C', str(PROJECT_ROOT), 'rev-parse', 'HEAD'], text=True).strip())
print('Comparison output:', COMPARISON_ROOT)
print('No source ZIP or external dataset is required until its corresponding inference cell.')

def ensure_source_dataset():
    base = Path('/content/NNGA_DATA')
    root = base / 'Multi Cancer/Multi Cancer'
    with (PROJECT_ROOT / CONFIG['split_manifest']).open(encoding='utf-8-sig', newline='') as handle:
        required = [r['relative_path'] for r in csv.DictReader(handle) if r['split'] == 'test']
    assert len(required) == 19500
    if not root.is_dir() or not all((root / p).is_file() for p in required):
        archive_path = MY_DRIVE / 'NNGA_DATA/Multi Cancer.zip'
        assert archive_path.is_file(), f'Missing original source ZIP: {archive_path}'
        base.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive_path) as archive:
            assert shutil.disk_usage(base).free >= sum(x.file_size for x in archive.infolist()) + 2*1024**3
            for item in archive.infolist():
                assert (base / item.filename).resolve().is_relative_to(base.resolve()), 'Unsafe ZIP member'
            print('Extracting the original source ZIP for the internal test; this may take a few minutes...', flush=True)
            archive.extractall(base)
        if not (root / 'ALL').is_dir():
            candidates = [p.parent for p in base.rglob('ALL') if p.is_dir() and (p.parent / 'Brain Cancer').is_dir()]
            assert len(candidates) == 1, 'Expected one source dataset root.'
            root = candidates[0]
    assert all((root / p).is_file() for p in required), 'Incomplete source test extraction.'
    return root
""")
    add("markdown", "## 3. Preflight: load fixed checkpoints, verify training evidence; no image inference")
    add("code", """
import torch, torchvision, numpy, PIL, sklearn
print('Python:', sys.version.split()[0], '| torch:', torch.__version__, '| torchvision:', torchvision.__version__)
print('NumPy:', numpy.__version__, '| Pillow:', PIL.__version__, '| sklearn:', sklearn.__version__)
assert torch.cuda.is_available(), 'Select a T4 GPU runtime.'
print('GPU:', torch.cuda.get_device_name(0))

def run_logged(command, label):
    log_path = TRAINING_ROOT.parent / f'stain_comparison_{label}_{time.strftime("%Y%m%d_%H%M%S")}.log'
    print('Command:', ' '.join(map(str, command)), '\\nLog:', log_path, flush=True)
    with log_path.open('w', encoding='utf-8') as log:
        process = subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            result = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
    assert result == 0, f'Stage failed (code {result}). Preserve progress and send the log: {log_path}'

def download_review(stage):
    folder = COMPARISON_ROOT / stage
    assert (folder / 'summary.json').is_file(), f'{stage} is incomplete; resume that inference cell.'
    manifest = json.loads((folder / 'hash_manifest.json').read_text())
    for entry in manifest['artifacts']:
        path = (folder / entry['name']).resolve()
        assert path.is_relative_to(folder.resolve()), 'Unsafe artifact path.'
        assert path.stat().st_size == entry['size_bytes'] and file_hash(path) == entry['sha256'], f'Artifact mismatch: {path}'
    name = {'crc': 'resnet18_source_only_stain_crc_v1', 'external': 'resnet18_source_only_stain_lunghist_v1',
            'internal': 'resnet18_source_only_stain_internal_v1'}[stage]
    package = TRAINING_ROOT.parent / (name + '_review_package.zip')
    temporary = package.with_suffix('.partial.zip')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(folder.rglob('*')):
            if path.is_file() and path.suffix not in ('.tmp', '.pth'):
                archive.write(path, path.relative_to(folder).as_posix())
    temporary.replace(package)
    print('Review package:', package)
    print('SHA-256:', file_hash(package))
    files.download(str(package))

compare_base = [sys.executable, '-u', str(PROJECT_ROOT / 'src/compare_source_only_stain.py'),
                '--training-dir', str(TRAINING_ROOT), '--config', str(CONFIG_PATH), '--device', 'cuda']
run_logged(compare_base + ['--stage', 'preflight'], 'preflight')
preflight = json.loads((COMPARISON_ROOT / 'preflight/preflight_report.json').read_text())
assert preflight['status'] == 'source_only_stain_comparison_preflight_complete'
assert preflight['prediction_choices'] == 26 and not preflight['organ_input']
assert not preflight['image_inference_started']
print('PREFLIGHT PASSED. No training or image inference started. CRC cell4 is ready.')
""")
    add("markdown", "## 4. CRC comparison: all 1,974 eligible images, primary unrestricted26 outputs")
    add("code", """
RUN_CRC_COMPARISON = False
assert RUN_CRC_COMPARISON, 'Set True after a successful preflight.'
assert 'compare_base' in globals(), 'In a new runtime, run cells1-3 first.'
CRC_ARCHIVE = MY_DRIVE / 'NNGA_DATA/CRC-VAL-HE-7K.zip'
CRC_DIR = Path('/content/CRC7K_external_v1/extracted')
run_logged(compare_base + ['--stage', 'crc', '--crc-archive', str(CRC_ARCHIVE), '--crc-dir', str(CRC_DIR)], 'crc')
report = json.loads((COMPARISON_ROOT / 'crc/summary.json').read_text())
for model, result in report['results'].items():
    print('PRIMARY native26:', model, result['native_26_way'])
print('Paired comparison:', report['paired_native_control_vs_stain'])
""")
    add("markdown", "## 5. Download CRC evidence and return it for review")
    add("code", "download_review('crc')")
    add("markdown", "## 6. LungHist700 comparison: all 691 images, all four declared input variants")
    old = json.loads((ROOT / "notebooks/resnet18_controlled_robustness_training_colab.ipynb").read_text(encoding="utf-8"))
    old_external = "".join([c for c in old["cells"] if c["cell_type"] == "code"][7]["source"])
    preparation = old_external[old_external.index("import tempfile, urllib.request"):old_external.index("compare_base =")]
    # Reuse the already verified extractor/archive protocol, not the historical comparison call.
    preparation = preparation.replace("ARCHIVE = EXTERNAL_BASE / 'LungHist700.rar'", """ARCHIVE = EXTERNAL_BASE / 'LungHist700.rar'
RAR_CACHE = MY_DRIVE / 'NNGA_DATA/LungHist700.rar'
if not ARCHIVE.is_file() and RAR_CACHE.is_file():
    shutil.copyfile(RAR_CACHE, ARCHIVE)""")
    preparation = preparation.replace("candidates = [(p.parent.parent", """if not RAR_CACHE.is_file() or RAR_CACHE.stat().st_size != 670356405 or md5_file(RAR_CACHE) != '82cb8790152631eba41da228522ad0ef':
    RAR_CACHE.parent.mkdir(parents=True, exist_ok=True)
    cached_partial = RAR_CACHE.with_suffix('.download')
    shutil.copyfile(ARCHIVE, cached_partial)
    cached_partial.replace(RAR_CACHE)
candidates = [(p.parent.parent""")
    add("code", """
RUN_LUNG_COMPARISON = False
assert RUN_LUNG_COMPARISON, 'Set True after a successful preflight.'
assert 'compare_base' in globals(), 'In a new runtime, run cells1-3 first.'
""" + preparation + """
run_logged(compare_base + ['--stage', 'external', '--external-dir', str(EXTERNAL_DIR),
                          '--external-archive', str(ARCHIVE)], 'lung')
report = json.loads((COMPARISON_ROOT / 'external/summary.json').read_text())
for model, variants in report['results'].items():
    for variant in variants:
        print('PRIMARY native26:', model, variant['variant_id'], variant['metrics']['native_26_way'])
""")
    add("markdown", "## 7. Download LungHist700 evidence and return it for review")
    add("code", "download_review('external')")
    add("markdown", "## 8. Full internal comparison: all 19,500 test images and all 16 conditions")
    add("code", """
RUN_INTERNAL_COMPARISON = False
assert RUN_INTERNAL_COMPARISON, 'Set True after a successful preflight.'
assert 'compare_base' in globals(), 'In a new runtime, run cells1-3 first.'
DATASET_ROOT = ensure_source_dataset()
ORIGINAL_AUDIT = MY_DRIVE / 'NNGA_OUTPUTS/resnet18_internal_robustness_v1'
assert (ORIGINAL_AUDIT / 'hash_manifest.json').is_file(), 'Keep the original completed internal audit in Drive.'
run_logged(compare_base + ['--stage', 'internal', '--data-dir', str(DATASET_ROOT),
                          '--original-audit-dir', str(ORIGINAL_AUDIT)], 'internal')
report = json.loads((COMPARISON_ROOT / 'internal/summary.json').read_text())
print('Images:', report['image_count'], '| conditions:', report['variant_count'], '| new predictions:', report['new_prediction_count'])
""")
    add("markdown", "## 9. Download internal comparison evidence; retain all source weights in Drive")
    add("code", "download_review('internal')")
    notebook = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
                "metadata": {"colab": {"name": DESTINATION.name}, "accelerator": "GPU",
                             "kernelspec": {"display_name": "Python 3", "name": "python3"},
                             "language_info": {"name": "python"}}}
    Path(destination).write_text(json.dumps(notebook, indent=1, ensure_ascii=False)+"\n", encoding="utf-8", newline="\n")
    return notebook


if __name__ == "__main__":
    build()
    print(DESTINATION)
