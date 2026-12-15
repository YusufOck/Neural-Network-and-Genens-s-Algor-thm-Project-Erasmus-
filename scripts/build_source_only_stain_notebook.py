"""Build the standalone five-cell source-only training notebook (no training here)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "notebooks/resnet18_source_only_stain_colab.ipynb"
DEPENDENCIES = [
    "src/train_source_only_stain.py", "src/stain_augmentation.py",
    "src/evaluate_internal_robustness.py", "src/train.py", "src/training_support.py",
    "src/predict_image.py", "src/data_index.py", "src/fixed_split_manifest.py",
    "config/source_only_stain_training_v1.json", "config/live_demo_resnet18_lastblock_v1.json",
    "config/label_taxonomy.json", "research/splits/practical_leakage_reduced_split_v1.csv",
]


def build(destination=DESTINATION):
    pins = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in DEPENDENCIES}
    cells = []

    def add(kind, text):
        cell = {"cell_type": kind, "id": f"source-only-{len(cells):02d}",
                "metadata": {}, "source": text.strip().splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add("markdown", """
# Source-only H&E augmentation: matched ResNet18 training
**Mehmet Yusuf Ocak — Erasmus | Neural Networks and Genetic Algorithms**

This notebook prepares and trains two matched arms using only the existing **91,000 training**
and **19,500 validation** images. All 26 output choices remain available. No organ is provided
at inference; no external image, label, stain template or target statistic enters training/selection.

Both arms start from the original **last-block epoch 11** checkpoint. Each runs **6 epochs**, with
layer4+fc trainable and learning rate 3e-5. The control uses the common flip/rotation augmentation;
the stain arm additionally perturbs fixed H/E optical-density coordinates on 75% of the 12 H&E
training subclasses. MRI, CT, blood and Pap examples receive the common augmentation only.
No crop is used. This is a bounded exploratory follow-up; an external accuracy gain is not guaranteed.

Run code cells **1–3**, inspect the preflight and training-only color previews. Cell 4 starts/resumes
training only after its flag is True. Cell 5 downloads training evidence. Keep all checkpoints in Drive.
After interruption: reconnect T4, run 1–3, then 4. Progress is committed every 250 batches using two
alternating slots; only work after the last committed checkpoint may need repeating.

This notebook does **not** evaluate the test set or external cohorts. After the training package is
reviewed, freeze both validation-selected checkpoints before preparing the separate comparisons.
Historical external failures remain part of the project record.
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
    add("markdown", "## 2. Verify frozen inputs and extract/reuse the original dataset")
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
    assert file_hash(PROJECT_ROOT / name) == expected, f'Code/config hash mismatch: {name}. Open the current GitHub notebook.'
CONFIG_PATH = PROJECT_ROOT / 'config/source_only_stain_training_v1.json'
CONFIG = json.loads(CONFIG_PATH.read_text())
INIT_CHECKPOINT = MY_DRIVE / 'NNGA_OUTPUTS/resnet18_lastblock_finetune_v1/best_model.pth'
assert INIT_CHECKPOINT.is_file(), f'Keep the original last-block checkpoint in Drive: {INIT_CHECKPOINT}'
assert file_hash(INIT_CHECKPOINT) == CONFIG['init_checkpoint_sha256'], 'Initialization checkpoint mismatch.'
ZIP_PATH = MY_DRIVE / 'NNGA_DATA/Multi Cancer.zip'
DATA_BASE = Path('/content/NNGA_DATA')
DATASET_ROOT = DATA_BASE / 'Multi Cancer/Multi Cancer'
OUTPUT_DIR = MY_DRIVE / 'NNGA_OUTPUTS/resnet18_source_only_stain_training_v1'
with (PROJECT_ROOT / CONFIG['split_manifest']).open(encoding='utf-8-sig', newline='') as handle:
    required_paths = [r['relative_path'] for r in csv.DictReader(handle) if r['split'] in ('train', 'val')]
assert len(required_paths) == 110500
ready = DATASET_ROOT.is_dir() and all((DATASET_ROOT / p).is_file() for p in required_paths)
if not ready:
    assert ZIP_PATH.is_file(), f'Missing original dataset ZIP: {ZIP_PATH}'
    DATA_BASE.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH) as archive:
        required_bytes = sum(item.file_size for item in archive.infolist()) + 2 * 1024**3
        assert shutil.disk_usage(DATA_BASE).free >= required_bytes, 'Insufficient Colab local disk space.'
        for item in archive.infolist():
            assert (DATA_BASE / item.filename).resolve().is_relative_to(DATA_BASE.resolve()), 'Unsafe ZIP member.'
        print('Extracting the original Multi Cancer ZIP; this may take a few minutes...', flush=True)
        started = time.perf_counter()
        archive.extractall(DATA_BASE)
    print(f'Extraction complete: {(time.perf_counter()-started)/60:.1f} minutes')
    if not (DATASET_ROOT / 'ALL').is_dir():
        candidates = [p.parent for p in DATA_BASE.rglob('ALL') if p.is_dir() and (p.parent / 'Brain Cancer').is_dir()]
        assert len(candidates) == 1, f'Expected one dataset root, found {len(candidates)}.'
        DATASET_ROOT = candidates[0]
assert all((DATASET_ROOT / p).is_file() for p in required_paths), 'Incomplete train/validation extraction.'
print('Git commit:', subprocess.check_output(['git', '-C', str(PROJECT_ROOT), 'rev-parse', 'HEAD'], text=True).strip())
print('Frozen source/config/split/initial checkpoint hashes: VERIFIED')
print('Dataset:', DATASET_ROOT)
print('Persistent output:', OUTPUT_DIR)
""")
    add("markdown", "## 3. Preflight and training-only color policy preview; no training")
    add("code", """
import torch, torchvision, numpy, PIL, sklearn
print('Python:', sys.version.split()[0], '| torch:', torch.__version__, '| torchvision:', torchvision.__version__)
print('NumPy:', numpy.__version__, '| Pillow:', PIL.__version__, '| sklearn:', sklearn.__version__)
print('CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')
assert torch.cuda.is_available(), 'Select a T4 GPU runtime.'

def run_logged(command, label):
    log = OUTPUT_DIR.parent / f'{label}_{time.strftime("%Y%m%d_%H%M%S")}.log'
    print('Command:', ' '.join(map(str, command)), '\\nLog:', log, flush=True)
    with log.open('w', encoding='utf-8') as handle:
        with subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1) as process:
            for line in process.stdout:
                print(line, end='', flush=True)
                handle.write(line)
                handle.flush()
            result = process.wait()
    assert result == 0, f'Stage failed (code {result}). Send the log to Codex: {log}'

train_base = [sys.executable, '-u', str(PROJECT_ROOT / 'src/train_source_only_stain.py'),
              '--data-dir', str(DATASET_ROOT), '--init-checkpoint', str(INIT_CHECKPOINT),
              '--config', str(CONFIG_PATH), '--output-dir', str(OUTPUT_DIR), '--device', 'cuda']
run_logged(train_base + ['--stage', 'preflight'], 'source_only_stain_preflight')
report = json.loads((OUTPUT_DIR / 'preflight_report.json').read_text())
assert report['train'] == 91000 and report['validation'] == 19500
assert report['prediction_choices'] == 26 and report['external_images_used'] == 0
assert report['test_images_opened'] == 0 and not report['training_started']
preview_command = [sys.executable, '-u', str(PROJECT_ROOT / 'src/train_source_only_stain.py'),
                   '--stage', 'preview', '--data-dir', str(DATASET_ROOT), '--config', str(CONFIG_PATH),
                   '--output-dir', str(OUTPUT_DIR / 'preview'), '--device', 'cpu']
run_logged(preview_command, 'source_only_stain_preview')
from IPython.display import display, Image as DisplayImage
for sheet in sorted((OUTPUT_DIR / 'preview').glob('stain_preview_*.png')):
    display(DisplayImage(filename=str(sheet)))
print('PREFLIGHT PASSED. Training has not started. Inspect the training-only previews before cell4.')
""")
    add("markdown", "## 4. Start/resume both training arms after inspecting preflight and previews")
    add("code", """
AUTHORIZE_SOURCE_ONLY_TRAINING = False
assert AUTHORIZE_SOURCE_ONLY_TRAINING, 'Set True only after reviewing the successful preflight and color previews.'
assert 'train_base' in globals(), 'In a new runtime, run cells1-3 first.'
summary_path = OUTPUT_DIR / 'training_summary.json'
if summary_path.is_file():
    print('Training already completed. Do not retrain; download evidence using cell5.')
    print(json.loads(summary_path.read_text()))
else:
    run_logged(train_base + ['--stage', 'train'], 'source_only_stain_training')
""")
    add("markdown", "## 5. Download training evidence; retain all checkpoint files in Drive")
    add("code", """
summary_path = OUTPUT_DIR / 'training_summary.json'
assert summary_path.is_file(), 'Training is incomplete. Resume cell4; do not delete the output folder.'
summary = json.loads(summary_path.read_text())
assert summary['status'] == 'source_only_stain_training_complete'
assert not summary['test_evaluated'] and not summary['external_evaluated']
for arm in CONFIG['arms']:
    result = summary['arms'][arm]
    if result['eligible_checkpoint']:
        assert file_hash(OUTPUT_DIR / arm / 'best_model.pth') == result['checkpoint_sha256']
    print(arm, '| epochs:', result['epochs_completed'], '| eligible:', result['eligible_checkpoint'], '| best:', result['best'])
evidence = sorted(p for p in OUTPUT_DIR.rglob('*') if p.is_file()
                  and p.suffix.lower() not in ('.pth', '.tmp') and p.name != 'evidence_hash_manifest.json'
                  and 'comparison' not in p.relative_to(OUTPUT_DIR).parts)
manifest = {'status': 'source_only_stain_training_evidence', 'test_evaluated': False, 'external_evaluated': False,
            'artifacts': [{'name': p.relative_to(OUTPUT_DIR).as_posix(), 'sha256': file_hash(p), 'size_bytes': p.stat().st_size} for p in evidence]}
manifest_path = OUTPUT_DIR / 'evidence_hash_manifest.json'
manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
review_zip = OUTPUT_DIR.parent / 'resnet18_source_only_stain_training_v1_review_package.zip'
with zipfile.ZipFile(review_zip, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
    for path in evidence + [manifest_path]:
        archive.write(path, path.relative_to(OUTPUT_DIR).as_posix())
print('Training package:', review_zip)
print('Package SHA-256:', file_hash(review_zip))
print('Ready for later frozen-checkpoint comparison:', summary['ready_for_comparison'])
print('Keep checkpoints in Drive:', OUTPUT_DIR)
files.download(str(review_zip))
""")
    notebook = {"cells": cells, "metadata": {"colab": {"name": DESTINATION.name},
                "kernelspec": {"display_name": "Python 3", "name": "python3"},
                "language_info": {"name": "python"}, "accelerator": "GPU"}, "nbformat": 4, "nbformat_minor": 5}
    destination = Path(destination)
    destination.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return notebook


if __name__ == "__main__":
    build()
    print(DESTINATION)
