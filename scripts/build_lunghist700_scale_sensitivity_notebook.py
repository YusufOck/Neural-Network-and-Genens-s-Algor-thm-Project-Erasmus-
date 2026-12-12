from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks" / "resnet18_external_lunghist700_clean_colab.ipynb"
TARGET = ROOT / "notebooks" / "resnet18_external_lunghist700_scale_sensitivity_v2_colab.ipynb"


def lines(source: str) -> list[str]:
    return source.splitlines(keepends=True)


notebook = json.loads(SOURCE.read_text(encoding="utf-8"))

notebook["cells"][0]["source"] = lines(
    """# Frozen ResNet18 LungHist700 scale-sensitivity audit v2

This notebook runs a **post-hoc preprocessing sensitivity audit** on the unchanged
26-leaf ResNet18 checkpoint. It never trains, fine-tunes, selects a checkpoint or changes
model weights. Four input-view methods were frozen before their results were seen, and all
four must be reported together. The already-known direct-resize v1 result is reproduced
first as an integrity gate.

Run code cells 1–4 first and inspect the preflight. The reportable sensitivity audit is
separately locked behind `AUTHORIZE_SCALE_SENSITIVITY_AUDIT = True`.
"""
)

notebook["cells"][3]["source"] = lines(
    "## 2. Load the locked repository and verify the frozen checkpoint/configuration\n"
)

notebook["cells"][4]["source"] = lines(
    """import hashlib, json, os, shutil, subprocess, time, urllib.request, zipfile

REPOSITORY_URL = 'https://github.com/YusufOck/Neural-Network-and-Genens-s-Algor-thm-Project-Erasmus-.git'
PROJECT_ROOT = Path('/content/NNGA')
CHECKPOINT = MY_DRIVE / 'NNGA_OUTPUTS/resnet18_lastblock_finetune_v1/best_model.pth'
DATA_BASE = Path('/content/LungHist700_external_v1')
ARCHIVE = DATA_BASE / 'LungHist700.rar'
EXTRACTED = DATA_BASE / 'extracted'
OUTPUT_DIR = MY_DRIVE / 'NNGA_OUTPUTS/resnet18_external_lunghist700_scale_sensitivity_v2'
REVIEW_ZIP = OUTPUT_DIR.parent / 'resnet18_external_lunghist700_scale_sensitivity_v2_review_package.zip'
DOWNLOAD_URL = 'https://ndownloader.figshare.com/files/45206104'
EXPECTED_ARCHIVE_SIZE = 670356405
EXPECTED_ARCHIVE_MD5 = '82cb8790152631eba41da228522ad0ef'
EXPECTED_CHECKPOINT_SHA256 = '538f2891075f0870e450cd6aa7eda0a5e06ecb73eefd14a4f6a0cd869759d54d'
EXPECTED_EVALUATOR_SHA256 = 'cdb9c26051c0cf178aa63545186f14550f8943181d56703ac7e4212123f83745'
EXPECTED_CONFIG_SHA256 = '1854e54c82e1ce16be2b43787035f80bdc488e302bd29fba7063bb533dfb728c'

if (PROJECT_ROOT / '.git').is_dir():
    subprocess.run(['git', '-C', str(PROJECT_ROOT), 'pull', '--ff-only'], check=True)
else:
    subprocess.run(['git', 'clone', REPOSITORY_URL, str(PROJECT_ROOT)], check=True)
COMMIT = subprocess.check_output(['git', '-C', str(PROJECT_ROOT), 'rev-parse', 'HEAD'], text=True).strip()
EVALUATOR = PROJECT_ROOT / 'src/evaluate_external_lunghist700_scale_sensitivity.py'
CONFIG = PROJECT_ROOT / 'config/external_lunghist700_scale_sensitivity_v2.json'

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def md5(path):
    digest = hashlib.md5(usedforsecurity=False)
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

assert CHECKPOINT.is_file(), f'Frozen checkpoint not found: {CHECKPOINT}'
assert sha256(CHECKPOINT) == EXPECTED_CHECKPOINT_SHA256, 'Checkpoint SHA-256 mismatch.'
assert sha256(EVALUATOR) == EXPECTED_EVALUATOR_SHA256, 'Evaluator SHA-256 mismatch.'
assert sha256(CONFIG) == EXPECTED_CONFIG_SHA256, 'Scale-sensitivity config SHA-256 mismatch.'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print('Repository and frozen inputs verified.')
print('Git commit:', COMMIT)
print('Evaluator SHA-256:', sha256(EVALUATOR))
print('Config SHA-256:', sha256(CONFIG))
print('Checkpoint SHA-256:', sha256(CHECKPOINT))
print('Permanent output:', OUTPUT_DIR)
"""
)

notebook["cells"][7]["source"] = lines(
    "## 4. Controlled preflight — inventory and four frozen variants, no inference\n"
)

notebook["cells"][8]["source"] = lines(
    """import torch, torchvision, numpy, PIL, sklearn, matplotlib
print('Python:', sys.version.split()[0])
print('PyTorch:', torch.__version__, '| torchvision:', torchvision.__version__)
print('NumPy:', numpy.__version__, '| Pillow:', PIL.__version__)
print('scikit-learn:', sklearn.__version__, '| matplotlib:', matplotlib.__version__)
print('CUDA:', torch.cuda.is_available())
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
assert torch.cuda.is_available(), 'Select a T4 GPU runtime before the reportable run.'

command = [
    sys.executable, '-u', str(EVALUATOR),
    '--dataset-dir', str(EXTRACTED), '--archive', str(ARCHIVE),
    '--checkpoint', str(CHECKPOINT), '--config', str(CONFIG),
    '--output-dir', str(OUTPUT_DIR), '--device', 'cuda',
    '--batch-size', '16', '--workers', '2', '--preflight-only',
]
print('Preflight command:', ' '.join(command))
completed = subprocess.run(
    command, cwd=PROJECT_ROOT, stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT, text=True, check=False,
)
print(completed.stdout)
if completed.returncode != 0:
    raise RuntimeError(
        f'Preflight failed with return code {completed.returncode}. '
        'No LungHist700 sensitivity inference started.'
    )
preflight = json.loads((OUTPUT_DIR / 'preflight_report.json').read_text(encoding='utf-8'))
assert preflight['does_not_train_or_change_weights'] is True
assert preflight['does_not_select_or_replace_the_model'] is True
assert preflight['image_count'] == 691 and preflight['patient_count'] == 45
assert len(preflight['variant_ids']) == 4
assert preflight['checkpoint_sha256'] == EXPECTED_CHECKPOINT_SHA256
assert preflight['archive_md5'] == EXPECTED_ARCHIVE_MD5
print('PREFLIGHT PASSED: 691 images / 45 patients / 4 frozen variants; no inference started.')
"""
)

notebook["cells"][9]["source"] = lines(
    "## 5. Locked full sensitivity audit — same weights, all four variants\n"
)

notebook["cells"][10]["source"] = lines(
    """AUTHORIZE_SCALE_SENSITIVITY_AUDIT = False
assert AUTHORIZE_SCALE_SENSITIVITY_AUDIT, 'Audit locked; review preflight with Codex, then set True.'
assert not (OUTPUT_DIR / 'summary.json').exists(), 'This audit is already complete; it will not be overwritten.'
command = [
    sys.executable, '-u', str(EVALUATOR),
    '--dataset-dir', str(EXTRACTED), '--archive', str(ARCHIVE),
    '--checkpoint', str(CHECKPOINT), '--config', str(CONFIG),
    '--output-dir', str(OUTPUT_DIR), '--device', 'cuda',
    '--batch-size', '16', '--workers', '2',
    '--confirm-full-run', 'FROZEN_LUNGHIST700_SCALE_V2',
]
print('Scale-sensitivity command:', ' '.join(command))
subprocess.run(command, cwd=PROJECT_ROOT, check=True)
summary = json.loads((OUTPUT_DIR / 'summary.json').read_text(encoding='utf-8'))
assert summary['status'] == 'lunghist700_scale_sensitivity_v2_complete'
assert summary['does_not_train_or_change_weights'] is True
assert summary['does_not_select_or_replace_the_model'] is True
assert summary['baseline_reproduction_gate']['passed'] is True
assert summary['image_count'] == 691 and summary['variant_count'] == 4
for item in summary['variants']:
    print(item['variant_id'])
    print('  Native:', item['metrics']['native_26_way'])
    print('  Lung-3:', item['metrics']['restricted_lung_3_way'])
"""
)

notebook["cells"][11]["source"] = lines(
    "## 6. Verify, package and download every sensitivity-audit artifact\n"
)

notebook["cells"][12]["source"] = lines(
    """required = [
    OUTPUT_DIR / 'preflight_report.json',
    OUTPUT_DIR / 'baseline_reproduction_gate.json',
    OUTPUT_DIR / 'predictions_all_variants.csv',
    OUTPUT_DIR / 'subgroup_metrics_all_variants.csv',
    OUTPUT_DIR / 'patient_cluster_bootstrap.csv',
    OUTPUT_DIR / 'variant_metric_comparison.png',
    OUTPUT_DIR / 'seeded_variant_review_contact_sheet.jpg',
    OUTPUT_DIR / 'summary.json',
    OUTPUT_DIR / 'hash_manifest.json',
]
missing = [str(path) for path in required if not path.is_file()]
assert not missing, f'Run the authorized audit first. Missing: {missing}'
manifest = json.loads((OUTPUT_DIR / 'hash_manifest.json').read_text(encoding='utf-8'))
for item in manifest['artifacts']:
    path = OUTPUT_DIR / item['name']
    assert path.is_file() and path.stat().st_size == item['size_bytes']
    assert sha256(path) == item['sha256']
if REVIEW_ZIP.exists():
    REVIEW_ZIP.unlink()
with zipfile.ZipFile(REVIEW_ZIP, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
    for item in manifest['artifacts']:
        path = OUTPUT_DIR / item['name']
        archive.write(path, arcname=item['name'])
    archive.write(OUTPUT_DIR / 'hash_manifest.json', arcname='hash_manifest.json')
print('Review package:', REVIEW_ZIP)
print('Review package SHA-256:', sha256(REVIEW_ZIP))
files.download(str(REVIEW_ZIP))
"""
)

notebook["metadata"].setdefault("colab", {})["name"] = TARGET.name
TARGET.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(TARGET)
