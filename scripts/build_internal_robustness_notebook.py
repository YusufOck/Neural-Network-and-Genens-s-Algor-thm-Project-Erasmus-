"""Build the standalone, hash-locked Colab entrypoint for the approved audit."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks/resnet18_internal_robustness_colab.ipynb"


def build() -> dict:
    pinned = ["src/evaluate_internal_robustness.py", "src/predict_image.py", "src/train.py",
              "src/training_support.py", "src/data_index.py", "src/fixed_split_manifest.py",
              "config/internal_robustness_resnet18_v1.json", "config/live_demo_resnet18_lastblock_v1.json",
              "config/label_taxonomy.json", "research/splits/practical_leakage_reduced_split_v1.csv"]
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in pinned}
    cells = []

    def md(text: str) -> None:
        cells.append({"cell_type": "markdown", "metadata": {}, "source": dedent(text).strip().splitlines(True)})

    def code(text: str) -> None:
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                      "source": dedent(text).strip().splitlines(True)})

    md("""
    # Fixed ResNet18 — internal image-corruption robustness audit

    **Mehmet Yusuf Ocak — Erasmus | Neural Networks and Genetic Algorithms**

    The unchanged last-block ResNet18 evaluates the same 19,500 test images in 16 conditions:
    clean, and three levels each of blur, resolution loss, JPEG compression, darkening and
    desaturation. Total: 312,000 predictions. All conditions are reported.

    Run code cells **1–3** in order. Cell 3 checks the inputs without running inference.
    Cell **4** runs the authorized audit; cell **5** verifies and downloads the review ZIP.
    Use **T4 GPU**. This audit does not train a model. A full pass may take tens of minutes
    to a few hours depending on Colab CPU/GPU and Drive speed; the clean chunks give a measured
    estimate. Progress is saved every 1,500 images. After a disconnect, rerun cells 1–3, then
    4 with the same settings. Completed probability shards are hash checked and skipped.

    This is a post-hoc synthetic-corruption audit of an already observed internal test set.
    It complements the external LungHist700 experiment. Severe transformations can erase
    relevant visual information and are not validated simulations of clinical acquisition.
    """)
    md("## 1. Connect the Drive containing the original checkpoint and dataset ZIP")
    code("""
    from pathlib import Path
    import hashlib, json, shutil, subprocess, sys, time, zipfile
    assert 'google.colab' in sys.modules, 'Run this notebook in Google Colab.'
    from google.colab import drive, files
    MY_DRIVE = Path('/content/drive/MyDrive')
    if not MY_DRIVE.is_dir():
        drive.mount('/content/drive')
    assert MY_DRIVE.is_dir(), 'Drive authorization did not complete.'
    print('Drive connected:', MY_DRIVE)
    """)
    md("## 2. Verify repository, checkpoint, reference predictions and extract the original dataset")
    code(f"""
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

    PINNED = {hashes!r}
    for relative, expected in PINNED.items():
        assert file_hash(PROJECT_ROOT / relative) == expected, f'Code/config hash mismatch: {{relative}}. Reopen the current GitHub notebook.'
    CHECKPOINT = MY_DRIVE / 'NNGA_OUTPUTS/resnet18_lastblock_finetune_v1/best_model.pth'
    REFERENCE = MY_DRIVE / 'NNGA_OUTPUTS/resnet18_lastblock_finetune_v1/test_predictions.csv'
    assert CHECKPOINT.is_file(), f'Missing original checkpoint: {{CHECKPOINT}}'
    assert REFERENCE.is_file(), f'Missing original test predictions: {{REFERENCE}}'
    assert file_hash(CHECKPOINT) == '538f2891075f0870e450cd6aa7eda0a5e06ecb73eefd14a4f6a0cd869759d54d', 'Checkpoint hash mismatch'
    assert file_hash(REFERENCE) == '237f3283b88beeaf0a93f182adab23ad478810b0944245e3023e6cfe885c57bd', 'Reference predictions hash mismatch'

    ZIP_PATH = MY_DRIVE / 'NNGA_DATA/Multi Cancer.zip'
    DATA_BASE = Path('/content/NNGA_DATA')
    DATASET_ROOT = DATA_BASE / 'Multi Cancer/Multi Cancer'
    OUTPUT_DIR = MY_DRIVE / 'NNGA_OUTPUTS/resnet18_internal_robustness_v1'
    REVIEW_ZIP = OUTPUT_DIR.parent / 'resnet18_internal_robustness_v1_review_package.zip'
    EXPECTED_PARENTS = {{'ALL', 'Brain Cancer', 'Breast Cancer', 'Cervical Cancer', 'Kidney Cancer', 'Lung and Colon Cancer', 'Lymphoma', 'Oral Cancer'}}
    # Reuse an existing full extraction only if all frozen test paths exist.
    import csv
    with (PROJECT_ROOT / 'research/splits/practical_leakage_reduced_split_v1.csv').open(encoding='utf-8-sig', newline='') as handle:
        test_paths = [row['relative_path'] for row in csv.DictReader(handle) if row['split'] == 'test']
    ready = DATASET_ROOT.is_dir() and all((DATASET_ROOT / path).is_file() for path in test_paths)
    if not ready:
        assert ZIP_PATH.is_file(), f'Dataset ZIP missing: {{ZIP_PATH}}'
        DATA_BASE.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ZIP_PATH) as archive:
            required = sum(item.file_size for item in archive.infolist()) + 2 * 1024**3
            assert shutil.disk_usage(DATA_BASE).free >= required, 'Insufficient local Colab disk space'
            for item in archive.infolist():
                destination = (DATA_BASE / item.filename).resolve()
                assert destination.is_relative_to(DATA_BASE.resolve()), f'Unsafe ZIP member: {{item.filename}}'
            print('Extracting the original ZIP; output may be quiet for a few minutes...', flush=True)
            started = time.perf_counter()
            archive.extractall(DATA_BASE)
        print(f'Extraction complete: {{(time.perf_counter()-started)/60:.1f}} minutes')
        if not (DATASET_ROOT / 'ALL').is_dir():
            candidates = [p.parent for p in DATA_BASE.rglob('ALL') if p.is_dir()
                          and EXPECTED_PARENTS.issubset({{child.name for child in p.parent.iterdir() if child.is_dir()}})]
            assert len(candidates) == 1, f'Expected one dataset root, found {{len(candidates)}}'
            DATASET_ROOT = candidates[0]
    assert len(test_paths) == 19500 and all((DATASET_ROOT / path).is_file() for path in test_paths), 'Incomplete test-image extraction'
    print('Git commit:', subprocess.check_output(['git', '-C', str(PROJECT_ROOT), 'rev-parse', 'HEAD'], text=True).strip())
    print('Frozen code/config/input hashes: VERIFIED')
    print('Dataset:', DATASET_ROOT)
    print('Persistent output:', OUTPUT_DIR)
    """)
    md("## 3. Preflight — inspect this output before starting cell 4")
    code("""
    import torch, torchvision, numpy, PIL, sklearn, matplotlib
    print('Python:', sys.version.split()[0], '| torch:', torch.__version__, '| torchvision:', torchvision.__version__)
    print('NumPy:', numpy.__version__, '| Pillow:', PIL.__version__, '| sklearn:', sklearn.__version__)
    assert torch.cuda.is_available(), 'Select a T4 GPU runtime before preflight.'
    print('GPU:', torch.cuda.get_device_name(0))
    command = [sys.executable, '-u', str(PROJECT_ROOT / 'src/evaluate_internal_robustness.py'),
               '--data-dir', str(DATASET_ROOT), '--checkpoint', str(CHECKPOINT),
               '--reference-predictions', str(REFERENCE), '--output-dir', str(OUTPUT_DIR),
               '--device', 'cuda', '--batch-size', '32', '--workers', '2']

    def run_logged(arguments, label):
        OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)
        log_path = OUTPUT_DIR.parent / ('resnet18_internal_robustness_v1_' + label + '_' + time.strftime('%Y%m%d_%H%M%S') + '.log')
        print('Command:', ' '.join(arguments), flush=True)
        print('Log:', log_path, flush=True)
        with log_path.open('w', encoding='utf-8') as log:
            process = subprocess.Popen(arguments, cwd=PROJECT_ROOT, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, bufsize=1)
            try:
                for line in process.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                returncode = process.wait()
            except BaseException:
                process.terminate()
                process.wait()
                raise
        if returncode != 0:
            raise RuntimeError(f'{label} failed, return code {returncode}. Send the visible error/log to Codex. Completed shards are preserved.')
        return log_path

    run_logged(command + ['--preflight-only'], 'preflight')
    preflight = json.loads((OUTPUT_DIR / 'preflight_report.json').read_text(encoding='utf-8'))
    assert (preflight['image_count'], preflight['class_count'], preflight['variant_count']) == (19500, 26, 16)
    print('PREFLIGHT PASSED: 19,500 images; 26 classes; 16 conditions; 312,000 total predictions.')
    print('No image inference started. Cell 4 is ready.')
    """)
    md("""
    ## 4. Run or resume the approved robustness audit

    Set `RUN_ROBUSTNESS_AUDIT = True` after the preflight succeeds. The clean condition runs
    first and must reproduce all 19,500 original predictions within the confidence tolerance.
    Each `SAVED` line is a durable 1,500-image checkpoint. `RESUME` means a verified chunk
    was reused. Clean has 13 chunks; there are 208 chunks across all 16 conditions.

    Estimate remaining GPU/CPU inference time from the clean chunk timings × remaining chunks.
    Drive transfers and final CSV/panel generation add overhead. After a disconnect rerun cells
    1–3, then this cell with the same software and settings. If the resume contract rejects a
    changed environment, send the error to Codex; do not delete the previous output.
    """)
    code("""
    RUN_ROBUSTNESS_AUDIT = False
    assert RUN_ROBUSTNESS_AUDIT, 'Set RUN_ROBUSTNESS_AUDIT = True after the successful preflight.'
    assert 'command' in globals(), 'Run cells 1-3 in order in this runtime first.'
    run_logged(command, 'audit')
    summary = json.loads((OUTPUT_DIR / 'summary.json').read_text(encoding='utf-8'))
    print('Status:', summary['status'])
    for item in summary['variants']:
        print(item['variant_id'], '| accuracy:', round(item['leaf']['accuracy'], 6),
              '| macro-F1:', round(item['leaf']['macro_f1'], 6),
              '| clean-correct -> wrong:', item['paired_with_clean']['clean_only_correct'])
    """)
    md("## 5. Verify, package and download the results for local review")
    code("""
    assert (OUTPUT_DIR / 'summary.json').is_file(), 'Audit has not completed; resume cell 4.'
    manifest = json.loads((OUTPUT_DIR / 'hash_manifest.json').read_text(encoding='utf-8'))
    for item in manifest['artifacts']:
        path = (OUTPUT_DIR / item['name']).resolve()
        assert path.is_relative_to(OUTPUT_DIR.resolve()), 'Unsafe artifact path'
        assert path.stat().st_size == item['size_bytes'], f'Size mismatch: {path}'
        assert file_hash(path) == item['sha256'], f'Hash mismatch: {path}'
    partial_zip = REVIEW_ZIP.with_suffix('.partial.zip')
    with zipfile.ZipFile(partial_zip, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(OUTPUT_DIR / 'hash_manifest.json', arcname='hash_manifest.json')
        for item in manifest['artifacts']:
            archive.write(OUTPUT_DIR / item['name'], arcname=item['name'])
    partial_zip.replace(REVIEW_ZIP)
    print('Review package:', REVIEW_ZIP)
    print('Package SHA-256:', file_hash(REVIEW_ZIP))
    print('Download size MiB:', round(REVIEW_ZIP.stat().st_size / 1024**2, 1))
    print('Send this ZIP to Codex. Keep the output directory and original model folder in Drive.')
    files.download(str(REVIEW_ZIP))
    """)
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"},
                                           "language_info": {"name": "python"}, "accelerator": "GPU"},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    OUTPUT.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(OUTPUT)
