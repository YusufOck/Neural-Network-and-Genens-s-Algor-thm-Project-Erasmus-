"""Build the five-cell, hash-locked CRC external-evaluation notebook."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks/resnet18_external_crc7k_colab.ipynb"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cell(kind, text):
    result = {"cell_type": kind, "metadata": {}, "source": dedent(text).strip().splitlines(True)}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def build(output=OUTPUT):
    config_path = ROOT / "config/external_crc7k_v1.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    pins = {"src/evaluate_external_crc7k.py": sha(ROOT / "src/evaluate_external_crc7k.py"),
            "config/external_crc7k_v1.json": sha(config_path), **config["dependencies"]}
    for relative, expected in pins.items():
        if sha(ROOT / relative) != expected:
            raise ValueError(f"Frozen dependency changed; do not silently rebuild: {relative}")
    cells = [cell("markdown", """
        # Fixed-model external evaluation — CRC-VAL-HE-7K

        **Mehmet Yusuf Ocak — Erasmus | Neural Networks and Genetic Algorithms**

        Evaluate the original last-block ResNet18 on **all1,974 pre-audited matching images**:
        1,233 colorectal adenocarcinoma epithelium and741 normal colon mucosa. The other5,206
        tissue images are excluded using ground-truth labels before inference. No image is
        removed based on whether its prediction is correct.

        **No training or model selection.** Primary predictions retain all26 model outputs.
        A separately labeled colon-only two-output analysis assumes the organ is known;
        it never replaces native26 results. Macro-F1 averages the two supported true labels.
        This experiment does not replace the completed LungHist700 findings.

        Use a **T4 GPU** and the Google account containing the original checkpoint in Drive.
        Only the new800MB CRC ZIP is downloaded automatically; the original8.62GB Multi Cancer
        ZIP is **not required**. The CRC ZIP and all results remain in Drive; extracted images
        use Colab's temporary disk. Download/Drive verification can take several minutes;
        inference is a small run compared with training, with no guaranteed runtime estimate.

        Run code cells1–3, inspect the preflight, then set the flag in cell4 toTrue and run it.
        Cell5 verifies and downloads the ZIP to send to Codex. After disconnects rerun1–3,
        then4: saved256-image chunks are verified/skipped. Completed results are not rerun.
        A changed code/model/environment contract stops rather than mixing results.
        """), cell("markdown", """
        ## 1. Connect the original project Drive

        If Google authorization fails, resolve the account/session authorization before
        continuing. This cell does not download data or start inference.
        """), cell("code", """
        from pathlib import Path
        import sys
        assert 'google.colab' in sys.modules, 'Run this notebook in Google Colab.'
        from google.colab import drive, files
        MY_DRIVE = Path('/content/drive/MyDrive')
        if not MY_DRIVE.is_dir():
            drive.mount('/content/drive')
        assert MY_DRIVE.is_dir(), 'Drive authorization did not complete.'
        print('Drive connected:', MY_DRIVE)
        """), cell("markdown", """
        ## 2. Verify frozen code/checkpoint; download and prepare the eligible data

        No manual dataset upload is needed. The official archive is retained in
        `MyDrive/NNGA_DATA/CRC-VAL-HE-7K.zip`. Only the eligible1,974 images are extracted.
        Hash verification may be quiet briefly. Full subprocess diagnostics are logged.
        """), cell("code", f"""
        import datetime, hashlib, json, shutil, subprocess, zipfile
        REPOSITORY_URL = 'https://github.com/YusufOck/Neural-Network-and-Genens-s-Algor-thm-Project-Erasmus-.git'
        PROJECT_ROOT = Path('/content/NNGA')
        CHECKPOINT = MY_DRIVE / 'NNGA_OUTPUTS/resnet18_lastblock_finetune_v1/best_model.pth'
        ARCHIVE = MY_DRIVE / 'NNGA_DATA/CRC-VAL-HE-7K.zip'
        DATASET_DIR = Path('/content/CRC7K_external_v1/extracted')
        OUTPUT_DIR = MY_DRIVE / 'NNGA_OUTPUTS/resnet18_external_crc7k_v1'
        REVIEW_ZIP = OUTPUT_DIR.parent / 'resnet18_external_crc7k_v1_review_package.zip'
        PINNED_FILES = {pins!r}
        EXPECTED_CHECKPOINT = {config['checkpoint_sha256']!r}
        LOG_FILES = []

        def sha256(path):
            digest = hashlib.sha256()
            with Path(path).open('rb') as handle:
                for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
                    digest.update(block)
            return digest.hexdigest()

        if (PROJECT_ROOT / '.git').is_dir():
            subprocess.run(['git', '-C', str(PROJECT_ROOT), 'pull', '--ff-only'], check=True)
        else:
            subprocess.run(['git', 'clone', REPOSITORY_URL, str(PROJECT_ROOT)], check=True)
        for relative, expected in PINNED_FILES.items():
            assert sha256(PROJECT_ROOT / relative) == expected, f'Frozen dependency mismatch: {{relative}}'
        assert CHECKPOINT.is_file(), f'Original last-block checkpoint missing: {{CHECKPOINT}}'
        assert sha256(CHECKPOINT) == EXPECTED_CHECKPOINT, 'Checkpoint SHA-256 mismatch.'
        assert shutil.disk_usage('/content').free > 2 * 1024**3, 'At least2GiB of temporary disk is required.'
        ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)
        EVALUATOR = PROJECT_ROOT / 'src/evaluate_external_crc7k.py'
        CONFIG = PROJECT_ROOT / 'config/external_crc7k_v1.json'
        BASE_COMMAND = [sys.executable, '-u', str(EVALUATOR), '--archive', str(ARCHIVE),
                        '--dataset-dir', str(DATASET_DIR), '--checkpoint', str(CHECKPOINT),
                        '--config', str(CONFIG), '--output-dir', str(OUTPUT_DIR), '--workers', '2']

        def run_logged(command, label):
            stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
            log_path = OUTPUT_DIR.parent / f'crc7k_{{label}}_{{stamp}}.log'
            print('Command:', ' '.join(command))
            print('Log:', log_path)
            LOG_FILES.append(log_path)
            with log_path.open('w', encoding='utf-8') as log:
                process = subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=subprocess.PIPE,
                                           stderr=subprocess.STDOUT, text=True, bufsize=1)
                for line in process.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                code = process.wait()
            print('RETURN CODE:', code)
            if code:
                raise RuntimeError(f'CRC7K {{label}} failed. Send the visible diagnostic and {{log_path}} to Codex. Existing evidence was preserved.')

        print('Git commit:', subprocess.check_output(['git', '-C', str(PROJECT_ROOT), 'rev-parse', 'HEAD'], text=True).strip())
        print('Checkpoint:', CHECKPOINT)
        print('Original checkpoint SHA-256:', sha256(CHECKPOINT))
        print('Persistent output:', OUTPUT_DIR)
        run_logged(BASE_COMMAND + ['--stage', 'prepare'], 'prepare')
        """), cell("markdown", """
        ## 3. T4 and model preflight — no inference

        Expected:1,974 images, colon_aca1,233, colon_bnt741, eight frozen visual-review
        images, original checkpoint SHA-256. No pretrained download or training is needed.
        """), cell("code", """
        import numpy, PIL, torch, torchvision, sklearn, matplotlib
        print('Python:', sys.version.split()[0], '| torch:', torch.__version__, '| torchvision:', torchvision.__version__)
        print('NumPy:', numpy.__version__, '| Pillow:', PIL.__version__, '| sklearn:', sklearn.__version__, '| matplotlib:', matplotlib.__version__)
        print('CUDA:', torch.cuda.is_available())
        assert torch.cuda.is_available(), 'Select a T4 GPU runtime first.'
        print('GPU:', torch.cuda.get_device_name(0))
        run_logged(BASE_COMMAND + ['--stage', 'preflight', '--device', 'cuda'], 'preflight')
        preflight = json.loads((OUTPUT_DIR / 'preflight_report.json').read_text(encoding='utf-8'))
        assert preflight['image_count'] == 1974
        assert preflight['leaf_counts'] == {'colon_aca': 1233, 'colon_bnt': 741}
        assert preflight['checkpoint_sha256'] == EXPECTED_CHECKPOINT
        print('PREFLIGHT VERIFIED. Cell4 is ready; preparation/preflight did not predict images.')
        """), cell("markdown", """
        ## 4. Authorize the fixed evaluation / resume verified chunks

        Set the flag toTrue after reviewing the preflight. There is one unchanged
        preprocessing variant and one original checkpoint. This cell never trains.
        No additional images, checkpoint choices or thresholds are selected from results.
        """), cell("code", """
        AUTHORIZE_EXTERNAL_CRC7K = False
        assert AUTHORIZE_EXTERNAL_CRC7K, 'Review preflight first, then set AUTHORIZE_EXTERNAL_CRC7K=True.'
        run_logged(BASE_COMMAND + ['--stage', 'evaluate', '--device', 'cuda',
                                  '--confirm', 'FROZEN_CRC7K_1974'], 'evaluate')
        summary = json.loads((OUTPUT_DIR / 'summary.json').read_text(encoding='utf-8'))
        assert summary['status'] == 'resnet18_external_crc7k_v1_complete'
        assert summary['image_count'] == 1974 and summary['model_state_unchanged']
        print('PRIMARY native26:', summary['native_26_way_metrics'])
        print('CONDITIONAL colon2:', summary['restricted_colon_2_way_metrics'])
        print('Native predictions outside colon:', summary['native_predictions_outside_colon_leaves'])
        """), cell("markdown", """
        ## 5. Verify, package and download the review evidence

        The ZIP contains all predictions/probabilities, metrics, confusion matrices,
        eight true/predicted-label panels, source manifests, run contract and checksums.
        It does not contain model weights or the800MB dataset. Send this ZIP to Codex.
        Keep the checkpoint in its original Drive folder. You can reopen individual
        panels in `resnet18_external_crc7k_v1/review_panels/` from Drive.
        """), cell("code", """
        from IPython.display import display, Image as DisplayImage
        manifest_path = OUTPUT_DIR / 'hash_manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        summary = json.loads((OUTPUT_DIR / 'summary.json').read_text(encoding='utf-8'))
        assert summary['status'] == 'resnet18_external_crc7k_v1_complete' and summary['image_count'] == 1974
        for relative, item in manifest.items():
            path = OUTPUT_DIR / relative
            path.resolve().relative_to(OUTPUT_DIR.resolve())
            assert path.is_file() and path.stat().st_size == item['bytes'] and sha256(path) == item['sha256'], relative
        assert sum(name.startswith('review_panels/') for name in manifest) == 8
        entries = {name: OUTPUT_DIR / name for name in manifest}
        entries['hash_manifest.json'] = manifest_path
        entries['provenance/frozen_config.json'] = CONFIG
        frozen_config = json.loads(CONFIG.read_text(encoding='utf-8'))
        for key in ('eligible_manifest', 'source_inventory', 'review_manifest'):
            path = PROJECT_ROOT / frozen_config[key]
            entries['provenance/' + path.name] = path
        for index, path in enumerate(LOG_FILES):
            if path.is_file():
                entries[f'logs/{index:02d}_{path.name}'] = path
        review_manifest = {name: {'sha256': sha256(path), 'bytes': path.stat().st_size} for name, path in entries.items()}
        partial_zip = REVIEW_ZIP.with_suffix('.zip.tmp')
        with zipfile.ZipFile(partial_zip, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            for name, path in entries.items():
                archive.write(path, name)
            archive.writestr('review_artifact_hashes.json', json.dumps(review_manifest, indent=2))
        partial_zip.replace(REVIEW_ZIP)
        print('Status:', summary['status'])
        print('Primary native26:', summary['native_26_way_metrics'])
        print('Review package:', REVIEW_ZIP)
        print('Review package SHA-256:', sha256(REVIEW_ZIP))
        display(DisplayImage(filename=str(OUTPUT_DIR / 'evaluation_metrics.png')))
        display(DisplayImage(filename=str(OUTPUT_DIR / 'review_panels/sample_01.png')))
        files.download(str(REVIEW_ZIP))
        """)]
    notebook = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"name": OUTPUT.name, "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5}
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(notebook, handle, indent=1, ensure_ascii=False)
        handle.write("\n")
    return output


if __name__ == "__main__":
    print(build())
