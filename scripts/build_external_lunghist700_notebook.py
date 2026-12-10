from __future__ import annotations

import hashlib
import json
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks" / "resnet18_external_lunghist700_clean_colab.ipynb"
LEGACY_OUTPUT = ROOT / "notebooks" / "resnet18_external_lunghist700_colab.ipynb"
EVALUATOR = ROOT / "src" / "evaluate_external_lunghist700.py"
CONFIG = ROOT / "config" / "external_lunghist700_v1.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(text: str) -> list[str]:
    return dedent(text).strip().splitlines(True)


def markdown(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source(text)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source(text),
    }


evaluator_hash = sha256(EVALUATOR)
config_hash = sha256(CONFIG)

cells = [
    markdown(
        """
        # Frozen ResNet18 external generalization audit — LungHist700

        This notebook evaluates the unchanged 26-leaf ResNet18 checkpoint on the independent
        LungHist700 collection. It **never trains, fine-tunes, selects a checkpoint, or changes
        model weights**. The official archive, frozen model, evaluation code, configuration and
        complete 691-image inventory are hash/count checked before any reportable inference.

        Run code cells 1–4 first and send the preflight output to Codex. The reportable inference is
        separately locked behind `AUTHORIZE_EXTERNAL_AUDIT = True`.
        """
    ),
    markdown(
        """
        ## 1. Connect Google Drive only

        This cell performs no download, extraction or model inference. If Colab reports
        `credential propagation was unsuccessful`, use **Runtime → Disconnect and delete
        runtime**, make sure the intended Google account is active and third-party cookies are
        allowed for Colab, then reopen this clean notebook and rerun only this cell.
        """
    ),
    code(
        """
        from pathlib import Path
        import sys

        assert 'google.colab' in sys.modules, 'This notebook is intended for Google Colab.'
        from google.colab import drive, files
        DRIVE_ROOT = Path('/content/drive')
        MY_DRIVE = DRIVE_ROOT / 'MyDrive'

        if not MY_DRIVE.is_dir():
            print('Google Drive authorization is starting. Complete the account prompt once.')
            try:
                drive.mount(str(DRIVE_ROOT), force_remount=False, timeout_ms=120000)
            except Exception as exc:
                raise RuntimeError(
                    'DRIVE_AUTH_FAILED: Colab could not transfer your Google credentials. '
                    'No project step has started. Use Runtime > Disconnect and delete runtime, '
                    'keep the intended Google account active, allow third-party cookies for '
                    'Colab, reopen the clean notebook and rerun this first code cell.'
                ) from exc

        assert MY_DRIVE.is_dir(), 'Drive mount did not create /content/drive/MyDrive.'
        print('DRIVE_READY:', MY_DRIVE)
        """
    ),
    markdown("## 2. Load the locked repository and verify the frozen checkpoint"),
    code(
        f"""
        import hashlib, json, os, shutil, subprocess, time, urllib.request, zipfile

        REPOSITORY_URL = 'https://github.com/YusufOck/Neural-Network-and-Genens-s-Algor-thm-Project-Erasmus-.git'
        PROJECT_ROOT = Path('/content/NNGA')
        CHECKPOINT = MY_DRIVE / 'NNGA_OUTPUTS/resnet18_lastblock_finetune_v1/best_model.pth'
        DATA_BASE = Path('/content/LungHist700_external_v1')
        ARCHIVE = DATA_BASE / 'LungHist700.rar'
        EXTRACTED = DATA_BASE / 'extracted'
        OUTPUT_DIR = MY_DRIVE / 'NNGA_OUTPUTS/resnet18_external_lunghist700_v1'
        REVIEW_ZIP = OUTPUT_DIR.parent / 'resnet18_external_lunghist700_v1_review_package.zip'
        DOWNLOAD_URL = 'https://ndownloader.figshare.com/files/45206104'
        EXPECTED_ARCHIVE_SIZE = 670356405
        EXPECTED_ARCHIVE_MD5 = '82cb8790152631eba41da228522ad0ef'
        EXPECTED_CHECKPOINT_SHA256 = '538f2891075f0870e450cd6aa7eda0a5e06ecb73eefd14a4f6a0cd869759d54d'
        EXPECTED_EVALUATOR_SHA256 = '{evaluator_hash}'
        EXPECTED_CONFIG_SHA256 = '{config_hash}'

        if (PROJECT_ROOT / '.git').is_dir():
            subprocess.run(['git', '-C', str(PROJECT_ROOT), 'pull', '--ff-only'], check=True)
        else:
            subprocess.run(['git', 'clone', REPOSITORY_URL, str(PROJECT_ROOT)], check=True)
        COMMIT = subprocess.check_output(['git', '-C', str(PROJECT_ROOT), 'rev-parse', 'HEAD'], text=True).strip()
        EVALUATOR = PROJECT_ROOT / 'src/evaluate_external_lunghist700.py'
        CONFIG = PROJECT_ROOT / 'config/external_lunghist700_v1.json'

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

        assert CHECKPOINT.is_file(), f'Frozen checkpoint not found: {{CHECKPOINT}}'
        assert sha256(CHECKPOINT) == EXPECTED_CHECKPOINT_SHA256, 'Checkpoint SHA-256 mismatch.'
        assert sha256(EVALUATOR) == EXPECTED_EVALUATOR_SHA256, 'Evaluator SHA-256 mismatch.'
        assert sha256(CONFIG) == EXPECTED_CONFIG_SHA256, 'External-audit config SHA-256 mismatch.'
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        print('Repository and frozen inputs verified.')
        print('Git commit:', COMMIT)
        print('Evaluator SHA-256:', sha256(EVALUATOR))
        print('Config SHA-256:', sha256(CONFIG))
        print('Checkpoint SHA-256:', sha256(CHECKPOINT))
        print('Permanent output:', OUTPUT_DIR)
        """
    ),
    markdown("## 3. Download and extract the official LungHist700 archive"),
    code(
        """
        DATA_BASE.mkdir(parents=True, exist_ok=True)
        free_gib = shutil.disk_usage('/content').free / (1024 ** 3)
        assert free_gib >= 5.0, f'At least 5 GiB free Colab disk is required; found {free_gib:.2f} GiB.'
        if not ARCHIVE.is_file() or ARCHIVE.stat().st_size != EXPECTED_ARCHIVE_SIZE:
            if ARCHIVE.exists():
                ARCHIVE.unlink()
            print('Downloading the official Figshare archive (about 670 MB)...')
            urllib.request.urlretrieve(DOWNLOAD_URL, ARCHIVE)
        print('Archive size:', ARCHIVE.stat().st_size)
        print('Archive MD5:', md5(ARCHIVE))
        assert ARCHIVE.stat().st_size == EXPECTED_ARCHIVE_SIZE, 'Archive size mismatch.'
        assert md5(ARCHIVE) == EXPECTED_ARCHIVE_MD5, 'Archive MD5 mismatch.'

        metadata_candidates = list(EXTRACTED.rglob('data.csv')) if EXTRACTED.exists() else []
        if len(metadata_candidates) != 1:
            def try_extract(name, command):
                # Never mix files from two extractors after a partial failure.
                if EXTRACTED.exists():
                    shutil.rmtree(EXTRACTED)
                EXTRACTED.mkdir(parents=True)
                print(f'Extracting LungHist700 with {name}; this may take a few minutes...')
                completed = subprocess.run(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=False,
                )
                if completed.returncode == 0:
                    print(f'{name} extraction completed.')
                    return True
                output_tail = '\\n'.join(completed.stdout.splitlines()[-40:])
                print(f'{name} failed with return code {completed.returncode}.')
                if output_tail:
                    print(output_tail)
                return False

            # The verified Figshare archive uses a RAR method that Colab's old 7z and `unar`
            # do not extract reliably. Use the pinned official RARLAB Linux extractor first.
            rarlab_url = 'https://www.rarlab.com/rar/rarlinux-x64-723.tar.gz'
            rarlab_sha256 = '759b4b6aa0d9f77131882162951193f3a0e54bf60e1d8dc4255aa308accab588'
            rarlab_package = DATA_BASE / 'rarlinux-x64-723.tar.gz'
            rarlab_dir = DATA_BASE / 'rar'
            if not rarlab_package.is_file() or sha256(rarlab_package) != rarlab_sha256:
                if rarlab_package.exists():
                    rarlab_package.unlink()
                print('Downloading the pinned official RARLAB Linux extractor...')
                urllib.request.urlretrieve(rarlab_url, rarlab_package)
            assert sha256(rarlab_package) == rarlab_sha256, 'RARLAB extractor SHA-256 mismatch.'
            if rarlab_dir.exists():
                shutil.rmtree(rarlab_dir)
            subprocess.run(
                ['tar', '-xzf', str(rarlab_package), '-C', str(DATA_BASE)],
                check=True,
            )
            unrar_binary = rarlab_dir / 'unrar'
            assert unrar_binary.is_file(), f'Official unrar binary not found: {unrar_binary}'
            unrar_binary.chmod(0o755)

            extracted_ok = try_extract(
                'official RARLAB unrar 7.23',
                [str(unrar_binary), 'x', '-o+', '-y', str(ARCHIVE), str(EXTRACTED) + '/'],
            )

            # These are diagnostic fallbacks only. Every attempt starts from an empty directory.
            if not extracted_ok:
                if not shutil.which('unar'):
                    subprocess.run(['apt-get', 'update', '-qq'], check=True)
                    install = subprocess.run(
                        ['apt-get', 'install', '-y', '-qq', 'unar'],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        check=False,
                    )
                    if install.returncode != 0:
                        print('Could not install unar; continuing to the 7z fallback.')
                        print('\\n'.join(install.stdout.splitlines()[-40:]))
                if shutil.which('unar'):
                    extracted_ok = try_extract(
                        'unar',
                        ['unar', '-f', '-o', str(EXTRACTED), str(ARCHIVE)],
                    )

            if not extracted_ok:
                if not shutil.which('7z'):
                    subprocess.run(['apt-get', 'update', '-qq'], check=True)
                    subprocess.run(['apt-get', 'install', '-y', '-qq', 'p7zip-full'], check=True)
                extracted_ok = try_extract(
                    '7z',
                    ['7z', 'x', '-y', str(ARCHIVE), f'-o{EXTRACTED}'],
                )
            if not extracted_ok:
                raise RuntimeError(
                    'The verified LungHist700 archive could not be extracted with official '
                    'RARLAB unrar, unar or 7z. '
                    'Send the extractor output above to Codex.'
                )
        metadata_candidates = list(EXTRACTED.rglob('data.csv'))
        assert len(metadata_candidates) == 1, f'Expected one data.csv after extraction, found {len(metadata_candidates)}.'
        image_count = len(list(EXTRACTED.rglob('*.jpg'))) + len(list(EXTRACTED.rglob('*.jpeg')))
        assert image_count == 691, f'Expected 691 extracted images, found {image_count}.'
        print('Metadata:', metadata_candidates[0])
        print('Extracted images:', image_count)
        """
    ),
    markdown(
        """
        ## 4. Controlled preflight — no reportable inference

        This verifies the archive, checkpoint, 691-image/45-patient metadata inventory, label
        mapping, class counts, magnification counts and runtime. It loads the checkpoint but does
        not open external images for inference.
        """
    ),
    code(
        """
        import torch, torchvision, numpy, PIL, sklearn, matplotlib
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
            '--batch-size', '32', '--workers', '2', '--preflight-only',
        ]
        print('Preflight command:', ' '.join(command))
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        print(completed.stdout)
        if completed.returncode != 0:
            raise RuntimeError(
                f'Preflight failed with return code {completed.returncode}. '
                'The complete evaluator output is printed above; no external inference started.'
            )
        preflight = json.loads((OUTPUT_DIR / 'preflight_report.json').read_text(encoding='utf-8'))
        assert preflight['does_not_train_or_change_weights'] is True
        assert preflight['image_count'] == 691 and preflight['patient_count'] == 45
        assert preflight['unique_relative_path_count'] == 691
        assert preflight['checkpoint_sha256'] == EXPECTED_CHECKPOINT_SHA256
        assert preflight['archive_md5'] == EXPECTED_ARCHIVE_MD5
        print('PREFLIGHT PASSED: 691 images / 45 patients; no reportable inference started.')
        """
    ),
    markdown(
        """
        ## 5. Locked full external inference

        Run only after reviewing the preflight output with Codex. This cell evaluates all 691
        external images exactly once. It still performs no training or weight update.
        """
    ),
    code(
        """
        AUTHORIZE_EXTERNAL_AUDIT = False
        assert AUTHORIZE_EXTERNAL_AUDIT, 'External audit locked; review preflight with Codex, then set True.'
        assert not (OUTPUT_DIR / 'summary.json').exists(), 'This external audit is already complete; it will not be overwritten.'
        command = [
            sys.executable, '-u', str(EVALUATOR),
            '--dataset-dir', str(EXTRACTED), '--archive', str(ARCHIVE),
            '--checkpoint', str(CHECKPOINT), '--config', str(CONFIG),
            '--output-dir', str(OUTPUT_DIR), '--device', 'cuda',
            '--batch-size', '32', '--workers', '2',
        ]
        print('External audit command:', ' '.join(command))
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)
        summary = json.loads((OUTPUT_DIR / 'summary.json').read_text(encoding='utf-8'))
        assert summary['status'] == 'lunghist700_external_generalization_v1_complete'
        assert summary['does_not_train_or_change_weights'] is True
        assert summary['image_count'] == 691 and summary['patient_count'] == 45
        print('Native 26-way metrics:', summary['native_26_way_metrics'])
        print('Restricted lung-3 metrics:', summary['restricted_lung_3_way_metrics'])
        """
    ),
    markdown("## 6. Verify, package and download the review evidence"),
    code(
        """
        required = [
            OUTPUT_DIR / 'preflight_report.json', OUTPUT_DIR / 'predictions.csv',
            OUTPUT_DIR / 'subgroup_metrics.csv', OUTPUT_DIR / 'summary.json',
            OUTPUT_DIR / 'native_26way_confusion_matrix.png',
            OUTPUT_DIR / 'restricted_lung_confusion_matrix.png',
            OUTPUT_DIR / 'subgroup_accuracy.png',
            OUTPUT_DIR / 'seeded_review_contact_sheet.jpg',
            OUTPUT_DIR / 'hash_manifest.json',
        ]
        missing = [str(path) for path in required if not path.is_file()]
        assert not missing, f'Run the authorized external audit first. Missing: {missing}'
        manifest = json.loads((OUTPUT_DIR / 'hash_manifest.json').read_text(encoding='utf-8'))
        for item in manifest['artifacts']:
            path = OUTPUT_DIR / item['name']
            assert path.is_file() and path.stat().st_size == item['size_bytes']
            assert sha256(path) == item['sha256']
        if REVIEW_ZIP.exists():
            REVIEW_ZIP.unlink()
        with zipfile.ZipFile(REVIEW_ZIP, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            for path in required:
                archive.write(path, arcname=path.name)
        print('Review package:', REVIEW_ZIP)
        print('Review package SHA-256:', sha256(REVIEW_ZIP))
        files.download(str(REVIEW_ZIP))
        """
    ),
]

notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"name": OUTPUT.name, "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
OUTPUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
LEGACY_OUTPUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(OUTPUT)
print(LEGACY_OUTPUT)
