"""Generate the restart-safe Colab workflow without changing earlier frozen notebooks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from textwrap import dedent

from build_internal_robustness_notebook import build as original_setup

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks/resnet18_controlled_robustness_training_colab.ipynb"


def build():
    original = original_setup()
    old_code = ["".join(c["source"]) for c in original["cells"] if c["cell_type"] == "code"]
    cells = []

    def md(text):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": dedent(text).strip().splitlines(True)})

    def code(text):
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                      "source": dedent(text).strip().splitlines(True)})

    md("""
    # Controlled ResNet18 robustness training and before/after comparison

    **Mehmet Yusuf Ocak — Erasmus | Neural Networks and Genetic Algorithms**

    Two matched arms start from the same head-only epoch-9 checkpoint: **control** uses
    flip/rotation; **robust** also receives one random corruption on 50% of training images.
    Each arm trains for 12 epochs, using only the fixed 91,000 train and 19,500 validation images.
    Both use exactly the same validation selection rule and a clean macro-F1 floor of 98.5%.

    **First run code cells 1–3 and inspect the preflight.** Cell 4 starts/resumes training.
    Cell 5 downloads training evidence. Cells 6–7 compare the selected checkpoints on all 16
    internal conditions. Cell 8 separately downloads/evaluates LungHist700 with all four
    preprocessing variants. Cell 9 downloads the final review package.

    Use a **T4 GPU** and the Google account containing the original Drive project. Training and
    comparison may take several hours in total. Progress is saved every 250 train batches with
    two alternating checkpoint slots, and every 1,500 test images. After a disconnect, rerun
    cells 1–3, then the interrupted stage. Completed arms and inference chunks are verified/skipped.

    This is an exploratory follow-up designed after prior results were observed. Report every
    result; do not use test or LungHist700 to choose another epoch, model or transformation.
    """)
    md("## 1. Connect the original project Drive")
    code(old_code[0])
    md("## 2. Verify code and inputs; extract or reuse the original Multi Cancer ZIP")
    setup = old_code[1].replace("NNGA_OUTPUTS/resnet18_internal_robustness_v1'", "NNGA_OUTPUTS/resnet18_controlled_robustness_training_v1'")
    files = ["src/train_controlled_robustness.py", "src/compare_controlled_robustness.py",
             "src/evaluate_external_lunghist700.py", "src/evaluate_external_lunghist700_scale_sensitivity.py",
             "config/robustness_training_resnet18_v1.json", "config/external_lunghist700_scale_sensitivity_v2.json",
             "research/model_results/resnet18_internal_robustness_v1/source_hash_manifest.json",
             "research/model_results/resnet18_internal_robustness_v1/summary.json",
             "research/model_results/resnet18_external_lunghist700_scale_sensitivity_v2/summary.json"]
    pins = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in files}
    setup += "\n" + dedent(f"""
    EXTRA_PINS = {pins!r}
    for relative, expected in EXTRA_PINS.items():
        assert file_hash(PROJECT_ROOT / relative) == expected, f'Frozen robustness code/input mismatch: {{relative}}'
    INIT_CHECKPOINT = MY_DRIVE / 'NNGA_OUTPUTS/resnet18_26leaf_baseline_v1/best_model.pth'
    EXPECTED_INIT = '20613069067825ea0dfa30e2242678b863cd0acd7b9be3c5b88f265d39285177'
    assert INIT_CHECKPOINT.is_file(), f'Missing head-only initialization: {{INIT_CHECKPOINT}}'
    assert file_hash(INIT_CHECKPOINT) == EXPECTED_INIT, 'Initialization checkpoint mismatch'
    ORIGINAL_AUDIT = MY_DRIVE / 'NNGA_OUTPUTS/resnet18_internal_robustness_v1'
    assert (ORIGINAL_AUDIT / 'hash_manifest.json').is_file(), 'Keep the completed historical robustness output in Drive.'
    assert file_hash(ORIGINAL_AUDIT / 'hash_manifest.json') == file_hash(PROJECT_ROOT / 'research/model_results/resnet18_internal_robustness_v1/source_hash_manifest.json'), 'Historical audit manifest mismatch'
    TRAINING_ROOT = OUTPUT_DIR
    print('Initialization verified:', INIT_CHECKPOINT)
    print('Training output:', TRAINING_ROOT)
    """)
    code(setup)
    md("""
    ## 3. Training preflight — run this before starting training

    Expected: **91,000 train / 19,500 validation / 3,900 corrupted-validation proxy / zero test
    images opened**, two arms, 12 epochs per arm and 8,407,066 trainable parameters.
    Raw train/validation bytes are hashed; this may be quiet between integrity progress lines.
    """)
    code("""
    import torch, torchvision, numpy, PIL, sklearn
    print('Python:', sys.version.split()[0], '| torch:', torch.__version__, '| torchvision:', torchvision.__version__)
    print('NumPy:', numpy.__version__, '| Pillow:', PIL.__version__, '| sklearn:', sklearn.__version__)
    assert torch.cuda.is_available(), 'Select a T4 GPU runtime.'
    print('GPU:', torch.cuda.get_device_name(0))

    def run_logged(arguments, label):
        TRAINING_ROOT.parent.mkdir(parents=True, exist_ok=True)
        log_path = TRAINING_ROOT.parent / ('controlled_robustness_' + label + '_' + time.strftime('%Y%m%d_%H%M%S') + '.log')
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
        if returncode:
            raise RuntimeError(f'{label} failed, code {returncode}. Send the error/log to Codex; preserve all checkpoints.')
        return log_path

    train_base = [sys.executable, '-u', str(PROJECT_ROOT / 'src/train_controlled_robustness.py'),
                  '--data-dir', str(DATASET_ROOT), '--init-checkpoint', str(INIT_CHECKPOINT),
                  '--output-dir', str(TRAINING_ROOT), '--device', 'cuda']
    run_logged(train_base + ['--stage', 'preflight'], 'preflight')
    preflight = json.loads((TRAINING_ROOT / 'preflight_report.json').read_text())
    assert (preflight['train'], preflight['validation'], preflight['corrupted_validation_proxy']) == (91000, 19500, 3900)
    assert preflight['test_images_opened'] == 0 and preflight['trainable_parameters'] == 8407066
    print('PREFLIGHT PASSED. No training started. Cell 4 is ready.')

    def download_review(folder, name, require_stage_manifest=False):
        folder = Path(folder)
        if require_stage_manifest:
            manifest = json.loads((folder / 'hash_manifest.json').read_text())
            for item in manifest['artifacts']:
                path = (folder / item['name']).resolve()
                assert path.is_relative_to(folder.resolve()), 'Unsafe artifact path'
                assert path.stat().st_size == item['size_bytes'] and file_hash(path) == item['sha256'], f'Artifact mismatch: {path}'
        items = []
        for path in sorted(folder.rglob('*')):
            if not path.is_file() or path.suffix in ('.pth', '.tmp'):
                continue
            if folder == TRAINING_ROOT and 'comparison' in path.relative_to(folder).parts:
                continue
            items.append({'name': path.relative_to(folder).as_posix(), 'sha256': file_hash(path), 'size_bytes': path.stat().st_size})
        package = TRAINING_ROOT.parent / (name + '_review_package.zip')
        temporary = package.with_suffix('.partial.zip')
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('review_artifact_hashes.json', json.dumps({'artifacts': items}, indent=2))
            for item in items:
                archive.write(folder / item['name'], arcname=item['name'])
        temporary.replace(package)
        print('Review package:', package)
        print('SHA-256:', file_hash(package))
        print('Keep all .pth checkpoint files in Drive; they are not included in this review ZIP.')
        files.download(str(package))
    """)
    md("""
    ## 4. Train or resume the two matched arms

    Set `RUN_CONTROLLED_TRAINING = True` after preflight. Watch `CHECKPOINT` lines for durable
    batch progress. `RESUME` reports the arm, epoch and completed batches restored. The previous
    checkpoint slot stays intact until a new slot has been fully saved and hashed.

    Both arms complete their 12-epoch budget. Checkpoint selection uses validation only. If an arm
    never reaches the clean validation floor, the failure is recorded and comparison stays blocked.
    """)
    code("""
    RUN_CONTROLLED_TRAINING = False
    assert RUN_CONTROLLED_TRAINING, 'Set True after the successful training preflight.'
    assert 'train_base' in globals(), 'Rerun cells 1-3 in this runtime first.'
    run_logged(train_base + ['--stage', 'train'], 'training')
    training_summary = json.loads((TRAINING_ROOT / 'training_summary.json').read_text())
    print('Status:', training_summary['status'])
    for arm, result in training_summary['arms'].items():
        print(arm, '| eligible:', result['eligible_checkpoint'], '| selected epoch:', result['best'])
    print('Ready for comparison:', training_summary['ready_for_comparison'])
    print('Test and external images were not evaluated during training.')
    """)
    md("## 5. Download training evidence; keep the checkpoints in Drive")
    code("""
    assert (TRAINING_ROOT / 'training_summary.json').is_file(), 'Training has not completed; resume cell 4.'
    download_review(TRAINING_ROOT, 'resnet18_controlled_robustness_training_v1')
    """)
    md("""
    ## 6. Internal before/after comparison — all 16 conditions

    Set `RUN_INTERNAL_COMPARISON = True` after reviewing training completion. The selected
    checkpoints are frozen by hash. Each new model predicts the same 19,500 images in all 16
    conditions. The historical probability shards are hash checked and reused. Completed new
    inference shards are saved every 1,500 images and reused after a disconnect.
    """)
    code("""
    RUN_INTERNAL_COMPARISON = False
    assert RUN_INTERNAL_COMPARISON, 'Set True after both training arms complete with eligible checkpoints.'
    assert json.loads((TRAINING_ROOT / 'training_summary.json').read_text())['ready_for_comparison']
    compare_base = [sys.executable, '-u', str(PROJECT_ROOT / 'src/compare_controlled_robustness.py'),
                    '--training-dir', str(TRAINING_ROOT), '--device', 'cuda']
    run_logged(compare_base + ['--stage', 'internal', '--data-dir', str(DATASET_ROOT),
                              '--original-audit-dir', str(ORIGINAL_AUDIT)], 'internal_comparison')
    print('Internal comparison:', TRAINING_ROOT / 'comparison/internal/summary.json')
    """)
    md("## 7. Download internal comparison evidence")
    code("""
    assert (TRAINING_ROOT / 'comparison/internal/summary.json').is_file(), 'Internal comparison is incomplete; resume cell 6.'
    download_review(TRAINING_ROOT / 'comparison/internal', 'resnet18_controlled_robustness_internal_v1', True)
    """)
    md("""
    ## 8. Separate LungHist700 comparison — download, extract and evaluate

    This optional-in-time final stage evaluates the same two validation-selected checkpoints on
    all four previously declared external input variants. It does not update weights or choose a
    checkpoint. Set `RUN_EXTERNAL_COMPARISON = True` when ready. The official archive (670 MB)
    and pinned RARLAB extractor are downloaded automatically; no new Drive dataset upload is needed.
    Existing extracted data are reused when complete. Completed model/variant predictions are cached.
    """)
    code("""
    RUN_EXTERNAL_COMPARISON = False
    assert RUN_EXTERNAL_COMPARISON, 'Set True when ready for the separate external comparison.'
    assert json.loads((TRAINING_ROOT / 'training_summary.json').read_text())['ready_for_comparison']
    import tempfile, urllib.request
    EXTERNAL_BASE = Path('/content/LungHist700_external_v1')
    EXTERNAL_BASE.mkdir(parents=True, exist_ok=True)
    ARCHIVE = EXTERNAL_BASE / 'LungHist700.rar'

    def md5_file(path):
        digest = hashlib.md5()
        with path.open('rb') as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(block)
        return digest.hexdigest()

    if not ARCHIVE.is_file() or ARCHIVE.stat().st_size != 670356405 or md5_file(ARCHIVE) != '82cb8790152631eba41da228522ad0ef':
        partial = ARCHIVE.with_suffix('.download')
        print('Downloading the official LungHist700 archive...', flush=True)
        urllib.request.urlretrieve('https://ndownloader.figshare.com/files/45206104', partial)
        assert partial.stat().st_size == 670356405 and md5_file(partial) == '82cb8790152631eba41da228522ad0ef', 'Archive integrity failure'
        partial.replace(ARCHIVE)
    candidates = [(p.parent.parent if p.parent.name == 'data' else p.parent) for p in EXTERNAL_BASE.rglob('data.csv')
                  if len(list((p.parent / 'images').rglob('*.jpg'))) == 691]
    if candidates:
        EXTERNAL_DIR = candidates[0]
    else:
        extractor_package = EXTERNAL_BASE / 'rarlinux-x64-723.tar.gz'
        expected = '759b4b6aa0d9f77131882162951193f3a0e54bf60e1d8dc4255aa308accab588'
        if not extractor_package.is_file() or file_hash(extractor_package) != expected:
            urllib.request.urlretrieve('https://www.rarlab.com/rar/rarlinux-x64-723.tar.gz', extractor_package)
        assert file_hash(extractor_package) == expected, 'Extractor hash mismatch'
        subprocess.run(['tar', '-xzf', str(extractor_package), '-C', str(EXTERNAL_BASE)], check=True)
        binary = EXTERNAL_BASE / 'rar/unrar'
        binary.chmod(0o755)
        EXTERNAL_DIR = Path(tempfile.mkdtemp(prefix='extracted_', dir=EXTERNAL_BASE))
        extraction_log = EXTERNAL_BASE / 'controlled_robustness_extraction.log'
        print('Extracting the verified RAR; output may be quiet...', flush=True)
        with extraction_log.open('w') as log:
            status = subprocess.run([str(binary), 'x', '-o+', '-y', str(ARCHIVE), str(EXTERNAL_DIR) + '/'],
                                    stdout=log, stderr=subprocess.STDOUT)
        if status.returncode:
            print(extraction_log.read_text()[-6000:])
            raise RuntimeError('External extraction failed; preserve the log and send it to Codex.')
    compare_base = [sys.executable, '-u', str(PROJECT_ROOT / 'src/compare_controlled_robustness.py'),
                    '--training-dir', str(TRAINING_ROOT), '--device', 'cuda']
    run_logged(compare_base + ['--stage', 'external', '--external-dir', str(EXTERNAL_DIR),
                              '--external-archive', str(ARCHIVE)], 'external_comparison')
    print('External comparison:', TRAINING_ROOT / 'comparison/external/summary.json')
    """)
    md("## 9. Download the external comparison evidence")
    code("""
    assert (TRAINING_ROOT / 'comparison/external/summary.json').is_file(), 'External comparison is incomplete; resume cell 8.'
    download_review(TRAINING_ROOT / 'comparison/external', 'resnet18_controlled_robustness_external_v1', True)
    """)
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"},
                                           "language_info": {"name": "python"}, "accelerator": "GPU"},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    OUTPUT.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(OUTPUT)
