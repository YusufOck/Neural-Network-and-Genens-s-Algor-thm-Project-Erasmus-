"""Build the organ-specified demonstration without changing any trained checkpoint."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks/resnet18_organ_aware_demo_colab.ipynb"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cell(kind, value):
    value = {"cell_type": kind, "metadata": {}, "source": dedent(value).strip().splitlines(True)}
    if kind == "code":
        value.update(execution_count=None, outputs=[])
    return value


def build(output=OUTPUT):
    config = json.loads((ROOT / "config/organ_aware_demo_v1.json").read_text(encoding="utf-8"))
    crc = json.loads((ROOT / config["crc_protocol"]).read_text(encoding="utf-8"))
    pins = {"src/predict_organ_aware.py": sha(ROOT / "src/predict_organ_aware.py"),
            "config/organ_aware_demo_v1.json": sha(ROOT / "config/organ_aware_demo_v1.json"),
            config["crc_protocol"]: config["crc_protocol_sha256"],
            "src/evaluate_external_crc7k.py": config["crc_evaluator_sha256"],
            config["reference_predictions"]: config["reference_predictions_sha256"], **crc["dependencies"]}
    for relative, expected in pins.items():
        if sha(ROOT / relative) != expected:
            raise ValueError(f"Pinned input changed: {relative}")
    cells = [cell("markdown", """
        # Organ-specified image classification — unchanged ResNet18

        **Mehmet Yusuf Ocak — Erasmus | Neural Networks and Genetic Algorithms**

        The user supplies the organ/specimen group. The original model runs once;
        only scores inside the selected group determine the conditional prediction.
        **This mode does not detect the organ automatically and does not train.**
        The original 26-way prediction remains a separate reference, not a replaced result.

        The 26 leaves are partitioned into nine selectable groups: the dataset's
        combined Lung and Colon parent is separated into two organ choices. The
        original eight parent labels and all trained weights remain unchanged.
        Blood/ALL and lymphoma are specimen/label groups, not separate anatomical organs.

        CRC evidence: conditional known-colon accuracy81.91%, macro-F1 77.88%, normal
        mucosa recall52.23%. Native26 accuracy20.57% is retained. These results cover
        this colon cohort, not external accuracy for all groups. No new training data
        or new training run is introduced by this notebook.

        Code cells1–3 connect/verify/load. Cell4 is the interactive organ/image demo.
        Cell5 replays all eight frozen CRC examples and downloads evidence.
        A reproduction result of8/8 means agreement with recorded predictions;
        those eight illustrative cases contain5 correct conditional classifications.
        Sample08 is the default illustration chosen after review; it is not a new
        random evaluation set. Sample05 remains an available failure example.

        Use the original project Google account and a T4. No original8.62GB ZIP is
        needed. Existing CRC images/ZIP are reused; if absent, only the previously
        used800MB CRC ZIP is downloaded to recover the eight known examples.
        """), cell("markdown", "## 1. Connect the original Drive"), cell("code", """
        from pathlib import Path
        import sys
        assert 'google.colab' in sys.modules, 'Run in Google Colab.'
        from google.colab import drive, files
        MY_DRIVE = Path('/content/drive/MyDrive')
        if not MY_DRIVE.is_dir():
            drive.mount('/content/drive')
        assert MY_DRIVE.is_dir(), 'Drive authorization did not finish.'
        print('Drive connected.')
        """), cell("markdown", "## 2. Verify frozen code and the original checkpoint"), cell("code", f"""
        import hashlib, json, subprocess, zipfile
        PROJECT_ROOT = Path('/content/NNGA')
        REPOSITORY_URL = 'https://github.com/YusufOck/Neural-Network-and-Genens-s-Algor-thm-Project-Erasmus-.git'
        CHECKPOINT = MY_DRIVE / 'NNGA_OUTPUTS/resnet18_lastblock_finetune_v1/best_model.pth'
        ARCHIVE = MY_DRIVE / 'NNGA_DATA/CRC-VAL-HE-7K.zip'
        DATA_DIR = Path('/content/CRC7K_external_v1/extracted')
        OUTPUT_DIR = MY_DRIVE / 'NNGA_OUTPUTS/resnet18_organ_aware_demo_v1'
        REVIEW_ZIP = OUTPUT_DIR.parent / 'resnet18_organ_aware_demo_v1_review_package.zip'
        PINNED_FILES = {pins!r}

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
            assert sha256(PROJECT_ROOT / relative) == expected, f'Frozen input mismatch: {{relative}}'
        assert CHECKPOINT.is_file(), f'Original checkpoint missing: {{CHECKPOINT}}'
        assert sha256(CHECKPOINT) == {config['checkpoint_sha256']!r}, 'Checkpoint differs.'
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        print('Git commit:', subprocess.check_output(['git', '-C', str(PROJECT_ROOT), 'rev-parse', 'HEAD'], text=True).strip())
        print('Checkpoint SHA-256:', sha256(CHECKPOINT))
        print('Output:', OUTPUT_DIR)
        """), cell("markdown", "## 3. Load the frozen model; list supported organ/specimen groups"), cell("code", """
        import torch, torchvision, numpy, PIL
        sys.path.insert(0, str(PROJECT_ROOT / 'src'))
        import predict_organ_aware as demo
        CONFIG, CRC_CONFIG = demo.load_config()
        assert torch.cuda.is_available(), 'Select a T4 GPU runtime.'
        MODEL, TRANSFORM, CLASSES, TAXONOMY, METADATA = demo.load_runtime(
            CHECKPOINT, PROJECT_ROOT / CRC_CONFIG['live_config'], 'cuda')
        print('Python:', sys.version.split()[0], '| torch:', torch.__version__, '| torchvision:', torchvision.__version__)
        print('NumPy:', numpy.__version__, '| Pillow:', PIL.__version__, '| GPU:', torch.cuda.get_device_name(0))
        for group, labels in CONFIG['groups'].items():
            print(group, '->', ', '.join(labels))
        print('PREFLIGHT READY: original weights loaded; no image inference or training started.')
        """), cell("markdown", """
        ## 4. Choose the group and an image, then run this cell

        CRC examples require group **Colon**, because their organ is known from the
        source manifest. Choose an upload or Drive path for other supported groups.
        The correct image label is not an input feature. For custom images no
        ground-truth correctness claim is made. Select the actual specimen group;
        this mode cannot establish whether an incorrect group was supplied.
        """), cell("code", f"""
        GROUP = "Colon" #@param {json.dumps(list(config['groups']))}
        IMAGE_SOURCE = "CRC sample08" #@param {json.dumps(['CRC sample' + str(i).zfill(2) for i in range(1,9)]+['Upload image', 'Drive path'])}
        DRIVE_IMAGE_PATH = "" #@param {{type:"string"}}
        EXPECTED_LEAF = None
        if IMAGE_SOURCE.startswith('CRC sample'):
            assert GROUP == 'Colon', 'The CRC example is known Colon tissue. Select Colon.'
            sample_index = int(IMAGE_SOURCE.split('sample')[-1]) - 1
            record = demo.crc_review_records(CRC_CONFIG)[sample_index]
            demo.ensure_crc_examples(ARCHIVE, DATA_DIR, CRC_CONFIG, [record])
            IMAGE_PATH = DATA_DIR / record['relative_path']
            EXPECTED_LEAF = record['mapped_leaf']
        elif IMAGE_SOURCE == 'Upload image':
            uploaded = files.upload()
            assert len(uploaded) == 1, 'Upload exactly one supported image.'
            name, content = next(iter(uploaded.items()))
            IMAGE_PATH = Path('/content/organ_aware_uploads') / Path(name).name
            IMAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
            IMAGE_PATH.write_bytes(content)
        else:
            IMAGE_PATH = Path(DRIVE_IMAGE_PATH)
            assert IMAGE_PATH.is_file(), 'Set a valid Drive image path.'
        RESULT = demo.predict(IMAGE_PATH, GROUP, MODEL, TRANSFORM, CLASSES, CONFIG, EXPECTED_LEAF)
        STEM = GROUP.replace(' ', '_') + '_' + RESULT['image_sha256'][:12]
        RESULT_DIR = OUTPUT_DIR / 'interactive'
        RESULT_DIR.mkdir(parents=True, exist_ok=True)
        demo.atomic_json(RESULT_DIR / (STEM + '.json'), RESULT)
        demo.render_card(IMAGE_PATH, RESULT, RESULT_DIR / (STEM + '.png'))
        assert sha256(CHECKPOINT) == CONFIG['checkpoint_sha256']
        print('Group supplied by user:', GROUP)
        print('Conditional prediction:', RESULT['predicted_leaf'])
        print('Conditional score:', RESULT['conditional_score'])
        print('Known label:', EXPECTED_LEAF, '| correct:', RESULT['correct_when_known'])
        print('Unrestricted native26 reference:', RESULT['native_predicted_leaf'])
        print('Scope:', RESULT['group_note'])
        from IPython.display import display, Image as DisplayImage
        display(DisplayImage(filename=str(RESULT_DIR / (STEM + '.png'))))
        """), cell("markdown", """
        ## 5. Replay all eight frozen CRC examples; verify and download evidence

        This checks reproduction of the completed CRC diagnostic. It does not
        establish a new external accuracy, train a model or select favorable images.
        Both correct and incorrect examples are retained. The ZIP contains images,
        prediction JSONs, reference replay report and hashes, not model weights.
        """), cell("code", """
        REPLAY = demo.verify_crc_replay(MODEL, TRANSFORM, CLASSES, CONFIG, CRC_CONFIG,
                                       ARCHIVE, DATA_DIR, OUTPUT_DIR / 'replay')
        assert sha256(CHECKPOINT) == CONFIG['checkpoint_sha256']
        print('References reproduced:', REPLAY['reference_predictions_reproduced'], '/', REPLAY['reference_count'])
        print('Actual correct conditional classifications in these illustrative cases:', REPLAY['actual_correct_among_illustrative_samples'])
        print('Reference reproduction is not eight-case accuracy.')
        entries = {path.relative_to(OUTPUT_DIR).as_posix(): path for path in OUTPUT_DIR.rglob('*')
                   if path.is_file() and not path.name.endswith('.tmp')}
        for path in entries.values():
            if path.suffix == '.json':
                result = json.loads(path.read_text(encoding='utf-8'))
                assert result['checkpoint_sha256'] == CONFIG['checkpoint_sha256']
                assert result['predictor_sha256'] == PINNED_FILES['src/predict_organ_aware.py']
                assert result['organ_config_sha256'] == PINNED_FILES['config/organ_aware_demo_v1.json']
        entries['provenance/organ_aware_demo_v1.json'] = PROJECT_ROOT / 'config/organ_aware_demo_v1.json'
        entries['provenance/reference_predictions.json'] = PROJECT_ROOT / CONFIG['reference_predictions']
        manifest = {name: {'sha256': sha256(path), 'bytes': path.stat().st_size} for name, path in entries.items()}
        temporary = REVIEW_ZIP.with_suffix('.zip.tmp')
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            for name, path in entries.items():
                archive.write(path, name)
            archive.writestr('review_artifact_hashes.json', json.dumps(manifest, indent=2))
        temporary.replace(REVIEW_ZIP)
        print('Review package:', REVIEW_ZIP)
        print('Review package SHA-256:', sha256(REVIEW_ZIP))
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
