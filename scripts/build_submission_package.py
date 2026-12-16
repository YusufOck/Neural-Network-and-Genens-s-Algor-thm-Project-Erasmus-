"""Package the committed project and existing evidence; never run model code.

Run with Python 3.10 after committing the intended documentation. Large raw data and
weights remain excluded according to the tracked repository. Uncommitted/staged user
files are not included in the source snapshot.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "deliverables/NNGA_Submission_Mehmet_Yusuf_Ocak_Erasmus.zip"
STATE = ROOT / "artifacts/submission_20261216"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_live_evidence(path):
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        manifest = json.loads(archive.read("evidence_hashes.json"))
        for name, expected in manifest.items():
            content = archive.read(name)
            assert hashlib.sha256(content).hexdigest() == expected["sha256"], name
            assert len(content) == expected["size_bytes"], name
        replay = json.loads(archive.read("frozen_replay/verification_report.json"))
        assert replay["all_passed"] is True
        assert replay["verification_rows"] == replay["passed_rows"] == 37
        assert replay["failed_rows"] == 0
    return {"recorded_replay_rows": 37, "recorded_replay_passed": 37,
            "new_inference_started": False}


def main():
    STATE.mkdir(parents=True, exist_ok=True)
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    files = {
        "Report.pdf": ROOT / "deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.pdf",
        "Report.docx": ROOT / "deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.docx",
        "README_EN.md": ROOT / "docs/SUBMISSION_README_EN.md",
        "Live_Demo_Evidence.zip": ROOT / "deliverables/NNGA_Live_Demo_Evidence.zip",
        "Source_External_Example.png": ROOT / "research/dataset_audits/external_search_20261216/source_vs_crc_colon_aca.png",
    }
    for path in files.values():
        assert path.is_file(), path
    # The source snapshot must agree with the files presented as current documents.
    for name in ("Report.pdf", "Report.docx", "README_EN.md", "Source_External_Example.png"):
        relative = files[name].relative_to(ROOT).as_posix()
        stored = subprocess.check_output(["git", "show", f"{revision}:{relative}"], cwd=ROOT)
        current = files[name].read_bytes()
        if relative.endswith(".md"):
            assert stored.replace(b"\r\n", b"\n") == current.replace(b"\r\n", b"\n"), relative
        else:
            assert hashlib.sha256(stored).hexdigest() == sha256(files[name]), relative
    replay = verify_live_evidence(files["Live_Demo_Evidence.zip"])
    with tempfile.TemporaryDirectory(prefix="package_", dir=STATE) as folder:
        stage = Path(folder)
        source = stage / "Source_Code.zip"
        subprocess.run(["git", "archive", "--format=zip", "--prefix=NNGA/",
                        "--output", str(source), revision], cwd=ROOT, check=True)
        with zipfile.ZipFile(source) as archive:
            assert archive.testzip() is None
            assert "NNGA/src/train.py" in archive.namelist()
            assert not any(name.lower().endswith((".pth", ".pt", ".ckpt"))
                           for name in archive.namelist())
        files["Source_Code.zip"] = source
        manifest = {
            "schema_version": 1,
            "author": "MEHMET YUSUF OCAK — ERASMUS",
            "source_commit": revision,
            "does_not_train_or_infer": True,
            "live_evidence_verification": replay,
            "files": {name: {"sha256": sha256(path), "size_bytes": path.stat().st_size}
                      for name, path in files.items()},
        }
        temporary = stage / "submission.zip"
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED,
                             compresslevel=6) as archive:
            for name, path in files.items():
                archive.write(path, name)
            archive.writestr("SHA256SUMS.json", json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        with zipfile.ZipFile(temporary) as archive:
            assert archive.testzip() is None
            for name, item in manifest["files"].items():
                with archive.open(name) as handle:
                    digest = hashlib.sha256()
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(chunk)
                assert digest.hexdigest() == item["sha256"], name
        os.replace(temporary, OUTPUT)
    checksum = sha256(OUTPUT)
    OUTPUT.with_suffix(".zip.sha256").write_text(f"{checksum}  {OUTPUT.name}\n", encoding="utf-8")
    state = {"status": "submission_package_complete", "source_commit": revision,
             "output": str(OUTPUT), "size_bytes": OUTPUT.stat().st_size,
             "sha256": checksum, "manifest": manifest}
    (STATE / "checkpoint.json").write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in state.items() if key != "manifest"}, indent=2))


if __name__ == "__main__":
    main()
