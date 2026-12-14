"""Audit CRC-VAL-HE-7K inputs without importing a model or making predictions.

Python 3.10+. Raw data stays under ignored artifacts/. Published figures contain
attributed illustrative thumbnails, not medical annotation or model predictions.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
import random
import sys
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import numpy as np
import PIL
import requests
from PIL import Image, ImageDraw, ImageFont
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from audit_perceptual_duplicates import dct_matrix, perceptual_hash

URL = "https://zenodo.org/api/records/1214456/files/CRC-VAL-HE-7K.zip/content"
SIZE = 800276929
MD5 = "2fd1651b4f94ebd818ebf90ad2b6ce06"
LABELS = {"TUM": "colon_aca", "NORM": "colon_bnt"}
CATEGORIES = {"ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"}
SPLIT_SHA256 = "999bf7a9bd1bba9f2957a9db0e13ae72adb3ecb8fdbc1f33cce40b083c1cf171"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path, algorithm="sha256"):
    value = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def download(path):
    if path.is_file():
        if path.stat().st_size != SIZE or file_hash(path, "md5") != MD5:
            raise ValueError("Existing archive fails official size/MD5; left unchanged.")
        print("Verified archive reused.", flush=True)
        return
    partial = path.with_suffix(path.suffix + ".part")
    path.parent.mkdir(parents=True, exist_ok=True)
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > SIZE:
        raise ValueError("Partial archive exceeds official size; left unchanged.")
    if offset < SIZE:
        session = requests.Session()
        session.mount("https://", HTTPAdapter(max_retries=Retry(total=4, backoff_factor=2,
            status_forcelist=[429, 500, 502, 503, 504])))
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        with session.get(URL, headers=headers, stream=True, timeout=(30, 90)) as response:
            response.raise_for_status()
            if offset and response.status_code == 206:
                if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError("Unexpected HTTP resume range.")
                mode = "ab"
            else:
                mode, offset = "wb", 0
            marker = offset // (64 * 1024 * 1024)
            with partial.open(mode) as handle:
                for block in response.iter_content(1024 * 1024):
                    handle.write(block)
                    offset += len(block)
                    new_marker = offset // (64 * 1024 * 1024)
                    if new_marker != marker:
                        print(f"Download: {offset / SIZE:.1%}", flush=True)
                        marker = new_marker
    if partial.stat().st_size != SIZE or file_hash(partial, "md5") != MD5:
        raise ValueError("Downloaded archive fails official size/MD5; partial retained.")
    partial.replace(path)
    print("Official archive size and MD5 verified.", flush=True)


def image_details(data, transform):
    with Image.open(io.BytesIO(data)) as original:
        original.verify()
    with Image.open(io.BytesIO(data)) as original:
        width, height, mode, fmt = *original.size, original.mode, original.format
        rgb = original.convert("RGB")
        canonical = rgb.resize((224, 224), Image.Resampling.BILINEAR)
    phash = perceptual_hash(io.BytesIO(data), transform)
    return {"width": width, "height": height, "mode": mode, "format": fmt,
            "sha256": sha(data), "rgb224_sha256": sha(canonical.tobytes()),
            "phash_hex": f"{phash:016x}"}


def font(size=16):
    for candidate in ("C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def contact_sheet(path, pairs, archive, dataset, title):
    canvas = Image.new("RGB", (780, 90 + len(pairs) * 292 + 70), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 10), title, fill="black", font=font(19))
    draw.text((16, 40), "LEFT: local Multi Cancer / LC25000 | RIGHT: external CRC-VAL-HE-7K", fill="black", font=font(15))
    for index, (local, external, note) in enumerate(pairs):
        y = 85 + index * 292
        sources = (dataset / local["relative_path"], io.BytesIO(archive.read(external["relative_path"])))
        for column, source in enumerate(sources):
            with Image.open(source) as image:
                thumb = image.convert("RGB")
                thumb.thumbnail((264, 264), Image.Resampling.LANCZOS)
                canvas.paste(thumb, (20 + column * 390, y))
        draw.text((20, y + 266), Path(local["relative_path"]).name, fill="black", font=font(12))
        draw.text((410, y + 266), Path(external["relative_path"]).name[:43], fill="black", font=font(11))
        draw.text((292, y + 8), note, fill="black", font=font(12))
    footer = canvas.height - 65
    draw.text((16, footer), "Display thumbnails are resized; equal display size does not mean equal tissue scale.", fill="black", font=font(13))
    draw.text((16, footer + 20), "External: Kather, Halama & Marx, doi:10.5281/zenodo.1214456, CC BY 4.0.", fill="black", font=font(13))
    draw.text((16, footer + 40), "Local source: Borkowski et al., LC25000, arXiv:1912.12142. No model predictions.", fill="black", font=font(13))
    canvas.save(path)


def run(args):
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "progress.json", {"stage": "download", "does_not_run_a_model": True})
    download(args.archive)
    write_json(output / "progress.json", {"stage": "external_decode", "does_not_run_a_model": True})
    transform = dct_matrix(32)
    records, excluded, members_by_size = [], Counter(), defaultdict(list)
    with zipfile.ZipFile(args.archive) as archive:
        images = [item for item in archive.infolist() if not item.is_dir()
                  and PurePosixPath(item.filename).suffix.lower() in {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
                  and "__MACOSX" not in PurePosixPath(item.filename).parts]
        if len(images) != 7180:
            raise ValueError(f"Expected 7180 image members, found {len(images)}")
        for index, member in enumerate(sorted(images, key=lambda item: item.filename)):
            category = PurePosixPath(member.filename).parent.name
            if category not in CATEGORIES:
                raise ValueError(f"Unknown source category: {member.filename}")
            data = archive.read(member)
            row = {"relative_path": member.filename, "source_label": category,
                   "mapped_leaf": LABELS.get(category, ""), "included": category in LABELS,
                   "bytes": len(data), **image_details(data, transform)}
            records.append(row)
            if row["included"]:
                members_by_size[len(data)].append(row)
            else:
                excluded[category] += 1
            if (index + 1) % 1000 == 0:
                print(f"External decoded/verified: {index + 1}/7180", flush=True)
        write_csv(output / "external_inventory.csv", records)
        selected = [row for row in records if row["included"]]
        write_csv(output / "eligible_images.csv", selected)
        print("Eligible label counts:", dict(Counter(row["mapped_leaf"] for row in selected)), flush=True)
        write_json(output / "progress.json", {"stage": "local_comparison", "external_images_verified": len(records)})
        split_bytes = (ROOT / "research/splits/practical_leakage_reduced_split_v1.csv").read_bytes()
        if sha(split_bytes) != SPLIT_SHA256:
            raise ValueError("Fixed split manifest hash mismatch")
        split_rows = list(csv.DictReader(io.StringIO(split_bytes.decode("utf-8-sig"))))
        manifest_paths = {row["relative_path"] for row in split_rows}
        if len(split_rows) != 130000 or len(manifest_paths) != 130000:
            raise ValueError("Fixed manifest must contain130000 distinct images")
        discovered = {path.relative_to(args.data_dir).as_posix(): path
            for path in args.data_dir.rglob("*") if path.is_file()
            and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}}
        if manifest_paths - discovered.keys():
            raise ValueError("Images from the fixed manifest are missing locally")
        extra_local_paths = sorted(discovered.keys() - manifest_paths)
        local_paths = [discovered[name] for name in sorted(manifest_paths)]
        exact_matches, size_candidates = [], 0
        for path in local_paths:
            candidates = members_by_size.get(path.stat().st_size, [])
            if candidates:
                size_candidates += 1
                digest = file_hash(path)
                exact_matches.extend({"local_path": path.relative_to(args.data_dir).as_posix(),
                                      "external_path": row["relative_path"]}
                                     for row in candidates if row["sha256"] == digest)
        colon_paths = [path for path in local_paths if path.parent.name in LABELS.values()]
        if len(colon_paths) != 10000:
            raise ValueError("Expected10000 local colon images")
        def inspect_local(path):
            return {"relative_path": path.relative_to(args.data_dir).as_posix(), "subclass": path.parent.name,
                    **image_details(path.read_bytes(), transform)}
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            local = list(executor.map(inspect_local, colon_paths))
        write_csv(output / "local_colon_inventory.csv", local)
        local_hash = np.array([int(row["phash_hex"], 16) for row in local], dtype=np.uint64)
        external_hash = np.array([int(row["phash_hex"], 16) for row in selected], dtype=np.uint64)
        nearest = []
        for start in range(0, len(selected), 64):
            distance = np.bitwise_count(external_hash[start:start + 64, None] ^ local_hash[None, :])
            for offset, distances in enumerate(distance):
                index = start + offset
                best = int(distances.argmin())
                nearest.append({"external_path": selected[index]["relative_path"],
                    "external_leaf": selected[index]["mapped_leaf"], "local_path": local[best]["relative_path"],
                    "local_leaf": local[best]["subclass"], "phash_distance": int(distances[best])})
        write_csv(output / "nearest_local_colon_phash.csv", nearest)
        canonical_index = defaultdict(list)
        for row in local:
            canonical_index[row["rgb224_sha256"]].append(row["relative_path"])
        canonical_matches = [{"local_path": path, "external_path": row["relative_path"]}
            for row in selected for path in canonical_index[row["rgb224_sha256"]]]
        rng = random.Random(42)
        sample_rows = []
        for label, leaf in LABELS.items():
            local_samples = rng.sample([row for row in local if row["subclass"] == leaf], 4)
            external_samples = rng.sample([row for row in selected if row["source_label"] == label], 4)
            pairs = [(left, right, f"{leaf}\nseed=42") for left, right in zip(local_samples, external_samples)]
            sample_rows.extend({"figure": f"source_comparison_{leaf}.jpg", "row": index + 1,
                "local_path": left["relative_path"], "external_path": right["relative_path"]}
                for index, (left, right, _) in enumerate(pairs))
            contact_sheet(output / f"source_comparison_{leaf}.jpg", pairs, archive, args.data_dir,
                          f"Known-label compatibility examples: {leaf}")
        local_by_path = {row["relative_path"]: row for row in local}
        external_by_path = {row["relative_path"]: row for row in selected}
        closest = sorted(nearest, key=lambda row: (row["phash_distance"], row["external_path"]))[:6]
        pairs = [(local_by_path[row["local_path"]], external_by_path[row["external_path"]],
                  f"pHash={row['phash_distance']}\nreview only") for row in closest]
        contact_sheet(output / "closest_phash_review.jpg", pairs, archive, args.data_dir,
                      "Six nearest pHash pairs: similarity is not duplicate confirmation")
        write_csv(output / "visual_sample_manifest.csv", sample_rows)
    counts = dict(Counter(row["source_label"] for row in records))
    summary = {"schema_version": 1, "status": "crc7k_input_compatibility_audit_complete",
        "does_not_run_a_model": True, "not_a_performance_result": True,
        "archive": {"url": URL, "size_bytes": args.archive.stat().st_size, "md5": MD5,
                    "sha256": file_hash(args.archive)},
        "external_image_count": len(records), "source_label_counts": counts,
        "eligible_image_count": len(selected), "eligible_leaf_counts": dict(Counter(row["mapped_leaf"] for row in selected)),
        "excluded_image_count": sum(excluded.values()), "excluded_categories": dict(excluded),
        "external_dimensions": dict(Counter(f"{row['width']}x{row['height']}" for row in records)),
        "external_formats": dict(Counter(row["format"] for row in records)),
        "fixed_local_manifest_sha256": SPLIT_SHA256,
        "non_manifest_local_images_excluded": extra_local_paths,
        "eligible_sha256_unique": len({row["sha256"] for row in selected}),
        "eligible_rgb224_unique": len({row["rgb224_sha256"] for row in selected}),
        "byte_exact_overlap_scan": {"local_image_count": len(local_paths), "local_size_candidates_hashed": size_candidates,
                                    "matching_pairs": exact_matches},
        "colon_similarity_scan": {"local_image_count": len(local), "external_image_count": len(selected),
            "compared_pairs": len(local) * len(selected), "canonical_rgb224_matches": canonical_matches,
            "nearest_distance_histogram": dict(sorted(Counter(row["phash_distance"] for row in nearest).items())),
            "minimum_nearest_distance": min(row["phash_distance"] for row in nearest),
            "external_images_with_nearest_distance_le8": sum(row["phash_distance"] <= 8 for row in nearest)},
        "limitations": ["Normal mucosa is a narrower nonmalignant-colon target, not all benign tissue.",
            "No physical scale was recovered for local processed images; equal pixel sizes do not prove equal field of view.",
            "Exact/canonical matches and a single-orientation pHash screen cannot prove absence of transformed/cropped relatives.",
            "No patient IDs were inferred from filenames; source patient count is not a local patient-wise independence proof.",
            "No stain normalization, label filtering by predictions, checkpoint changes or model inference occurred."],
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pillow": PIL.__version__},
        "script_sha256": file_hash(Path(__file__)),
        "phash_implementation_sha256": file_hash(ROOT / "src/audit_perceptual_duplicates.py")}
    write_json(output / "summary.json", summary)
    write_json(output / "progress.json", {"stage": "complete", "does_not_run_a_model": True})
    write_json(output / "artifact_hashes.json", {path.name: {"sha256": file_hash(path), "bytes": path.stat().st_size}
        for path in sorted(output.iterdir()) if path.is_file() and path.name != "artifact_hashes.json"})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "archive/Multi Cancer/Multi Cancer")
    parser.add_argument("--archive", type=Path, default=ROOT / "artifacts/external_crc7k/CRC-VAL-HE-7K.zip")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "research/dataset_audits/crc_val_he_7k_v1")
    parser.add_argument("--workers", type=int, default=4)
    run(parser.parse_args())
