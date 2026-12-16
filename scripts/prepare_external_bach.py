"""Read official BACH ZIP ranges; retain original TIFF bytes and verify ZIP CRC.

No model imports/inference. Python 3.10+. --sample downloads four predetermined
compatibility examples only; default downloads all 200 eligible images.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import random
import time
import urllib.error
import urllib.request
import zipfile
import threading
from concurrent.futures import ThreadPoolExecutor

URL = 'https://zenodo.org/api/records/3632035/files/ICIAR2018_BACH_Challenge.zip/content'
SIZE = 10419148291
MAPPING = {'Benign': 'breast_benign', 'Invasive': 'breast_malignant'}


class RemoteZip(io.RawIOBase):
    def __init__(self):
        self.pos = 0
        self.cached_start = 0
        self.cached = b''

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else SIZE + offset
        return self.pos

    def read(self, count=-1):
        count = SIZE-self.pos if count < 0 else min(count, SIZE-self.pos)
        if count <= 0: return b''
        start = self.pos
        offset = start-self.cached_start
        if offset >= 0 and offset+count <= len(self.cached):
            self.pos += count
            return self.cached[offset:offset+count]
        # ZIP header/filename/extra reads share one small HTTP request.
        fetched = min(max(count, 65536), SIZE-start)
        request = urllib.request.Request(URL, headers={'Range': f'bytes={start}-{start+fetched-1}'})
        for attempt in range(6):
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{start+fetched-1}/{SIZE}':
                        raise ValueError('Server did not return the exact requested archive range')
                    data = response.read(fetched+1)
                if len(data) != fetched: raise OSError('Incomplete archive range')
                self.cached_start, self.cached = start, data
                self.pos += count
                return data[:count]
            except (urllib.error.URLError, OSError) as exc:
                if attempt == 5: raise
                delay = int(exc.headers.get('Retry-After', '10')) if isinstance(exc, urllib.error.HTTPError) else 5
                print(f'Network retry {attempt+1}/5; waiting {max(delay,1)}s: {exc}', flush=True)
                for _ in range(max(delay,1)): time.sleep(1)


def atomic_json(path, payload):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2)+'\n', encoding='utf-8')
    temporary.replace(path)


def prepare(output, sample=False, workers=2):
    from PIL import Image
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    print('Reading the official BACH archive index; existing files will be retained.', flush=True)
    with zipfile.ZipFile(RemoteZip()) as archive:
        members = sorted((x for x in archive.infolist()
                          if x.filename.split('/')[-2] in MAPPING
                          and x.filename.lower().endswith(('.tif', '.tiff'))), key=lambda x:x.filename)
        assert len(members) == 200
        assert all(sum(x.filename.split('/')[-2] == label for x in members) == 100 for label in MAPPING)
        rng = random.Random(42)
        examples = sorted(x.filename for label in MAPPING
                          for x in rng.sample([x for x in members if x.filename.split('/')[-2] == label], 2))
        inventory = [{'archive_member': x.filename, 'zip_crc32': x.CRC,
                      'size_bytes': x.file_size, 'compressed_bytes': x.compress_size,
                      'leaf': MAPPING[x.filename.split('/')[-2]],
                      'relative_path': '/'.join(x.filename.split('/')[-2:])} for x in members]
        contract = {'dataset': 'BACH microscopy Part A labelled cohort', 'record': 'https://zenodo.org/records/3632035',
                    'archive_url': URL, 'archive_size_bytes': SIZE,
                    'full_archive_md5_verified': False, 'member_crc_verified_on_download': True,
                    'mapping': MAPPING, 'eligible_count': 200, 'eligible_inventory': inventory,
                    'review_selection': 'Two per class, Python Random(42), sorted members, before inference',
                    'review_members': examples, 'new_training': False,
                    'preprocessing': 'Existing live-demo RGB/bilinear resize 224x224/ImageNet normalization; no crop or stain search'}
        path = output/'cohort_contract.json'
        if path.exists() and json.loads(path.read_text()) != contract:
            raise ValueError('Existing BACH cohort contract differs; left unchanged')
        atomic_json(path, contract)
        selected = [entry for entry in inventory if not sample or entry['archive_member'] in examples]
        local = threading.local()
        handles = []
        def verify_entry(entry):
            target = output/'images'/entry['relative_path']
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_file():
                import zlib
                content = target.read_bytes()
                if len(content) != entry['size_bytes'] or zlib.crc32(content) != entry['zip_crc32']:
                    raise ValueError(f'Existing image CRC/size mismatch: {target}')
            else:
                print(f'Downloading {entry["relative_path"]} ({entry["compressed_bytes"]/1048576:.1f} MiB)', flush=True)
                if not hasattr(local, 'archive'):
                    local.archive = zipfile.ZipFile(RemoteZip())
                    handles.append(local.archive)
                content = local.archive.read(entry['archive_member'])  # verifies ZIP CRC
                temporary = target.with_suffix('.part')
                temporary.write_bytes(content)
                temporary.replace(target)
            with Image.open(target) as im:
                im.load()
                if im.size != (2048,1536): raise ValueError(f'Unexpected image size: {target}: {im.size}')
                row = {**entry, 'width': im.width, 'height': im.height,
                       'sha256': hashlib.sha256(content).hexdigest(),
                       'rgb_sha256': hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()}
            return row
        print(f'Checking existing files; {len(selected)} eligible images; {workers} download workers.', flush=True)
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for row in pool.map(verify_entry, selected):
                    rows.append(row)
                    atomic_json(output/('sample_inventory.json' if sample else 'verified_inventory.json'), rows)
                    print(f'Verified {len(rows)}/{len(selected)}: {row["relative_path"]}', flush=True)
        finally:
            for handle in handles: handle.close()
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--sample', action='store_true')
    parser.add_argument('--workers', type=int, choices=[1,2], default=2)
    args = parser.parse_args()
    prepare(args.output_dir, args.sample, args.workers)
