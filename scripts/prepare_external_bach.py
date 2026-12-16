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

URL = 'https://zenodo.org/api/records/3632035/files/ICIAR2018_BACH_Challenge.zip/content'
SIZE = 10419148291
MAPPING = {'Benign': 'breast_benign', 'Invasive': 'breast_malignant'}


class RemoteZip(io.RawIOBase):
    def __init__(self):
        self.pos = 0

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
        request = urllib.request.Request(URL, headers={'Range': f'bytes={start}-{start+count-1}'})
        for attempt in range(6):
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{start+count-1}/{SIZE}':
                        raise ValueError('Server did not return the exact requested archive range')
                    data = response.read(count+1)
                if len(data) != count: raise OSError('Incomplete archive range')
                self.pos += count
                return data
            except (urllib.error.URLError, OSError) as exc:
                if attempt == 5: raise
                delay = int(exc.headers.get('Retry-After', '10')) if isinstance(exc, urllib.error.HTTPError) else 5
                time.sleep(min(max(delay, 1), 60))


def atomic_json(path, payload):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2)+'\n', encoding='utf-8')
    temporary.replace(path)


def prepare(output, sample=False):
    from PIL import Image
    output.mkdir(parents=True, exist_ok=True)
    rows = []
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
        for entry in inventory:
            if sample and entry['archive_member'] not in examples: continue
            target = output/'images'/entry['relative_path']
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_file():
                import zlib
                content = target.read_bytes()
                if len(content) != entry['size_bytes'] or zlib.crc32(content) != entry['zip_crc32']:
                    raise ValueError(f'Existing image CRC/size mismatch: {target}')
            else:
                content = archive.read(entry['archive_member'])  # ZipFile verifies member CRC
                temporary = target.with_suffix('.part')
                temporary.write_bytes(content)
                temporary.replace(target)
            with Image.open(target) as im:
                im.load()
                if im.size != (2048,1536): raise ValueError(f'Unexpected image size: {target}: {im.size}')
                row = {**entry, 'width': im.width, 'height': im.height,
                       'sha256': hashlib.sha256(content).hexdigest(),
                       'rgb_sha256': hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()}
            rows.append(row)
            atomic_json(output/('sample_inventory.json' if sample else 'verified_inventory.json'), rows)
            print(f'Verified {len(rows)}/{4 if sample else 200}: {entry["relative_path"]}', flush=True)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--sample', action='store_true')
    args = parser.parse_args()
    prepare(args.output_dir, args.sample)
