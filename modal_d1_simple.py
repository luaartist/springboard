import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import modal

ROOT = Path('/home/ai-conceptions/workspace/springboard')
VOLUME = modal.Volume.from_name('Quantum_Mesh', create_if_missing=False)
IMAGE = (
    modal.Image.debian_slim(python_version='3.11')
    .pip_install('torch==2.5.1', 'safetensors')
)

app = modal.App('springboard-mesh-d1-simple')

INDEX_PATH = 'model.safetensors.index.json'
SHARDS = [
    'model-00001-of-00004.safetensors',
    'model-00002-of-00004.safetensors',
    'model-00003-of-00004.safetensors',
    'model-00004-of-00004.safetensors',
]

def sha256_file(path, chunk_size=8 << 20):
    sha256 = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(chunk_size), b''):
            sha256.update(chunk)
    return sha256.hexdigest()

@app.function(
    image=IMAGE,
    volumes={'/mesh': VOLUME},
    cpu=4,
    memory=16384,
    timeout=600,
)
def run_simple():
    root = Path('/mesh')
    result = {
        'status': 'SUCCESS',
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'file_hashes': {},
        'errors': [],
    }
    # Hash index
    index_path = root / INDEX_PATH
    if not index_path.is_file():
        result['errors'].append('index file missing')
        result['status'] = 'FAILED'
        return result
    result['file_hashes'][INDEX_PATH] = sha256_file(index_path)
    # Hash shards
    for shard in SHARDS:
        shard_path = root / shard
        if not shard_path.is_file():
            result['errors'].append(f'shard file missing: {shard}')
            result['status'] = 'FAILED'
            return result
        result['file_hashes'][shard] = sha256_file(shard_path)
    result['finished_utc'] = datetime.now(timezone.utc).isoformat()
    return result

@app.local_entrypoint()
def main():
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    directory = ROOT / 'runs' / 'd1_simple' / stamp
    directory.mkdir(parents=True, exist_ok=False)
    (directory / 'launcher.py').write_bytes(Path(__file__).read_bytes())
    print('RUN_DIRECTORY=' + str(directory), flush=True)
    result = run_simple.remote()
    (directory / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    print('RESULT_STATUS=' + result['status'], flush=True)
    print('HASHES=' + json.dumps(result['file_hashes'], indent=2), flush=True)
