"""Quantum_Mesh Gate 1 audit (step_03 R1): index/shard completeness, byte
boundaries, key-prefix hierarchy, dimension flow. Streams only the index and
shard headers through Modal's Volume API; compute is local; no tensor data and
no forward pass. Verdict follows R1's classification rule.
"""
import json
import struct
import hashlib
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import modal

ROOT = Path('/home/ai-conceptions/workspace/springboard')
SHARDS = [f'model-{i:05d}-of-00004.safetensors' for i in range(1, 5)]
INDEX = 'model.safetensors.index.json'
# Recorded sizes from runs/mesh_check/20260917T134210627044Z/result.json
PRIOR = {'model-00001-of-00004.safetensors': 12584894648,
         'model-00002-of-00004.safetensors': 12584902096,
         'model-00003-of-00004.safetensors': 12584902096,
         'model-00004-of-00004.safetensors': 12106127752}


def fetch(volume, name, limit):
    chunks, got = [], 0
    for chunk in volume.read_file(name):
        chunks.append(chunk)
        got += len(chunk)
        if got >= limit:
            break
    return b''.join(chunks)[:limit]


def shard_header(volume, name):
    head = fetch(volume, name, 8)
    if len(head) != 8:
        raise ValueError(f'{name}: truncated header length field')
    (length,) = struct.unpack('<Q', head)
    if not 0 < length <= 64 * 1024 * 1024:
        raise ValueError(f'{name}: implausible header size {length}')
    return json.loads(fetch(volume, name, 8 + length)[8:]), length


def main():
    report = {'status': 'RUNNING', 'checks': {}, 'errors': []}
    volume = modal.Volume.from_name('Quantum_Mesh', create_if_missing=False)
    index_bytes = fetch(volume, INDEX, 64 * 1024 * 1024)
    index = json.loads(index_bytes)
    report['index_sha256'] = hashlib.sha256(index_bytes).hexdigest()
    report['index_bytes'] = len(index_bytes)
    weight_map = index.get('weight_map') or {}
    report['checks']['index_has_weight_map'] = bool(weight_map)
    index_keys = set(weight_map)
    report['checks']['index_references_unknown_shards'] = sorted(
        set(weight_map.values()) - set(SHARDS))
    header_keys, offsets_ok = {}, True
    for name in SHARDS:
        header, length = shard_header(volume, name)
        tensors = {k: t for k, t in header.items() if k != '__metadata__'}
        header_keys[name] = set(tensors)
        bound = PRIOR[name] - 8 - length
        for key, entry in tensors.items():
            start, end = entry.get('data_offsets', [-1, -1])
            if not (0 <= start <= end <= bound):
                offsets_ok = False
                report['errors'].append(f'{name}:{key} offsets {entry}')
        report['checks'][f'{name}_tensor_count'] = len(tensors)
        report['checks'][f'{name}_header_metadata'] = header.get('__metadata__', {})
    report['checks']['byte_offsets_within_recorded_sizes'] = offsets_ok
    all_keys = set().union(*header_keys.values()) if header_keys else set()
    missing = sorted(index_keys - all_keys)
    extra = sorted(all_keys - index_keys)
    misplaced = sorted(k for k, shard in weight_map.items()
                       if shard in header_keys and k not in header_keys[shard]
                       and k in all_keys)
    report['checks']['missing_from_shards'] = len(missing)
    report['checks']['missing_examples'] = missing[:10]
    report['checks']['extra_in_shards'] = len(extra)
    report['checks']['extra_examples'] = extra[:10]
    report['checks']['misplaced_shard_assignments'] = len(misplaced)
    report['checks']['misplaced_examples'] = misplaced[:10]
    complete = not missing and not extra and not misplaced and offsets_ok
    report['checks']['index_shard_completeness'] = 'PASS' if complete else 'FAIL'

    shapes, dtypes = {}, Counter()
    templates, tshapes = Counter(), defaultdict(set)
    for name in SHARDS:
        header, _ = shard_header(volume, name)
        for key, entry in header.items():
            if key == '__metadata__':
                continue
            dtypes[entry['dtype']] += 1
            shapes[key] = entry['shape']
            template = '.'.join('<n>' if p.isdigit() else p for p in key.split('.'))
            templates[template] += 1
            tshapes[template].add(tuple(entry['shape']))
    report['total_tensors'] = sum(templates.values())
    report['example_shapes'] = {
        template: sorted(list(s)[0] for s in [tshapes[template]])[0]
        for template in list(templates)[:12]}
    report['distinct_two_dim_shapes'] = sorted(
        {tuple(shape) for shape in shapes.values() if len(shape) == 2})[:20]
    report['dtype_counts'] = dict(dtypes)
    report['key_template_counts'] = dict(templates.most_common(40))
    report['max_prefix_depth'] = max((len(t.split('.')) for t in templates), default=0)
    report['templates_with_varying_shapes'] = sorted(
        t for t, s in tshapes.items() if len(s) > 1)[:20]

    two_dim = Counter()
    for shape in shapes.values():
        if len(shape) == 2:
            two_dim[f'out_{shape[0]}'] += 1
            two_dim[f'in_{shape[1]}'] += 1
    produced = {int(k[4:]) for k in two_dim if k.startswith('out_')}
    consumed = {int(k[3:]) for k in two_dim if k.startswith('in_')}
    dead_outputs = sorted(produced - consumed)
    unproduced_inputs = sorted(consumed - produced)
    report['checks']['distinct_output_dims'] = len(produced)
    report['checks']['distinct_input_dims'] = len(consumed)
    report['checks']['dead_end_output_dims'] = dead_outputs[:25]
    report['checks']['dead_end_output_dim_count'] = len(dead_outputs)
    report['checks']['unproduced_input_dims'] = unproduced_inputs[:25]
    report['checks']['unproduced_input_dim_count'] = len(unproduced_inputs)
    report['checks']['dimension_flow'] = (
        'PASS' if not dead_outputs and not unproduced_inputs else 'REVIEW_REQUIRED')

    hints = ('point', 'coord', 'center', 'vertex', 'position', 'chunk',
             'cloud', 'spatial', 'grid')
    spatial = sorted(k for k in shapes if any(h in k.lower() for h in hints))
    matrices = [k for k in shapes if len(shapes[k]) == 2]
    report['classification'] = {
        'spatial_named_tensors': len(spatial),
        'spatial_examples': spatial[:10],
        'two_dim_weight_matrices': len(matrices),
        'verdict': ('STATIC_SPATIAL_ASSET_CANDIDATE' if spatial and not matrices
                    else 'CALLABLE_OPERATOR_CANDIDATE' if matrices
                    else 'INCONCLUSIVE')}
    report['status'] = 'EXECUTED' if not report['errors'] else 'PARTIAL'
    return report


if __name__ == '__main__':
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    directory = ROOT / 'runs/mesh_gate1' / stamp
    directory.mkdir(parents=True, exist_ok=False)
    report = main()
    (directory / 'result.json').write_text(
        json.dumps(report, indent=2, allow_nan=False))
    (directory / 'audit_script.py').write_text(
        Path(__file__).read_bytes().decode('utf-8'))
    print('RUN_DIRECTORY=' + str(directory), flush=True)
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    if report['status'] != 'EXECUTED':
        raise SystemExit(1)
