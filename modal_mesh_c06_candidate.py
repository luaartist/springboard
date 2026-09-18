"""C06: experimental candidate forward on real Quantum_Mesh weights.

Pre-registered design (Step 04c/04d): mixer -> norm1 -> ff1 -> ff2 -> norm2
-> gate, residual on input. Label on success:
EXPERIMENTAL_CANDIDATE_EXECUTED. This is NOT native forward recovery.
Deterministic shape/finiteness checks are authoritative; a TypeSafe Jev
decision is recorded as advisory only.
"""
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import modal

ROOT = Path('/home/ai-conceptions/workspace/springboard')
VOLUME = modal.Volume.from_name('Quantum_Mesh', create_if_missing=False)
IMAGE = (modal.Image.debian_slim(python_version='3.11')
         .pip_install('torch==2.5.1',
                      index_url='https://download.pytorch.org/whl/cpu')
         .pip_install('safetensors', 'numpy', 'typesafe-sdk'))

app = modal.App('springboard-mesh-c06-candidate')

EXPECTED = {
    'mixer.weight': (512, 729), 'mixer.bias': (512,),
    'norm1.weight': (512,), 'norm1.bias': (512,),
    'ff1.weight': (2048, 512), 'ff1.bias': (2048,),
    'ff2.weight': (512, 2048), 'ff2.bias': (512,),
    'norm2.weight': (512,), 'norm2.bias': (512,),
    'gate.weight': (729, 512), 'gate.bias': (729,),
}
PREFIX = 'instance.0.variant.0.layer.0'
SHARDS = [f'model-{i:05d}-of-00004.safetensors' for i in range(1, 5)]


def sha256_stream(path, chunk=8 << 20):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(chunk), b''):
            digest.update(block)
    return digest.hexdigest()


@app.function(image=IMAGE, volumes={'/mesh': VOLUME}, cpu=4, memory=16384,
               timeout=1200, retries=0, max_containers=1,
               secrets=[modal.Secret.from_name(
                   'typesafe-secret', required_keys=['TYPESAFE_API_KEY'])])
def run_candidate():
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open

    root = Path('/mesh')
    result = {
        'status': 'FAILED', 'label': None,
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'weights': {}, 'errors': [],
    }

    index_path = root / 'model.safetensors.index.json'
    if not index_path.is_file():
        result['errors'].append('index missing')
        return result
    weight_map = json.loads(index_path.read_text())['weight_map']
    result['index_sha256'] = sha256_stream(index_path)

    def locate(component):
        return weight_map.get(f'{PREFIX}.{component}')

    missing = [k for k in EXPECTED if locate(k) is None]
    if missing:
        result['errors'].append(f'missing keys in weight_map: {missing}')
        return result

    tensors, load_seconds = {}, 0.0
    for component, shape in EXPECTED.items():
        shard = locate(component)
        if shard not in SHARDS:
            result['errors'].append(f'unexpected shard {shard!r}')
            return result
        with safe_open(root / shard, framework='pt', device='cpu') as handle:
            start = time.perf_counter()
            tensor = handle.get_tensor(f'{PREFIX}.{component}')
            load_seconds += time.perf_counter() - start
        if tuple(tensor.shape) != shape or tensor.dtype != torch.float32:
            result['errors'].append(
                f'{component}: shape {tuple(tensor.shape)} dtype {tensor.dtype}')
            continue
        tensors[component] = tensor
        result['weights'][component] = {
            'shape': list(shape), 'shard': shard,
            'sha256': hashlib.sha256(
                tensor.contiguous().numpy().tobytes()).hexdigest(),
        }
    if result['errors']:
        return result
    result['lazy_load_seconds'] = round(load_seconds, 6)
    result['all_required_keys_consumed'] = sorted(tensors) == sorted(EXPECTED)

    generator = torch.Generator().manual_seed(420)
    x = torch.randn(4, 729, generator=generator)
    result['input'] = {'shape': [4, 729], 'seed': 420,
                       'sha256': hashlib.sha256(x.numpy().tobytes()).hexdigest()}
    with torch.no_grad():
        start = time.perf_counter()
        h_mix = F.linear(x, tensors['mixer.weight'], tensors['mixer.bias'])
        h_norm = F.layer_norm(h_mix, (512,), tensors['norm1.weight'],
                              tensors['norm1.bias'], eps=1e-5)
        h_ff = F.linear(F.gelu(F.linear(h_norm, tensors['ff1.weight'],
                                        tensors['ff1.bias']),
                               approximate='none'),
                        tensors['ff2.weight'], tensors['ff2.bias'])
        h_out = F.layer_norm(h_mix + h_ff, (512,), tensors['norm2.weight'],
                             tensors['norm2.bias'], eps=1e-5)
        output = x + F.linear(h_out, tensors['gate.weight'], tensors['gate.bias'])
        result['forward_seconds'] = round(time.perf_counter() - start, 6)
    # DynamicFlux invariants from the stored design. Entropy threshold 0.90 is
    # recorded shard metadata; "flux" has no recovered formula, so no flux
    # value is fabricated here.
    probs = F.softmax(output, dim=-1)
    entropy = -torch.sum(
        probs * torch.log(probs + 1e-9), dim=-1).mean().item()
    norm_val = output.square().mean().sqrt().item()

    result['output'] = {
        'shape': list(output.shape), 'dtype': str(output.dtype),
        'finite': bool(torch.isfinite(output).all()),
        'rms': norm_val,
        'entropy': entropy,
        'sha256': hashlib.sha256(output.numpy().tobytes()).hexdigest(),
    }

    # Advisory TypeSafe Jev decision (typed recommendation only; the
    # deterministic checks above remain authoritative).
    api_key = os.environ.get('TYPESAFE_API_KEY')
    if api_key:
        try:
            from typesafe_sdk import TypeSafeClient, Choice, Noul
            with TypeSafeClient(api_key=api_key, model='jev-latest',
                                timeout=60) as client:
                state = {
                    'instance': PREFIX,
                    'output_shape': list(output.shape),
                    'is_finite': result['output']['finite'],
                    'rms_norm': norm_val,
                    'entropy': entropy,
                    'dynamicflux_entropy_threshold': 0.90,
                    'entropy_exceeds_threshold': entropy > 0.90,
                    'flux': 'NOT_DEFINED_NO_RECOVERED_FORMULA',
                }
                questions = {
                    'route_evaluation': Choice(
                        instructions=(
                            'Evaluate forward pass stability based on output '
                            'invariants.'),
                        criteria={
                            'stable_ground': (
                                'Finite output, normalized RMS within '
                                '0.1-10.0 range'),
                            'divergent': (
                                'Exploding variance or near-infinite values'),
                            'collapsed_null': (
                                'All-zero or degenerate output state'),
                        }),
                    'advance_recurrent_gate': Noul(
                        instructions=(
                            'Can this layer pass into multi-step recurrent '
                            'loops?')),
                }
                decision = client.system_one(state=state, questions=questions)
            result['advisory_jev'] = {
                'model': 'jev-latest',
                'evaluation': decision.choices['route_evaluation'].choice,
                'advance': decision.nouls['advance_recurrent_gate'].noul,
                'advisory_only': True,
            }
        except Exception as exc:  # advisory must not fail the run
            result['advisory_jev'] = {'error': type(exc).__name__,
                                      'detail': str(exc)[:300]}
    ok = (result['output']['shape'] == [4, 729] and result['output']['finite']
          and result['all_required_keys_consumed'])
    result['status'] = 'EXECUTED' if ok else 'FAILED'
    result['label'] = 'EXPERIMENTAL_CANDIDATE_EXECUTED' if ok else None
    result['is_native_recovery'] = False
    result['finished_utc'] = datetime.now(timezone.utc).isoformat()
    return result


@app.local_entrypoint()
def main():
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    directory = ROOT / 'runs' / 'mesh_c06' / stamp
    directory.mkdir(parents=True, exist_ok=False)
    (directory / 'launcher.py').write_bytes(Path(__file__).read_bytes())
    print('RUN_DIRECTORY=' + str(directory), flush=True)
    result = run_candidate.remote()
    (directory / 'result.json').write_text(
        json.dumps(result, indent=2, allow_nan=False))
    print('RESULT_STATUS=' + result['status'], flush=True)
    print('LABEL=' + str(result.get('label')), flush=True)
    if result.get('output'):
        print('OUTPUT_RMS=' + str(result['output']['rms']), flush=True)
        print('OUTPUT_ENTROPY=' + str(result['output']['entropy']), flush=True)
    if result.get('advisory_jev'):
        print('ADVISORY_JEV=' + json.dumps(result['advisory_jev']), flush=True)
