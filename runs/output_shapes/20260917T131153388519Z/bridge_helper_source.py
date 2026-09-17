"""Connected symbiotic loop on Modal: intact trees + trained bridge + TPH operator."""
import json
from pathlib import Path
import modal

ROOT = Path('/home/ai-conceptions/workspace/springboard')
app = modal.App('springboard-symbiotic-loop')
image = modal.Image.debian_slim(python_version='3.11').pip_install(
    'torch==2.4.1', 'numpy==1.26.4', 'safetensors==0.4.5', 'transformers==4.44.2')
volumes = {'/weights/assembled': modal.Volume.from_name('156_epoch2', create_if_missing=False),
           '/weights/tph': modal.Volume.from_name('TPH_1667', create_if_missing=False),
           '/weights/trees': modal.Volume.from_name('springboard-400-trees', create_if_missing=False)}
output_volume = modal.Volume.from_name('Quantum_PT', create_if_missing=False)
volumes['/evidence'] = output_volume

SITES, STEPS, ALPHA, KAPPA, IOTA = 156, 3, 0.5, 0.05, 0.1


def resolve_combined_state(base, tph_state, adapters):
    """Merge checkpoint dicts exactly as the saved binding evidence prescribes."""
    combined = {'epoch2.' + k: v for k, v in base.items()}
    combined.update({'tph.' + k: v for k, v in tph_state.items()})
    combined.update(adapters)
    required = {'epoch2.position_embedding', 'epoch2.token_embedding.weight',
                'tph.token_embedding.weight', 'adapter_down.weight',
                'adapter_up.weight', 'phase_projection.weight', 'lm_head.weight'}
    absent = sorted(required - set(combined))
    if absent:
        raise KeyError(f'required bridge keys absent: {absent}')
    return combined


def classify_binding(expected_keys, combined, shapes, unused):
    """Compare key sets; shapes maps key -> sequence for the overlap check."""
    missing = sorted(set(expected_keys) - set(combined))
    unexpected = sorted(set(combined) - set(expected_keys))
    mismatched = {k: [list(combined[k]), list(shapes[k])] for k in combined
                  if k in shapes and list(combined[k]) != list(shapes[k])}
    active_missing = set(missing) - set(unused)
    return {'missing': missing, 'unexpected': unexpected, 'mismatched': mismatched,
            'ok': not active_missing and not mismatched}


def dynamics_step(Z, proj, alpha, bridge_vec, tph_vec, bound=5.0):
    """One synchronous step: ring messages from snapshot, then bounded state update.

    Z: (S, D) current state; proj: (S,) tree projection per site;
    bridge_vec/tph_vec: (D,) pre-scaled feedback vectors shared across sites.
    Returns (Z_next, messages).
    """
    import numpy as np
    Z = np.asarray(Z, dtype=np.float64)
    proj = np.asarray(proj, dtype=np.float64)
    bridge_vec = np.asarray(bridge_vec, dtype=np.float64)
    tph_vec = np.asarray(tph_vec, dtype=np.float64)
    if not (np.isfinite(Z).all() and np.isfinite(proj).all()
            and np.isfinite(bridge_vec).all() and np.isfinite(tph_vec).all()):
        raise ValueError('nonfinite state, projection, or feedback input')
    shifted_right = np.roll(proj, 1)   # message from left neighbor
    shifted_left = np.roll(proj, -1)   # message from right neighbor
    messages = alpha * (shifted_right + shifted_left)
    Z_next = Z + messages[:, None] + bridge_vec[None, :] + tph_vec[None, :]
    return np.clip(Z_next, -bound, bound), messages


def site_projection(y_rows, num_rf=200):
    """Contract projection: RF mean minus ExtraTrees mean, per site row of 400."""
    import numpy as np
    y = np.asarray(y_rows, dtype=np.float64)
    if y.ndim == 1:
        y = y[None, :]
    if y.shape[1] != 2 * num_rf:
        raise ValueError(f'expected 400 tree responses per site, got shape {y.shape}')
    if not np.isfinite(y).all():
        raise ValueError('nonfinite tree response in projection input')
    return y[:, :num_rf].mean(axis=1) - y[:, num_rf:].mean(axis=1)


def _construct_bridge(load_file, torch, sys):
    """Probe-verified construction from real 156_epoch2 artifacts (ap-zTphe975TzSAusQeO0Svs0)."""
    sys.dont_write_bytecode = True
    sys.path.insert(0, '/weights/assembled')
    from model import QuantumEnhancedTransformer, SwarmBridgedModel
    from modeling_tph import TPHForCausalLM
    from configuration_tph import TPHConfig
    base = load_file('/weights/assembled/model-001.safetensors')
    tph_full = load_file('/weights/assembled/model.safetensors')
    adapters = torch.load('/weights/assembled/swarm_adapters.pt',
                          map_location='cpu', weights_only=True)
    coords = adapters.pop('consensus_coords', None)
    if coords is None:
        raise ValueError('swarm_adapters.pt missing consensus_coords')
    combined = resolve_combined_state(base, tph_full, adapters)
    layers = sorted({int(k.split('.')[2]) for k in combined if k.startswith('epoch2.blocks.')})
    hidden = combined['epoch2.token_embedding.weight'].shape[1]
    with torch.device('meta'):
        backbone = QuantumEnhancedTransformer(hidden_dim=hidden, num_layers=len(layers))
        backbone.token_embedding = torch.nn.Embedding(*combined['epoch2.token_embedding.weight'].shape)
        backbone.position_embedding = torch.nn.Parameter(
            torch.empty_like(combined['epoch2.position_embedding'], device='meta'))
    del backbone.input_proj, backbone.token_type_emb
    tph_only = {k[4:]: v for k, v in combined.items() if k.startswith('tph.')}
    vocab, dim = tph_only['token_embedding.weight'].shape
    speech = sorted({int(k.split('.')[1]) for k in tph_only if '.speech_module.' in k})
    config = TPHConfig(vocab_size=vocab, hidden_dim=dim,
        max_position_embeddings=tph_only['position_embedding'].shape[0],
        num_folder_layers=len({int(k.split('.')[1]) for k in tph_only
                               if k.startswith('folder_layers.')}),
        speech_enabled=bool(speech), speech_layers=speech, tie_word_embeddings=False)
    model = SwarmBridgedModel(backbone, TPHForCausalLM(config))
    expected = set(model.state_dict())
    unused = {'tph.output_projection.weight', 'tph.temporal_weights'}
    active_missing = sorted((expected - set(combined)) - unused)
    if active_missing:
        raise ValueError(f'active missing keys: {active_missing}')
    model.load_state_dict({k: v for k, v in combined.items() if k in expected},
                          strict=False, assign=True)
    return model.eval(), coords


def token_from_signal(signal, vocab):
    """Experimental bounded numerical encoding, not a recovered tokenizer mapping."""
    import numpy as np
    if vocab < 1 or not np.isfinite(signal):
        raise ValueError('invalid vocabulary or signal')
    return int(np.clip(np.rint(signal) + vocab // 2, 0, vocab - 1))


def coordinate_loop(tree_call, bridge_call, tph_call, save_step,
                    condition='connected', sites=SITES, steps=STEPS):
    """Experimental coordinator; keeps native output channels separate and complete.

    Only scalar channel means cross into the 100-feature tree boundary. Those
    reductions, ring topology, numerical token encoding and clipping are invented
    experimental connectors, NOT checkpoint-backed architecture or preprocessing.
    """
    import numpy as np
    if condition not in ('connected', 'disconnected', 'perturbed'):
        raise ValueError(f'unknown condition: {condition}')
    rng = np.random.default_rng(42)
    features = rng.uniform(-0.5, 0.5, (sites, 100))
    channels = {}
    records = []
    for step in range(steps):
        if condition == 'perturbed' and step == 1:
            features = features.copy()
            features[0, 0] += 0.1
        snapshot = features.copy()
        trees = np.asarray(tree_call(snapshot), dtype=np.float64)
        bridge = np.asarray(bridge_call(snapshot, step), dtype=np.float64)
        tph, metadata = tph_call(snapshot, step)
        tph = np.asarray(tph, dtype=np.float64)
        for name, value in [('trees', trees), ('bridge', bridge), ('tph', tph)]:
            if value.ndim != 2 or value.shape[0] != sites or not value.shape[1]:
                raise ValueError(f'{name}: invalid output shape {value.shape}')
            if not np.isfinite(value).all():
                raise ValueError(f'{name}: nonfinite output')
        projection = site_projection(trees)
        enabled = condition != 'disconnected'
        messages = ALPHA * (np.roll(projection, 1) + np.roll(projection, -1))
        if not enabled:
            messages = np.zeros(sites)
        for name, value in [('bridge', bridge), ('tph', tph)]:
            if name not in channels:
                channels[name] = np.zeros_like(value)
            if channels[name].shape != value.shape:
                raise ValueError(f'{name}: native width changed; explicit binding required')
            channels[name] = channels[name] + value
            if not np.isfinite(channels[name]).all():
                raise ValueError(f'{name}: nonfinite recurrent channel')
        feedback = (KAPPA * channels['bridge'].mean(axis=1)
                    + IOTA * channels['tph'].mean(axis=1)) if enabled else np.zeros(sites)
        unbounded = snapshot + messages[:, None] + feedback[:, None]
        features = np.clip(unbounded, -5.0, 5.0)
        record = {'step': step, 'tph': metadata,
                  'native_widths': {'bridge': bridge.shape[1], 'tph': tph.shape[1]},
                  'tree_calls': sites * 400,
                  'state_delta_rms': float(np.square(features - snapshot).mean() ** 0.5),
                  'site_mean_std': float(features.mean(axis=1).std()),
                  'clipped_fraction': float((features != unbounded).mean()),
                  'bridge_logits_rms': float(np.square(bridge).mean() ** 0.5),
                  'mean_abs_message': float(np.abs(messages).mean())}
        save_step(record, {'inputs': snapshot, 'trees': trees, 'bridge': bridge,
                          'tph': tph, 'features_next': features,
                          'bridge_state': channels['bridge'], 'tph_state': channels['tph']})
        records.append(record)
    return records


# TPH checkpoint ordering below is a filename schedule, not established temporal semantics.


def _tph_operator(tph_paths, load_file, torch, sys, step, features):
    """Full TPH forward; filename schedule is experimental, not known chronology."""
    sys.dont_write_bytecode = True
    sys.path.insert(0, '/weights/assembled')
    from modeling_tph import TPHForCausalLM
    from configuration_tph import TPHConfig
    path = tph_paths[step % len(tph_paths)]
    obj = torch.load(path, map_location='cpu', weights_only=False)
    state = obj.get('model_state_dict', obj.get('state_dict', obj))
    state = {k: v for k, v in state.items() if hasattr(v, 'shape')}
    vocab, dim = state['token_embedding.weight'].shape
    layers = {int(k.split('.')[1]) for k in state if k.startswith('folder_layers.')}
    speech = sorted({int(k.split('.')[1]) for k in state if '.speech_module.' in k})
    config = TPHConfig(vocab_size=vocab, hidden_dim=dim,
        max_position_embeddings=state['position_embedding'].shape[0],
        num_folder_layers=len(layers), speech_enabled=bool(speech),
        speech_layers=speech, tie_word_embeddings=False)
    model = TPHForCausalLM(config)
    unused = {'temporal_weights'}
    active_missing = sorted((set(model.state_dict()) - set(state)) - unused)
    if active_missing:
        raise ValueError(f'active missing keys in {path}: {active_missing}')
    model.load_state_dict({k: v for k, v in state.items() if k in model.state_dict()},
                          strict=False, assign=True)
    model = model.eval().to('cuda')
    ids = torch.tensor([[token_from_signal(x, vocab) for x in row[:8]]
                        for row in features], device='cuda')
    speech_calls = []
    handles = [module.register_forward_hook(
        lambda module, args, output, name=name: speech_calls.append(name))
        for name, module in model.named_modules() if name.endswith('speech_module')]
    try:
        with torch.inference_mode():
            result = model(ids, return_speech=True)
        values = result.logits[:, -1, :].float().cpu().numpy()
    finally:
        for handle in handles:
            handle.remove()
    return values, {'checkpoint': str(path), 'logits_shape': list(result.logits.shape),
                    'speech_calls': speech_calls, 'speech_feedback': False}

@app.function(image=image, volumes=volumes, gpu='H100', cpu=8, memory=65536,
              timeout=2400, retries=0, max_containers=1)
def run_loop(condition: str = 'connected'):
    import gc
    import importlib.util
    import sys
    import time
    import traceback
    import numpy as np
    import torch
    from safetensors.torch import load_file
    sys.path.insert(0, '/weights/assembled')
    from model import DigitTokenizerLSD
    alpha = 0.5 if condition == 'connected' else 0.0
    sites, steps, kappa, iota, bound = SITES, STEPS, KAPPA, IOTA, 5.0
    result = {'condition': condition, 'alpha': alpha, 'status': 'FAILED',
              'steps': [], 'sites': sites, 'steps_planned': steps}
    started = time.monotonic()
    try:
        spec = importlib.util.spec_from_file_location(
            'symbiotic_trees', '/weights/trees/models/grok_400_trees.py')
        trees_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(trees_mod)
        tree_fns = [getattr(trees_mod, f'randomforest_tree{i}') for i in range(200)] + \
                   [getattr(trees_mod, f'extratrees_tree{i}') for i in range(200)]
        bridge, coords = _construct_bridge(load_file, torch, sys)
        bridge = bridge.to('cuda')
        tph_paths = sorted(__import__('pathlib').Path('/weights/tph/PTH_Models').glob('tph_model_k8s_*.pth'))
        if not tph_paths:
            raise FileNotFoundError('no TPH checkpoints found')
        rng = np.random.default_rng(42)
        Z = None  # state width derived from the TPH operator's real output width
        token_for = _make_input_adapter(torch)
        for step in range(steps):
            t0 = time.monotonic()
            X = np.clip(Z[:, 0:1] + rng.uniform(-0.05, 0.05, (sites, 1)), -5, 5) * \
                np.ones((1, 100))
            Y = np.array([[fn(row.tolist()) for fn in tree_fns] for row in X])
            if not np.isfinite(Y).all():
                raise ValueError('nonfinite tree responses')
            proj = site_projection(Y)
            bridge_logits = np.zeros((sites, 15))
            for s in range(sites):
                ids = torch.tensor([[token_for(Z[s, 0])]], device='cuda')
                c = coords[(step + s) % len(coords)].view(1, 1, 5).to('cuda')
                with torch.inference_mode():
                    logits = bridge(ids, c)
                if not torch.isfinite(logits).all():
                    raise ValueError(f'nonfinite bridge logits at step {step} site {s}')
                bridge_logits[s] = logits[0, 0, :].float().cpu().numpy()
            tph_vec, tph_path = _tph_operator(tph_paths, load_file, torch, sys, step)
            tph_vec = tph_vec.astype(np.float64)
            if Z is None:
                Z = rng.uniform(-0.5, 0.5, (sites, tph_vec.shape[0]))
            bridge_vec = np.zeros(tph_vec.shape[0])  # bridge contributes only its real dims
            bridge_vec[:15] = kappa * bridge_logits.mean(axis=0)[:min(15, tph_vec.shape[0])]
            Z_next, messages = dynamics_step(Z, proj, alpha, bridge_vec,
                                             iota * tph_vec, bound=bound)
            step_record = {'step': step, 'tph_checkpoint': tph_path,
                'mean_abs_message': float(np.abs(messages).mean()),
                'state_std': float(Z_next.std()),
                'bridge_logits_rms': float(bridge_logits.std()),
                'tree_projection_std': float(proj.std()),
                'elapsed_s': time.monotonic() - t0}
            result['steps'].append(step_record)
            print('STEP ' + json.dumps(step_record), flush=True)
            Z = Z_next
            gc.collect()
            torch.cuda.empty_cache()
        result['final_state_summary'] = {
            'std': float(Z.std()), 'min': float(Z.min()), 'max': float(Z.max())}
        result['status'] = 'EXECUTED'
    except Exception as exc:
        result['error'] = str(exc)
        result['traceback'] = traceback.format_exc()
        print(result['traceback'], flush=True)
    result['elapsed_s'] = time.monotonic() - started
    return result


@app.local_entrypoint()
def main(condition: str = 'connected'):
    from datetime import datetime, timezone
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    directory = ROOT / 'runs' / 'symbiotic_loop' / f'{stamp}_{condition}'
    directory.mkdir(parents=True, exist_ok=False)
    (directory / 'launcher.py').write_bytes(Path(__file__).read_bytes())
    print('RUN_DIRECTORY=' + str(directory), flush=True)
    result = run_loop.remote(condition)
    (directory / 'result.json').write_text(json.dumps(result, indent=2))
    print('RESULT_STATUS=' + result['status'], flush=True)
