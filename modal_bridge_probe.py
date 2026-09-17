"""Minimal probe: intact tree bank + source-defined bridge; prints first 3 bridge outputs."""
import json
from pathlib import Path
import modal

ROOT = Path('/home/ai-conceptions/workspace/springboard')
app = modal.App('springboard-bridge-probe')
image = modal.Image.debian_slim(python_version='3.11').pip_install(
    'torch==2.4.1', 'numpy==1.26.4', 'safetensors==0.4.5', 'transformers==4.44.2')
volumes = {'/weights/assembled': modal.Volume.from_name('156_epoch2', create_if_missing=False),
           '/weights/trees': modal.Volume.from_name('springboard-400-trees', create_if_missing=False)}


@app.function(image=image, volumes=volumes, gpu='L40S', cpu=4, memory=32768,
              timeout=900, retries=0, max_containers=1)
def probe():
    import importlib.util
    import sys
    import traceback
    import numpy as np
    import torch
    from safetensors.torch import load_file
    sys.dont_write_bytecode = True
    sys.path.insert(0, '/weights/assembled')
    result = {'status': 'FAILED', 'stage': 'init', 'bridge_calls': [], 'tree_bank': None}
    try:
        # Intact tree component, invoked exactly as the verified local harness does.
        spec = importlib.util.spec_from_file_location(
            'symbiotic_trees', '/weights/trees/models/grok_400_trees.py')
        trees_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(trees_mod)
        names = [f'randomforest_tree{i}' for i in range(200)] + \
                [f'extratrees_tree{i}' for i in range(200)]
        tree_fns = [getattr(trees_mod, n) for n in names]
        x = np.random.default_rng(7).uniform(-1, 1, 100)
        y = np.array([fn(x.tolist()) for fn in tree_fns], dtype=np.float64)
        result['tree_bank'] = {'trees': len(tree_fns), 'finite': bool(np.isfinite(y).all()),
                               'rf_mean': float(y[:200].mean()),
                               'extra_mean': float(y[200:].mean()), 'std': float(y.std())}
        print('TREE_BANK ' + json.dumps(result['tree_bank']), flush=True)
        # Bridge components, constructed from their own source files.
        from model import QuantumEnhancedTransformer, SwarmBridgedModel, DigitTokenizerLSD
        from modeling_tph import TPHForCausalLM
        from configuration_tph import TPHConfig
        result['stage'] = 'load_checkpoints'
        base = load_file('/weights/assembled/model-001.safetensors')
        tph_state = load_file('/weights/assembled/model.safetensors')
        adapters = torch.load('/weights/assembled/swarm_adapters.pt',
                              map_location='cpu', weights_only=True)
        coords = adapters.pop('consensus_coords', None)
        if coords is None:
            raise ValueError('swarm_adapters.pt has no consensus_coords')
        result['coords_shape'] = list(coords.shape)
        result['stage'] = 'construct'
        layers = sorted({int(k.split('.')[1]) for k in base if k.startswith('blocks.')})
        hidden = base['token_embedding.weight'].shape[1]
        combined = {'epoch2.' + k: v for k, v in base.items()}
        combined.update({'tph.' + k: v for k, v in tph_state.items()})
        combined.update(adapters)
        if 'epoch2.position_embedding' not in combined:
            raise KeyError('epoch2.position_embedding absent from base and adapters')
        with torch.device('meta'):
            backbone = QuantumEnhancedTransformer(hidden_dim=hidden, num_layers=len(layers))
            backbone.token_embedding = torch.nn.Embedding(*base['token_embedding.weight'].shape)
            backbone.position_embedding = torch.nn.Parameter(
                torch.empty_like(combined['epoch2.position_embedding'], device='meta'))
        del backbone.input_proj, backbone.token_type_emb  # unused by bridge forward
        vocab, dim = tph_state['token_embedding.weight'].shape
        speech = sorted({int(k.split('.')[1]) for k in tph_state if '.speech_module.' in k})
        config = TPHConfig(vocab_size=vocab, hidden_dim=dim,
            max_position_embeddings=tph_state['position_embedding'].shape[0],
            num_folder_layers=len({int(k.split('.')[1]) for k in tph_state
                                   if k.startswith('folder_layers.')}),
            speech_enabled=bool(speech), speech_layers=speech, tie_word_embeddings=False)
        model = SwarmBridgedModel(backbone, TPHForCausalLM(config))
        result['stage'] = 'bind'
        expected = model.state_dict()
        missing = sorted(set(expected) - set(combined))
        unexpected = sorted(set(combined) - set(expected))
        mismatched = {k: [list(combined[k].shape), list(expected[k].shape)]
                      for k in set(combined) & set(expected)
                      if combined[k].shape != expected[k].shape}
        result['binding'] = {'missing': missing, 'unexpected': unexpected,
                             'mismatched': mismatched}
        # output_projection/temporal_weights are unused by the bridge forward path.
        unused = {'tph.output_projection.weight', 'tph.temporal_weights'}
        if (set(missing) - unused) or mismatched:
            raise ValueError(f'binding failed: missing={missing}; mismatched={mismatched}')
        model.load_state_dict({k: v for k, v in combined.items() if k in expected},
                              strict=False, assign=True)
        model = model.eval().to('cuda')
        result['stage'] = 'forward'
        tokenizer = DigitTokenizerLSD()
        examples = [('12', '34', '7'), ('123', '456', '97'), ('7', '8', '13')]
        for a, b, p in examples:
            tokens, target = tokenizer.encode(a, b, p, str(int(a) * int(b) % int(p)))
            ids = torch.tensor([tokens[:-1]], device='cuda')
            length = ids.shape[1]
            c = coords[torch.arange(length) % len(coords)].unsqueeze(0).to('cuda')
            with torch.inference_mode():
                logits = model(ids, c)
            torch.cuda.synchronize()
            entry = {'example': [a, b, p], 'logits_shape': list(logits.shape),
                     'finite': bool(torch.isfinite(logits).all()),
                     'rms': float(logits.float().square().mean().sqrt()),
                     'answer_argmax_ids': logits[0, target - 1:].argmax(-1).tolist(),
                     'expected_answer_ids': tokens[target:]}
            result['bridge_calls'].append(entry)
            print('BRIDGE_CALL ' + json.dumps(entry), flush=True)
        result['status'] = 'EXECUTED'
    except Exception as exc:
        result['error'] = str(exc)
        result['traceback'] = traceback.format_exc()
        print(result['traceback'], flush=True)
    return result


@app.local_entrypoint()
def main():
    from datetime import datetime, timezone
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    directory = ROOT / 'runs' / 'bridge_probe' / stamp
    directory.mkdir(parents=True, exist_ok=False)
    (directory / 'launcher.py').write_bytes(Path(__file__).read_bytes())
    print('RUN_DIRECTORY=' + str(directory), flush=True)
    result = probe.remote()
    (directory / 'result.json').write_text(json.dumps(result, indent=2))
    print('RESULT_STATUS=' + result['status'], flush=True)
