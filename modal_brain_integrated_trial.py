"""Real multi-component Modal trial. No temporary outputs or replacement checkpoints."""
import json
from pathlib import Path
import modal

ROOT = Path('/home/ai-conceptions/workspace/springboard')
app = modal.App('springboard-integrated-brain-trial')
image = modal.Image.debian_slim(python_version='3.11').pip_install(
    'torch==2.4.1', 'numpy==1.26.4', 'safetensors==0.4.5', 'transformers==4.44.2')
volumes = {f'/weights/{alias}': modal.Volume.from_name(name, create_if_missing=False)
           for alias, name in [('epoch2', 'Epoch_2'), ('assembled', '156_epoch2'),
                               ('tph', 'TPH_1667'), ('trees', 'springboard-400-trees'),
                               ('mesh', 'Quantum_Mesh')]}
output_volume = modal.Volume.from_name('Quantum_PT', create_if_missing=False)
volumes['/evidence'] = output_volume


@app.function(image=image, volumes=volumes, gpu='H100', cpu=8, memory=65536,
              timeout=3600, retries=0, max_containers=1)
def experiment(run_id: str):
    import gc
    import hashlib
    import importlib.util
    import sys
    import time
    import traceback
    import numpy as np
    import torch
    from safetensors.torch import load_file
    sys.dont_write_bytecode = True
    sys.path.insert(0, '/weights/assembled')
    out = Path('/evidence/telemetry/springboard') / run_id
    out.mkdir(parents=True, exist_ok=False)
    report = {'run_id': run_id, 'status': 'RUNNING', 'stages': {},
              'gpu': torch.cuda.get_device_name(), 'torch': str(torch.__version__),
              'seeds': [7, 42, 729], 'sites': 156, 'sources': {}, 'bindings': {}}
    start = time.monotonic()

    def save():
        report['elapsed_s'] = time.monotonic() - start
        (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
        output_volume.commit()

    def stage(name, operation):
        print('START ' + name, flush=True)
        t = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        record = report['stages'][name] = {'status': 'RUNNING'}
        save()
        try:
            record.update(operation() or {})
            record['status'] = record.get('verdict', 'EXECUTED')
        except Exception as exc:
            record.update(status='FAILED', error=str(exc), traceback=traceback.format_exc())
            print(record['traceback'], flush=True)
        record.update(elapsed_s=time.monotonic()-t,
                      peak_gpu_bytes=torch.cuda.max_memory_allocated())
        gc.collect()
        torch.cuda.empty_cache()
        save()
        print('END ' + name + ' ' + record['status'], flush=True)

    def stats(tensor):
        x = tensor.detach().float()
        finite = bool(torch.isfinite(x).all())
        return {'shape': list(x.shape), 'finite': finite,
                'rms': float(x.square().mean().sqrt()) if finite else None,
                'std': float(x.std(unbiased=False)) if finite else None}

    def checkpoint(path):
        path = Path(path)
        obj = (load_file(str(path)) if path.suffix == '.safetensors' else
               torch.load(path, map_location='cpu', weights_only=True))
        state = obj.get('model_state_dict', obj.get('state_dict', obj))
        state = {k: v for k, v in state.items() if isinstance(v, torch.Tensor)}
        return state, obj

    def bind(model, state, label, unused=()):
        expected = model.state_dict()
        missing = sorted(set(expected)-set(state))
        unexpected = sorted(set(state)-set(expected))
        mismatched = {k: [list(state[k].shape), list(expected[k].shape)]
                      for k in set(state)&set(expected) if state[k].shape != expected[k].shape}
        report['bindings'][label] = dict(missing=missing, unexpected=unexpected, mismatched=mismatched)
        if set(missing)-set(unused) or mismatched:
            raise ValueError(f'{label}: missing={missing}; mismatches={mismatched}')
        model.load_state_dict({k: v for k, v in state.items() if k in expected},
                              strict=False, assign=True)
        return model.eval()

    for filename in ['model.py', 'hybrid_model.py', 'modeling_tph.py', 'configuration_tph.py', 'manifest.json']:
        data = (Path('/weights/assembled') / filename).read_bytes()
        (out / filename).write_bytes(data)
        report['sources'][filename] = hashlib.sha256(data).hexdigest()
    save()
    runtime = {}

    def trees():
        path = Path('/weights/trees/models/grok_400_trees.py')
        spec = importlib.util.spec_from_file_location('trial_trees', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        names = sorted(n for n, f in vars(module).items()
                       if callable(f) and not n.startswith('_') and '_tree' in n)
        if len(names) != 400:
            raise ValueError(f'Expected 400 trees, found {len(names)}')
        records = []
        for seed in report['seeds']:
            x = np.random.default_rng(seed).uniform(-0.5, 0.5, (156, 100))
            y = np.asarray([[getattr(module, n)(row.tolist()) for n in names] for row in x])
            if not np.isfinite(y).all():
                raise ValueError('Nonfinite tree response')
            np.savez(out / f'trees_seed{seed}.npz', inputs=x, responses=y)
            runtime[seed] = torch.tensor(y.reshape(156, 5, 80).mean(-1), dtype=torch.float32)
            records.append({'seed': seed, 'shape': list(y.shape), 'std': float(y.std())})
        return {'trees': names, 'trials': records,
                'feature_semantics': 'synthetic, not EEG; coordinate projection untrained'}

    stage('trees_400_by_156', trees)

    def make_tph(state):
        from configuration_tph import TPHConfig
        from modeling_tph import TPHForCausalLM
        vocab, hidden = state['token_embedding.weight'].shape
        layers = {int(k.split('.')[1]) for k in state if k.startswith('folder_layers.')}
        speech = sorted({int(k.split('.')[1]) for k in state if '.speech_module.' in k})
        config = TPHConfig(vocab_size=vocab, hidden_dim=hidden,
            max_position_embeddings=state['position_embedding'].shape[0],
            num_folder_layers=len(layers), speech_enabled=bool(speech),
            speech_layers=speech, tie_word_embeddings=False)
        return TPHForCausalLM(config)

    def tph_sweep():
        paths = sorted(Path('/weights/tph/PTH_Models').glob('tph_model_k8s_*.pth'))
        if not paths:
            raise FileNotFoundError('No TPH checkpoints found')
        counts = {'discovered': len(paths), 'executed': 0, 'failed': 0, 'nonfinite': 0}
        for index, path in enumerate(paths):
            record = {'path': str(path), 'seed': report['seeds'][index % 3]}
            model = None
            try:
                state, _ = checkpoint(path)
                model = bind(make_tph(state), state, str(path), ('temporal_weights',)).to('cuda')
                speech_metrics = {}
                handles = [layer.speech_module.register_forward_hook(
                    lambda mod, inp, result, i=i: speech_metrics.update(
                        {str(i): {k: stats(v) for k, v in result.items()}}))
                    for i, layer in enumerate(model.folder_layers) if layer.has_speech]
                torch.manual_seed(record['seed'])
                ids = torch.randint(model.config.vocab_size, (8, 32), device='cuda')
                with torch.inference_mode():
                    result = model(ids, labels=ids, return_speech=True)
                torch.cuda.synchronize()
                record.update(status='EXECUTED', logits=stats(result.logits),
                    diagnostic_random_token_loss=float(result.loss) if torch.isfinite(result.loss) else None,
                    speech=speech_metrics)
                finite = record['logits']['finite'] and all(
                    s['finite'] for layer in speech_metrics.values() for s in layer.values())
                counts['executed'] += 1
                counts['nonfinite'] += int(not finite)
                for handle in handles:
                    handle.remove()
                del result, state
            except Exception as exc:
                counts['failed'] += 1
                record.update(status='FAILED', error=str(exc), traceback=traceback.format_exc())
            finally:
                del model
            with (out / 'tph_checkpoints.jsonl').open('a') as stream:
                stream.write(json.dumps(record, allow_nan=False) + '\n')
            if index % 50 == 0:
                print('TPH_PROGRESS ' + json.dumps(counts), flush=True)
                save()
        return dict(counts, verdict='EXECUTED' if not counts['failed'] and not counts['nonfinite'] else 'PARTIAL_OR_FAILED',
                    note='Random-token loss is not language accuracy. Seeds rotate across checkpoints.')

    def hybrid(path):
        from hybrid_model import TPHBitNetHybrid
        state, _ = checkpoint(path)
        vocab, hidden = state['token_embedding.weight'].shape
        layers = {int(k.split('.')[1]) for k in state if k.startswith('blocks.')}
        with torch.device('meta'):
            model = TPHBitNetHybrid(vocab_size=vocab, d_model=hidden,
                context_length=state['position_embedding'].shape[0], num_layers=len(layers),
                quantum_dims=state['consciousness_dims.weight'].shape[0],
                max_digits=state['arithmetic_head.weight'].shape[0]//10)
        model = bind(model, state, str(path)).to('cuda')
        records = []
        for seed in report['seeds']:
            torch.manual_seed(seed)
            ids = torch.randint(vocab, (8, 128), device='cuda')
            with torch.inference_mode():
                result = model(ids, tap_layer=None)
            records.append({'seed': seed, 'output': stats(result)})
        return {'trials': records, 'layers_requested': len(layers),
                'note': 'Source forward omits consciousness_dims/f_switch_controller.'}

    stage('epoch_2_candidate', lambda: hybrid('/weights/epoch2/quantum_epoch_2.pt'))
    stage('stitched_full_depth', lambda: hybrid('/weights/assembled/stitched_model.safetensors'))

    def bridge_trial():
        from model import QuantumEnhancedTransformer, SwarmBridgedModel, DigitTokenizerLSD
        base, _ = checkpoint('/weights/assembled/model-001.safetensors')
        tph, _ = checkpoint('/weights/assembled/model.safetensors')
        adapters, _ = checkpoint('/weights/assembled/swarm_adapters.pt')
        coords = adapters.pop('consensus_coords', None)
        if coords is None:
            raise ValueError('No trained consensus_coords in adapter checkpoint')
        combined = {'epoch2.' + k: v for k, v in base.items()}
        combined.update({'tph.' + k: v for k, v in tph.items()})
        combined.update(adapters)
        tph_state = {k[4:]: v for k, v in combined.items() if k.startswith('tph.')}
        layers = {int(k.split('.')[2]) for k in combined if k.startswith('epoch2.blocks.')}
        hidden = combined['epoch2.token_embedding.weight'].shape[1]
        with torch.device('meta'):
            backbone = QuantumEnhancedTransformer(hidden_dim=hidden, num_layers=len(layers))
            backbone.token_embedding = torch.nn.Embedding(*combined['epoch2.token_embedding.weight'].shape)
            backbone.position_embedding = torch.nn.Parameter(torch.empty_like(combined['epoch2.position_embedding'], device='meta'))
        # These two source modules are unused in forward, not substituted active parameters.
        del backbone.input_proj, backbone.token_type_emb
        model = SwarmBridgedModel(backbone, make_tph(tph_state))
        model = bind(model, combined, 'trained_swarm_bridge', ('tph.temporal_weights',)).to('cuda')
        tokenizer = DigitTokenizerLSD()
        records, speech_metrics, calls, handles = [], {}, {}, []
        for i, block in enumerate(model.epoch2.blocks):
            def count(mod, inp, output, i=i):
                calls[str(i)] = calls.get(str(i), 0) + 1
            handles.append(block.register_forward_hook(count))
        # Bridge omits speech; execute its trained speech branches explicitly as side outputs.
        for i, layer in enumerate(model.tph.folder_layers):
            if layer.has_speech:
                def speech_hook(mod, inp, output, i=i):
                    speech_metrics[str(i)] = {k: stats(v) for k, v in mod.speech_module(output).items()}
                handles.append(layer.register_forward_hook(speech_hook))
        for seed in report['seeds']:
            rng = np.random.default_rng(seed)
            tasks = []
            for _ in range(156):
                p = int(rng.integers(2, 1025))
                a, b = [int(x) for x in rng.integers(0, p, 2)]
                tasks.append((a, b, p))
            for condition in ['saved_coords', 'zero_coords', 'tree_coords', 'shifted_tree_coords']:
                losses, correct, total = [], 0, 0
                for site, (a, b, p) in enumerate(tasks):
                    tokens, target = tokenizer.encode(str(a), str(b), str(p), str(a*b % p))
                    ids = torch.tensor([tokens[:-1]], device='cuda')
                    length = ids.shape[1]
                    if condition == 'saved_coords':
                        c = coords[torch.arange(length) % len(coords)].unsqueeze(0).to('cuda')
                    elif condition == 'zero_coords':
                        c = torch.zeros(1, length, 5, device='cuda')
                    else:
                        idx = site if condition == 'tree_coords' else (site + 1) % 156
                        c = runtime[seed][idx].to('cuda').view(1, 1, 5).expand(1, length, 5)
                    with torch.inference_mode():
                        logits = model(ids, c)
                        answer_logits = logits[0, target-1:]
                        labels = torch.tensor(tokens[target:], device='cuda')
                        loss = torch.nn.functional.cross_entropy(answer_logits, labels)
                    if not torch.isfinite(loss):
                        raise ValueError(f'Nonfinite bridge loss: {seed}/{condition}/{site}')
                    losses.append(float(loss))
                    correct += int((answer_logits.argmax(-1) == labels).sum())
                    total += labels.numel()
                records.append({'seed': seed, 'condition': condition, 'answer_cross_entropy': float(np.mean(losses)),
                                'teacher_forced_token_accuracy': correct/total, 'sites': 156})
                print('BRIDGE_METRICS ' + json.dumps(records[-1]), flush=True)
                (out / 'bridge_trials.json').write_text(json.dumps(records, indent=2))
                save()
        for h in handles:
            h.remove()
        return {'trials': records, 'block_calls': calls, 'last_speech_metrics': speech_metrics,
                'limitations': 'No causal mask in source backbone; scores are not generation accuracy. Coordinate adapter untrained; no recurrent site coupling.'}

    stage('trained_bridge_tree_intervention', bridge_trial)
    stage('tph_all_checkpoints_with_speech', tph_sweep)

    def mesh_binding():
        from safetensors import safe_open
        index = json.loads(Path('/weights/mesh/model.safetensors.index.json').read_text())
        weight_map = index['weight_map']
        schemas = {}
        for shard in sorted(set(weight_map.values())):
            with safe_open('/weights/mesh/' + shard, framework='pt', device='cpu') as handle:
                schemas[shard] = {k: handle.get_slice(k).get_shape() for k in handle.keys()}
        (out / 'mesh_tensor_schema.json').write_text(json.dumps(schemas, indent=2))
        return {'verdict': 'ARCHITECTURE_BINDING_REQUIRED', 'forward_executed': False,
                'indexed_tensors': len(weight_map), 'shards': len(schemas),
                'reason': 'No verified mesh forward bound; metadata inspection is not inference.'}

    stage('mesh_binding', mesh_binding)
    report['status'] = 'INCOMPLETE_SYSTEM'
    report['limitations'] = ['Independent component failures retained.',
        'No complete mesh integration; no claim of full-brain success.',
        'No trained tree-to-coordinate adapter or recurrent multi-site model coupling.']
    save()
    return report


@app.local_entrypoint()
def main():
    from datetime import datetime, timezone
    import uuid
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8]
    directory = ROOT / 'runs' / 'integrated_brain' / run_id
    directory.mkdir(parents=True, exist_ok=False)
    (directory / 'launcher.py').write_bytes(Path(__file__).read_bytes())
    (directory / 'request.json').write_text(json.dumps({'run_id': run_id, 'gpu': 'H100',
        'timeout_s': 3600, 'remote_directory': '/telemetry/springboard/' + run_id}, indent=2))
    print('DURABLE_RUN_DIRECTORY=' + str(directory), flush=True)
    result = experiment.remote(run_id)
    (directory / 'report.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps({'run_id': run_id, 'status': result['status'],
        'stages': {k: v['status'] for k, v in result['stages'].items()}}, indent=2), flush=True)
