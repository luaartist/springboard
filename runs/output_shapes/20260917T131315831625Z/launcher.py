"""Measure complete bridge and TPH output shapes on Modal; no orchestration."""
import json
from datetime import datetime, timezone
from pathlib import Path
import modal
from modal_symbiotic_loop import _construct_bridge

ROOT = Path('/home/ai-conceptions/workspace/springboard')
app = modal.App('springboard-native-output-shapes')
image = modal.Image.debian_slim(python_version='3.11').pip_install(
    'torch==2.4.1', 'numpy==1.26.4', 'safetensors==0.4.5', 'transformers==4.44.2').add_local_python_source('modal_symbiotic_loop')
volumes = {'/weights/assembled': modal.Volume.from_name('156_epoch2'),
           '/weights/tph': modal.Volume.from_name('TPH_1667')}


@app.function(image=image, volumes=volumes, gpu='H100', memory=65536,
              timeout=600, retries=0)
def measure():
    import sys
    import torch
    from safetensors.torch import load_file
    sys.path.insert(0, '/weights/assembled')
    from configuration_tph import TPHConfig
    from modeling_tph import TPHForCausalLM
    torch.manual_seed(42)
    bridge, coords = _construct_bridge(load_file, torch, sys)
    bridge = bridge.to('cuda')
    with torch.inference_mode():
        output = bridge(torch.tensor([[12, 1, 10, 2, 10, 3, 11]], device='cuda'),
                        coords[:7].unsqueeze(0).to('cuda'))
    report = {'bridge': {'shape': list(output.shape), 'width': output.shape[-1],
                         'finite': bool(torch.isfinite(output).all()), 'dtype': str(output.dtype)}}
    print('BRIDGE_SHAPE ' + json.dumps(report['bridge']), flush=True)
    del output, bridge
    torch.cuda.empty_cache()
    path = sorted(Path('/weights/tph/PTH_Models').glob('tph_model_k8s_*.pth'))[0]
    obj = torch.load(path, map_location='cpu', weights_only=True)
    state = obj.get('model_state_dict', obj.get('state_dict', obj))
    state = {k: v for k, v in state.items() if isinstance(v, torch.Tensor)}
    vocab, hidden = state['token_embedding.weight'].shape
    layers = {int(k.split('.')[1]) for k in state if k.startswith('folder_layers.')}
    speech = sorted({int(k.split('.')[1]) for k in state if '.speech_module.' in k})
    model = TPHForCausalLM(TPHConfig(
        vocab_size=vocab, hidden_dim=hidden, num_folder_layers=len(layers),
        max_position_embeddings=state['position_embedding'].shape[0],
        speech_enabled=bool(speech), speech_layers=speech, tie_word_embeddings=False))
    expected = model.state_dict()
    missing = sorted(set(expected) - set(state))
    if set(missing) - {'temporal_weights'}:
        raise ValueError(f'active TPH parameters missing: {missing}')
    model.load_state_dict({k: v for k, v in state.items() if k in expected}, strict=False)
    model = model.eval().to('cuda')
    with torch.inference_mode():
        output = model(torch.zeros((1, 8), dtype=torch.long, device='cuda'),
                       return_speech=True).logits
    report['tph'] = {'checkpoint': str(path), 'shape': list(output.shape),
                     'width': output.shape[-1], 'finite': bool(torch.isfinite(output).all()),
                     'input_vocab': vocab, 'missing': missing, 'dtype': str(output.dtype)}
    print('TPH_SHAPE ' + json.dumps(report['tph']), flush=True)
    return report


@app.local_entrypoint()
def main():
    directory = ROOT / 'runs' / 'output_shapes' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    directory.mkdir(parents=True, exist_ok=False)
    (directory / 'launcher.py').write_bytes(Path(__file__).read_bytes())
    (directory / 'bridge_helper_source.py').write_bytes((ROOT / 'modal_symbiotic_loop.py').read_bytes())
    print('RUN_DIRECTORY=' + str(directory), flush=True)
    report = measure.remote()
    (directory / 'result.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report), flush=True)
