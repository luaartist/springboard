"""Direct real-checkpoint binding/forward attempt; no replacement weights."""
import json
from pathlib import Path
import modal

ROOT = Path('/home/ai-conceptions/workspace/springboard')
app = modal.App('springboard-epoch2-direct-forward')
image = modal.Image.debian_slim(python_version='3.11').pip_install('torch==2.4.1')
volumes = {
    '/weights/epoch2': modal.Volume.from_name('Epoch_2', create_if_missing=False),
    '/weights/assembled': modal.Volume.from_name('156_epoch2', create_if_missing=False),
}


@app.function(image=image, volumes=volumes, gpu='L40S', cpu=4,
              memory=16384, timeout=600, retries=0, max_containers=1)
def direct_forward():
    import sys
    import time
    import traceback
    import torch

    sys.dont_write_bytecode = True
    sys.path.insert(0, '/weights/assembled')
    result = {'status': 'FAILED', 'forward_executed': False,
              'artifact': '/weights/epoch2/quantum_epoch_2.pt',
              'architecture': '/weights/assembled/hybrid_model.py',
              'stage': 'import', 'torch_version': str(torch.__version__)}
    started = time.monotonic()
    try:
        from hybrid_model import TPHBitNetHybrid
        result['stage'] = 'checkpoint_load'
        checkpoint = torch.load(result['artifact'], map_location='cpu', weights_only=True)
        state = checkpoint['model_state_dict']
        result['state_shapes'] = {k: list(v.shape) for k, v in state.items()}
        result['state_dict_entries'] = len(state)
        print('CHECKPOINT_LOADED entries=' + str(len(state)), flush=True)
        result['stage'] = 'architecture_construction'
        # Source defaults are the candidate under test, not asserted compatibility.
        with torch.device('meta'):
            model = TPHBitNetHybrid()
        result['stage'] = 'strict_weight_binding'
        model.load_state_dict(state, strict=True, assign=True)
        model.eval().to('cuda')
        result['stage'] = 'full_depth_forward'
        ids = torch.tensor([[0, 1, 42, 729]], device='cuda')
        with torch.inference_mode():
            output = model(ids, tap_layer=None)
        torch.cuda.synchronize()
        finite = bool(torch.isfinite(output).all().item())
        result.update(forward_executed=True, output_shape=list(output.shape),
                      finite=finite, status='PASS' if finite else 'NONFINITE_OUTPUT')
    except Exception as exc:
        result.update(error=str(exc), traceback=traceback.format_exc())
        print(result['traceback'], flush=True)
    result['elapsed_s'] = time.monotonic() - started
    result['gpu'] = torch.cuda.get_device_name(0)
    result['peak_gpu_bytes'] = torch.cuda.max_memory_allocated()
    print('RESULT_JSON=' + json.dumps(result), flush=True)
    return result


@app.local_entrypoint()
def main():
    from datetime import datetime, timezone
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    directory = ROOT / 'runs' / 'epoch2_direct_forward' / stamp
    directory.mkdir(parents=True, exist_ok=False)
    (directory / 'launcher.py').write_bytes(Path(__file__).read_bytes())
    print('RUN_DIRECTORY=' + str(directory), flush=True)
    result = direct_forward.remote()
    (directory / 'result.json').write_text(json.dumps(result, indent=2))
    (directory / 'traceback.txt').write_text(result.get('traceback', 'No exception.\n'))
    print('SAVED_RESULT=' + str(directory / 'result.json'), flush=True)
    if result['status'] != 'PASS':
        raise SystemExit(1)
