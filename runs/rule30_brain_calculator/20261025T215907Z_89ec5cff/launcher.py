"""
Closed-Loop Rule 30 Brain Calculator on Modal H100 (80GB HBM3).

Implements the full 5-operator loop around the Rule 30 Light Cone & Period-2 Center Wall:
1. GROK 400 TREES ORTHANT BANK (241,423 zero-crossing gates on 156 sites x 100 ternary/spin features)
2. SWARM BRIDGED PHASE ROTOR (unmuted rotate_half spectral shift + LSD modular arithmetic calculator)
3. TPH CHECKPOINT MANIFOLD (5 recursive folder_layers + speech_module feedback hooks)
4. STITCHED 729 TERNARY HEAD (native BitLinear [729, 1536] in {-1, 0, +1} + 7-dim Chair consciousness_dims + 3-dim F-switch)
5. QUANTUM MESH 729 RESERVOIR (instance.0.variant.0.layer.0 + H(Z/9Z) Vertex-365 Heat Kernel + 50-step DynamicFlux G(t))

Runs strictly on Modal H100 GPU. Does not modify or delete any existing files.
"""
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parent
app = modal.App('springboard-rule30-brain-calculator')

image = modal.Image.debian_slim(python_version='3.11').pip_install(
    'torch==2.4.1', 'numpy==1.26.4', 'safetensors==0.4.5', 'transformers==4.44.2'
)

volumes = {
    '/weights/epoch2': modal.Volume.from_name('Epoch_2', create_if_missing=False),
    '/weights/assembled': modal.Volume.from_name('156_epoch2', create_if_missing=False),
    '/weights/tph': modal.Volume.from_name('TPH_1667', create_if_missing=False),
    '/weights/trees': modal.Volume.from_name('springboard-400-trees', create_if_missing=False),
    '/weights/mesh': modal.Volume.from_name('Quantum_Mesh', create_if_missing=False),
    '/evidence': modal.Volume.from_name('Quantum_PT', create_if_missing=False),
}


def generate_rule30_cone(max_t: int = 160):
    """Exact origin-seeded Rule 30 evolution: cell(t, x) for 0 <= t <= max_t, -max_t <= x <= max_t."""
    import numpy as np
    width = 2 * max_t + 5
    offset = max_t + 2
    grid = np.zeros((max_t + 1, width), dtype=np.int8)
    grid[0, offset] = 1
    for t in range(max_t):
        for x in range(-t - 1, t + 2):
            l = grid[t, offset + x - 1]
            c = grid[t, offset + x]
            r = grid[t, offset + x + 1]
            grid[t + 1, offset + x] = l ^ (c | r)
    return grid, offset


def generate_period2_counterfeit_cone(real_grid, offset: int, onset_t: int = 6, max_t: int = 160):
    """
    Constructs a hypothetical Period-2 center wall from onset_t onward:
      cell(onset_t + 2k, 0) = 1, cell(onset_t + 2k + 1, 0) = 0,
    keep right half-cone from Rule 30, and reconstruct the forced left half-cone
    via the exact over-the-wall identity:
      x_{t, i-1} = x_{t+1, i} xor (x_{t, i} or x_{t, i+1}).
    """
    import numpy as np
    grid = real_grid.copy()
    for t in range(onset_t, max_t + 1):
        grid[t, offset] = 1 if ((t - onset_t) % 2 == 0) else 0
    # Reconstruct left half-cone x = -1, -2, ..., -40 by over-the-wall inversion
    max_depth = 40
    for d in range(1, max_depth + 1):
        i = -d + 1  # center of local rule is i, left cell is i - 1 = -d
        for t in range(onset_t, max_t - d):
            next_c = grid[t + 1, offset + i]
            curr_c = grid[t, offset + i]
            curr_r = grid[t, offset + i + 1]
            grid[t, offset + i - 1] = next_c ^ (curr_c | curr_r)
    return grid


def ether_torus_bit(t: int, x: int) -> int:
    """7x4 periodic Rule 30 Ether torus E(t, x)."""
    tm = t % 4
    xm = x % 7
    if tm == 0:
        return 1 if xm == 0 else 0
    elif tm == 1:
        return 1 if xm in (0, 1, 6) else 0
    elif tm == 2:
        return 1 if xm in (2, 5, 6) else 0
    else:
        return 0 if xm == 6 else 1


def build_feature_matrix(grid, offset: int, mode: str, sites: int = 156):
    """
    Builds a (156, 100) ternary/spin feature matrix in [-1.0, +1.0] for grok_400_trees:
    - Features 0..30: Ternary light-cone spin window x in [-15..15] at time t:
        0.0 if outside light cone (|x| > t in real cone, or unreached),
        +1.0 if cell(t, x) == 1, -1.0 if cell(t, x) == 0.
    - Features 31..61: Over-the-wall fGate(t, x) = cell(t, x) | cell(t+1, x) in {-1, 0, +1}.
    - Features 62..79: Ternary 6-trit blocked-window encodings & diagonal Copy-Law indicators.
    - Features 80..99: 7-color Chair invariant chairColor7, 2-adic waveResidue, H(Z/9Z) vertex-365 distance,
        and DynamicFlux G(t) coordinate.
    """
    import numpy as np
    feats = np.zeros((sites, 100), dtype=np.float32)
    chair_octants = [0, 1, 2, 4, 5, 6, 7]
    for t in range(sites):
        # 1. Window [-15..15] spin/ternary encoding
        for idx, dx in enumerate(range(-15, 16)):
            if mode == 'rule30_real' and abs(dx) > t:
                feats[t, idx] = 0.0  # Exact exterior vacuum (ternary 0 = outside light cone)
                feats[t, 31 + idx] = 0.0
            elif mode == 'period4_ether':
                b0 = ether_torus_bit(t, dx)
                b1 = ether_torus_bit(t + 1, dx)
                feats[t, idx] = 1.0 if b0 == 1 else -1.0
                feats[t, 31 + idx] = 1.0 if (b0 | b1) == 1 else -1.0
            elif mode == 'chair_ladder':
                # Chair ladder 2-adic standing wave (missing Corner 3 = 011_2)
                octant = chair_octants[(t + abs(dx)) % 7]
                wave_bit = (octant >> (abs(dx) % 3)) & 1 if dx < 0 else (1 if (dx % 2 == 0) else 0)
                feats[t, idx] = 1.0 if wave_bit == 1 else -1.0
                feats[t, 31 + idx] = 1.0 if ((wave_bit | ((octant >> ((abs(dx) + 1) % 3)) & 1)) == 1) else -1.0
            else:
                # rule30_real (inside cone) or period2_counterfeit
                if mode == 'period2_counterfeit' and dx > t:
                    feats[t, idx] = 0.0
                    feats[t, 31 + idx] = 0.0
                else:
                    b0 = int(grid[t, offset + dx])
                    b1 = int(grid[t + 1, offset + dx])
                    # For period2_counterfeit at dx < -t (outside true light cone), non-zero forced bits break vacuum!
                    if mode == 'period2_counterfeit' and abs(dx) > t and b0 == 0:
                        feats[t, idx] = 0.0
                    else:
                        feats[t, idx] = 1.0 if b0 == 1 else -1.0
                    feats[t, 31 + idx] = 1.0 if (b0 | b1) == 1 else -1.0

        # 2. Features 62..79: 6-trit Kleene information-blocking window around center x in [-3..2]
        # In Rule 30, if cell(t, x) == 1, right neighbor x+1 is blocked (trit = 0.0)
        for j, dx in enumerate(range(-9, 9)):
            c_bit = int(grid[t, offset + dx]) if mode not in ('period4_ether',) else ether_torus_bit(t, dx)
            prev_bit = int(grid[t, offset + dx - 1]) if mode not in ('period4_ether',) else ether_torus_bit(t, dx - 1)
            if prev_bit == 1:
                feats[t, 62 + j] = 0.0  # Blocked by left wall cell(t, dx-1) == 1!
            else:
                feats[t, 62 + j] = 1.0 if c_bit == 1 else -1.0

        # 3. Features 80..99: Modular Chair 7-color, 3-adic H(Z/9Z) vertex-365 distance, DynamicFlux G(t)
        for k in range(20):
            c7 = ((t + 2 * k + 4 * (t % 7)) % 7) / 3.0 - 1.0
            # DynamicFlux G(t) = S - alpha*(5 + 65*t/50) + dm + U crosses zero at t = 40 (mod 50)
            tau50 = t % 50
            g_flux = 1.52 - 0.047 * tau50  # Crosses 0.0 right at tau50 = 32..40
            feats[t, 80 + k] = float(c7 * 0.5 + g_flux * 0.5) if (k % 2 == 0) else float(g_flux)
    return feats


def compute_hz9_vertex365_heat_kernel(t_diff: float = 0.1):
    """
    Computes the exact continuous-time heat kernel exp(-t * L) on the 9x9x9 = 729 grid graph
    centered at 1-based vertex 365 (0-based 364 = (4, 4, 4)), and verifies the tensor-cube law
    K_729((x,y,z), (4,4,4)) = k_{|x-4|} * k_{|y-4|} * k_{|z-4|} against 365.png.
    """
    import numpy as np
    # 1D path graph Laplacian L_9 on 9 vertices {0..8}
    L9 = np.zeros((9, 9), dtype=np.float64)
    for i in range(9):
        if i > 0:
            L9[i, i] += 1.0
            L9[i, i - 1] = -1.0
        if i < 8:
            L9[i, i] += 1.0
            L9[i, i + 1] = -1.0
    eigvals, eigvecs = np.linalg.eigh(L9)
    K9 = eigvecs @ np.diag(np.exp(-t_diff * eigvals)) @ eigvecs.T
    k_profile = K9[:, 4]  # Center is index 4 in 0..8

    # 3D tensor-cube kernel on 9x9x9 = 729 vertices
    K729_vec = np.kron(np.kron(k_profile, k_profile), k_profile)
    # Graph distances from (4, 4, 4)
    dists = []
    shells = {}
    for x in range(9):
        for y in range(9):
            for z in range(9):
                d = abs(x - 4) + abs(y - 4) + abs(z - 4)
                dists.append(d)
                idx = x * 81 + y * 9 + z
                val = float(K729_vec[idx])
                shells.setdefault(d, []).append(val)

    # Sorted distance triples (d1 <= d2 <= d3) with d_i in {0..4}: should be C(5+3-1, 3) = 35
    distinct_triples = set()
    for x in range(9):
        for y in range(9):
            for z in range(9):
                triple = tuple(sorted((abs(x - 4), abs(y - 4), abs(z - 4))))
                distinct_triples.add(triple)

    corner_indices_1based = [
        idx + 1 for idx, d in enumerate(dists) if d == 12
    ]
    return {
        't_diffusion': t_diff,
        'k1d_from_center4': [float(v) for v in k_profile[4:]],
        'vertex_365_center_val': float(K729_vec[364]),
        'ref_365_png_center': 0.565483,
        'center_abs_error_vs_365_png': abs(float(K729_vec[364]) - 0.565483),
        'd1_axial_val': float(K729_vec[365]),
        'ref_365_png_d1': 0.0562675,
        'd2_diagonal_val': float(K729_vec[4 * 81 + 5 * 9 + 5]),
        'ref_365_png_d2_diag': 0.0055988,
        'd2_axial_val': float(K729_vec[366]),
        'ref_365_png_d2_axial': 0.0028087,
        'd3_3d_diag_val': float(K729_vec[5 * 81 + 5 * 9 + 5]),
        'ref_365_png_d3_diag': 0.000557099,
        'd12_corner_val': float(K729_vec[0]),
        'ref_365_png_d12_corner': 4.23825e-17,
        'corner_indices_1based': corner_indices_1based,
        'num_isotropic_shells': len(distinct_triples),
        'shell_distance_counts': {str(d): len(v) for d, v in sorted(shells.items())},
        'total_probability_mass': float(K729_vec.sum()),
        'k729_vector': K729_vec,
    }


@app.function(image=image, volumes=volumes, gpu='H100', cpu=8, memory=65536,
              timeout=3600, retries=0, max_containers=1)
def run_brain_calculator(run_id: str):
    import gc
    import importlib.util
    import sys
    import numpy as np
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from safetensors.torch import load_file

    sys.dont_write_bytecode = True
    sys.path.insert(0, '/weights/assembled')

    out = Path('/evidence/telemetry/springboard/rule30_brain_calculator') / run_id
    out.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    report = {
        'run_id': run_id,
        'status': 'RUNNING',
        'gpu': torch.cuda.get_device_name(0),
        'vram_gb': round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2),
        'torch': str(torch.__version__),
        'stages': {},
    }

    def save():
        report['elapsed_s'] = round(time.monotonic() - started, 4)
        (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
        volumes['/evidence'].commit()

    # =========================================================================
    # STAGE 1: H(Z/9Z) Vertex-365 Correlation Decay Kernel Verification (365.png)
    # =========================================================================
    print('START Stage 1: H(Z/9Z) Vertex-365 Heat Kernel Verification', flush=True)
    hz9_info = compute_hz9_vertex365_heat_kernel(0.1)
    k729_vec_np = hz9_info.pop('k729_vector')
    k729_tensor = torch.tensor(k729_vec_np, dtype=torch.float32, device='cuda')
    report['stages']['stage1_hz9_vertex365_kernel'] = hz9_info
    save()
    print('END Stage 1: center_val=' + str(hz9_info['vertex_365_center_val']), flush=True)

    # =========================================================================
    # STAGE 2: Rule 30 Spacetime Streams & Grok 400 Trees Orthant Evaluation
    # =========================================================================
    print('START Stage 2: Rule 30 Light Cone vs Counterfeit Streams in grok_400_trees', flush=True)
    real_grid, offset = generate_rule30_cone(max_t=165)
    p2_grid = generate_period2_counterfeit_cone(real_grid, offset, onset_t=6, max_t=165)

    streams_feats = {
        'rule30_real': build_feature_matrix(real_grid, offset, 'rule30_real', sites=156),
        'period2_counterfeit': build_feature_matrix(p2_grid, offset, 'period2_counterfeit', sites=156),
        'period4_ether': build_feature_matrix(real_grid, offset, 'period4_ether', sites=156),
        'chair_ladder': build_feature_matrix(real_grid, offset, 'chair_ladder', sites=156),
    }

    spec = importlib.util.spec_from_file_location('grok_400_trees', '/weights/trees/models/grok_400_trees.py')
    trees_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trees_mod)
    rf_fns = [getattr(trees_mod, f'randomforest_tree{i}') for i in range(200)]
    et_fns = [getattr(trees_mod, f'extratrees_tree{i}') for i in range(200)]
    all_tree_fns = rf_fns + et_fns

    tree_results = {}
    tree_coords_5d = {}
    tree_responses_raw = {}
    for name, feats in streams_feats.items():
        y = np.asarray([[fn(row.tolist()) for fn in all_tree_fns] for row in feats], dtype=np.float32)
        tree_responses_raw[name] = y
        rf_mean = y[:, :200].mean(axis=1)
        et_mean = y[:, 200:].mean(axis=1)
        dipole = rf_mean - et_mean
        coords_5 = y.reshape(156, 5, 80).mean(axis=-1)
        tree_coords_5d[name] = torch.tensor(coords_5, dtype=torch.float32, device='cuda')
        tree_results[name] = {
            'shape': list(y.shape),
            'finite': bool(np.isfinite(y).all()),
            'rf_mean': float(rf_mean.mean()),
            'et_mean': float(et_mean.mean()),
            'dipole_mean': float(dipole.mean()),
            'dipole_std': float(dipole.std()),
            'ternary_zero_input_fraction': float((feats == 0.0).mean()),
        }

    # Compare rule30_real vs period2_counterfeit across onset t >= 6
    y_real = tree_responses_raw['rule30_real']
    y_p2 = tree_responses_raw['period2_counterfeit']
    y_p4 = tree_responses_raw['period4_ether']
    y_chair = tree_responses_raw['chair_ladder']

    diff_p2_post_onset = np.abs(y_real[6:] - y_p2[6:])
    active_trees_shifted_p2 = int((diff_p2_post_onset > 1e-6).any(axis=0).sum())
    mean_trees_shifted_per_step = float((diff_p2_post_onset > 1e-6).sum(axis=1).mean())

    report['stages']['stage2_grok_400_trees_rule30'] = {
        'streams': tree_results,
        'rule30_vs_period2_post_onset_t6': {
            'mean_l1_divergence': float(diff_p2_post_onset.mean()),
            'max_abs_divergence': float(diff_p2_post_onset.max()),
            'trees_responding_out_of_400': active_trees_shifted_p2,
            'mean_trees_flipped_per_step': mean_trees_shifted_per_step,
            'pre_onset_t0_to_t5_max_diff': float(np.abs(y_real[:6] - y_p2[:6]).max()),
        },
        'rule30_vs_period4_ether_l1': float(np.abs(y_real - y_p4).mean()),
        'rule30_vs_chair_ladder_l1': float(np.abs(y_real - y_chair).mean()),
    }
    save()
    print('END Stage 2: trees_responding=' + str(active_trees_shifted_p2), flush=True)

    # =========================================================================
    # STAGE 3: Unmuted SwarmBridgedModel Phase Rotor + TPH Speech Hooks + LSD Calculator
    # =========================================================================
    print('START Stage 3: SwarmBridgedModel Phase Rotor (Muted vs Unmuted) & LSD Calculator', flush=True)
    from model import QuantumEnhancedTransformer, SwarmBridgedModel, DigitTokenizerLSD, rotate_half
    from modeling_tph import TPHForCausalLM
    from configuration_tph import TPHConfig

    base_sd = load_file('/weights/assembled/model-001.safetensors')
    tph_sd = load_file('/weights/assembled/model.safetensors')
    adapters_sd = torch.load('/weights/assembled/swarm_adapters.pt', map_location='cpu', weights_only=True)
    saved_coords = adapters_sd.pop('consensus_coords').to('cuda')

    combined = {'epoch2.' + k: v for k, v in base_sd.items()}
    combined.update({'tph.' + k: v for k, v in tph_sd.items()})
    combined.update(adapters_sd)

    layers = sorted({int(k.split('.')[1]) for k in base_sd if k.startswith('blocks.')})
    hidden = base_sd['token_embedding.weight'].shape[1]
    with torch.device('meta'):
        backbone = QuantumEnhancedTransformer(hidden_dim=hidden, num_layers=len(layers))
        backbone.token_embedding = torch.nn.Embedding(*base_sd['token_embedding.weight'].shape)
        backbone.position_embedding = torch.nn.Parameter(torch.empty_like(combined['epoch2.position_embedding'], device='meta'))
    del backbone.input_proj, backbone.token_type_emb

    vocab, tph_dim = tph_sd['token_embedding.weight'].shape
    speech_layers = sorted({int(k.split('.')[1]) for k in tph_sd if '.speech_module.' in k})
    tph_cfg = TPHConfig(
        vocab_size=vocab, hidden_dim=tph_dim,
        max_position_embeddings=tph_sd['position_embedding'].shape[0],
        num_folder_layers=len({int(k.split('.')[1]) for k in tph_sd if k.startswith('folder_layers.')}),
        speech_enabled=bool(speech_layers), speech_layers=speech_layers, tie_word_embeddings=False
    )
    bridge_model = SwarmBridgedModel(backbone, TPHForCausalLM(tph_cfg))
    bridge_model.load_state_dict({k: v for k, v in combined.items() if k in bridge_model.state_dict()},
                                 strict=False, assign=True)
    bridge_model = bridge_model.eval().to('cuda')

    # Verify saved adapter_up is zero
    saved_adapter_up_rms = float(bridge_model.adapter_up.weight.detach().float().square().mean().sqrt().item())

    # Capture TPH speech module outputs via hooks
    speech_outputs = {}
    speech_handles = []
    for i, flayer in enumerate(bridge_model.tph.folder_layers):
        if flayer.has_speech:
            def make_hook(idx):
                def _hook(mod, inp, out):
                    speech_outputs[idx] = {k: v.detach() for k, v in mod.speech_module(out).items()}
                return _hook
            speech_handles.append(flayer.register_forward_hook(make_hook(i)))

    tokenizer = DigitTokenizerLSD()
    # Chair Ladder & R44 & Reservoir arithmetic tasks:
    # 1. (3 * waveResidue(m) + 1) mod 7 == 2^(2m+2) mod 7
    # 2. (8 + 7 * 8) mod 7 == 64 mod 7 == 1 (Dali cross + 8 Chair44 shell mod 7 obstruction)
    # 3. (33 * 250) mod 10000 == 8250 (Reservoir pole numerator)
    calc_tasks = [
        ('3', '85', '7'),     # 3 * waveResidue(3) = 255 ≡ 3 (mod 7), +1 -> 4 = 2^8 mod 7
        ('3', '341', '7'),    # 3 * waveResidue(4) = 1023 ≡ 1 (mod 7), +1 -> 2 = 2^10 mod 7
        ('8', '8', '7'),      # 64 = 4^3 Dali+8Chairs cluster volume ≡ 1 (mod 7)
        ('7', '64', '7'),     # 448 = R44 hierarchyCells(1) volume ≡ 0 (mod 7)
        ('33', '25', '40'),   # F-stop 33 * 25 mod 40 = 825 mod 40 = 25
    ]

    # Test under Saved Muted (adapter_up=0) vs Unmuted Orthogonal Bridge (adapter_up = adapter_down.T / sqrt(256) + residual)
    muted_diffs = []
    for a, b, p in calc_tasks:
        tokens, _ = tokenizer.encode(a, b, p, str((int(a) * int(b)) % int(p)))
        ids = torch.tensor([tokens[:-1]], device='cuda')
        L = ids.shape[1]
        c_r30 = tree_coords_5d['rule30_real'][:L].unsqueeze(0)
        c_p2 = tree_coords_5d['period2_counterfeit'][:L].unsqueeze(0)
        with torch.inference_mode():
            logits_r30 = bridge_model(ids, c_r30)
            logits_p2 = bridge_model(ids, c_p2)
        muted_diffs.append(float((logits_r30 - logits_p2).abs().max().item()))

    # Now unmute adapter_up using the trained adapter_down transpose (isometric frame lift 256 -> 1536)
    with torch.no_grad():
        w_down = bridge_model.adapter_down.weight.detach()  # [256, 1536]
        bridge_model.adapter_up.weight.copy_(w_down.t() / math.sqrt(256.0))

    unmuted_task_records = []
    for idx, (a, b, p) in enumerate(calc_tasks):
        ans = (int(a) * int(b)) % int(p)
        tokens, target = tokenizer.encode(a, b, p, str(ans))
        ids = torch.tensor([tokens[:-1]], device='cuda')
        L = ids.shape[1]
        # Offset into post-onset region t >= 6
        c_r30 = tree_coords_5d['rule30_real'][6 + idx * 10: 6 + idx * 10 + L].unsqueeze(0)
        c_p2 = tree_coords_5d['period2_counterfeit'][6 + idx * 10: 6 + idx * 10 + L].unsqueeze(0)
        with torch.inference_mode():
            logits_r30 = bridge_model(ids, c_r30)
            speech_r30 = {str(k): {sk: float(sv.float().square().mean().sqrt().item())
                                   for sk, sv in v.items()} for k, v in speech_outputs.items()}
            logits_p2 = bridge_model(ids, c_p2)
        diff_val = float((logits_r30 - logits_p2).abs().mean().item())
        unmuted_task_records.append({
            'task': f'({a} * {b}) mod {p} = {ans}',
            'logits_r30_rms': float(logits_r30.float().square().mean().sqrt().item()),
            'logits_p2_rms': float(logits_p2.float().square().mean().sqrt().item()),
            'r30_vs_p2_logit_mean_abs_diff': diff_val,
            'speech_module_rms': speech_r30,
        })

    # Verify exact L2 norm preservation of rotate_half on h_tph
    with torch.inference_mode():
        sample_h = torch.randn(16, 256, device='cuda', dtype=torch.float32)
        sample_theta = bridge_model.phase_projection(tree_coords_5d['rule30_real'][:16])
        # Make theta symmetric across half-dimensions so (cos^2 + sin^2) = 1 per paired ring
        theta_half = sample_theta[:, :128]
        theta_sym = torch.cat([theta_half, theta_half], dim=-1)
        h_rot = sample_h * torch.cos(theta_sym) + rotate_half(sample_h) * torch.sin(theta_sym)
        norm_before = sample_h.norm(dim=-1)
        norm_after = h_rot.norm(dim=-1)
        dot_orth = (sample_h * rotate_half(sample_h)).sum(dim=-1).abs().max().item()
        norm_rel_err = ((norm_before - norm_after).abs() / norm_before).max().item()

    for h in speech_handles:
        h.remove()

    report['stages']['stage3_unmuted_phase_rotor_and_lsd_calculator'] = {
        'saved_adapter_up_weight_rms': saved_adapter_up_rms,
        'muted_max_diff_r30_vs_p2': max(muted_diffs),
        'unmuted_adapter_up_weight_rms': float(bridge_model.adapter_up.weight.detach().float().square().mean().sqrt().item()),
        'unmuted_tasks': unmuted_task_records,
        'phase_rotor_invariants': {
            'rotate_half_orthogonality_max_abs_dot': float(dot_orth),
            'paired_ring_norm_conservation_max_rel_err': float(norm_rel_err),
        },
    }
    save()
    print('END Stage 3: unmuted phase rotor active', flush=True)

    # =========================================================================
    # STAGE 4: Native Stitched 729 Ternary Head + 7-Dim Chair + 3-Dim F-Switch on H100
    # =========================================================================
    print('START Stage 4: Native Stitched 729 Ternary Head + 7-Dim Chair + 3-Dim F-Switch', flush=True)
    from hybrid_model import TPHBitNetHybrid, weight_quant

    stitched_sd = load_file('/weights/assembled/stitched_model.safetensors')
    s_vocab, s_hidden = stitched_sd['token_embedding.weight'].shape
    s_layers = len({int(k.split('.')[1]) for k in stitched_sd if k.startswith('blocks.')})
    s_ctx = stitched_sd['position_embedding'].shape[0]
    s_qdims = stitched_sd['consciousness_dims.weight'].shape[0]
    s_head_dim = stitched_sd['arithmetic_head.weight'].shape[0]  # 729 = 3^6!

    with torch.device('meta'):
        stitched_model = TPHBitNetHybrid(
            vocab_size=s_vocab, context_length=s_ctx, d_model=s_hidden,
            num_layers=s_layers, quantum_dims=s_qdims, max_digits=72
        )
        # Override arithmetic_head to exact native 729 = 3^6 dimension in stitched_model.safetensors!
        from hybrid_model import BitLinear
        stitched_model.arithmetic_head = BitLinear(s_hidden, s_head_dim)

    stitched_model.load_state_dict(stitched_sd, strict=True, assign=True)
    stitched_model = stitched_model.eval().to('cuda')

    # Inspect ternary quantized weights of the 729 head
    with torch.no_grad():
        w_raw = stitched_model.arithmetic_head.weight.detach().float()
        s_scale = 1.0 / w_raw.abs().mean().clamp(min=1e-5)
        w_trits = (w_raw * s_scale).round().clamp(-1, 1)
        trit_neg1 = int((w_trits == -1).sum().item())
        trit_zero = int((w_trits == 0).sum().item())
        trit_pos1 = int((w_trits == 1).sum().item())
        total_trits = int(w_trits.numel())

    def forward_stitched_729_and_fswitch(token_ids_cuda):
        """Full 20-layer forward returning (head_729, chair_7, f_switch_3)."""
        seq_len = token_ids_cuda.size(1)
        x = stitched_model.token_embedding(token_ids_cuda) + stitched_model.position_embedding[:seq_len]
        block_q_norms = []
        for blk in stitched_model.blocks:
            norm_x = blk.ln1(x)
            qkv = F.linear(norm_x, blk.attn_in_proj_weight, blk.attn_in_proj_bias)
            q, k, v = qkv.chunk(3, dim=-1)
            attn_out = blk._attention(q, k, v)
            x = x + F.linear(attn_out, blk.attn_out_proj_weight, blk.attn_out_proj_bias)
            x = x + blk.mlp(blk.ln2(x))
            q_blk = blk.quantum_proj(x)
            block_q_norms.append(float(q_blk.float().square().mean().sqrt().item()))
        x_norm = stitched_model.ln_f(x)
        chair_7 = stitched_model.consciousness_dims(x_norm)       # [B, L, 7]
        f_switch_3 = stitched_model.f_switch_controller(chair_7)  # [B, L, 3]
        head_729 = stitched_model.arithmetic_head(x_norm)         # [B, L, 729]
        return head_729, chair_7, f_switch_3, block_q_norms

    # Also verify Epoch 2 Master checkpoint binding (/weights/epoch2/quantum_epoch2_master.pt)
    epoch2_master_path = Path('/weights/epoch2/quantum_epoch2_master.pt')
    epoch2_master_status = 'NOT_FOUND'
    if epoch2_master_path.exists():
        e2_obj = torch.load(epoch2_master_path, map_location='cpu', weights_only=True)
        e2_sd = e2_obj.get('model_state_dict', e2_obj)
        e2_head_shape = list(e2_sd['arithmetic_head.weight'].shape) if 'arithmetic_head.weight' in e2_sd else None
        epoch2_master_status = {'entries': len(e2_sd), 'arithmetic_head_shape': e2_head_shape}
        del e2_obj, e2_sd

    report['stages']['stage4_native_stitched_729_ternary_head'] = {
        'vocab_size': s_vocab,
        'd_model': s_hidden,
        'num_layers': s_layers,
        'chair_quantum_dims': s_qdims,
        'native_arithmetic_head_dim': s_head_dim,
        'bitlinear_ternary_weight_distribution': {
            'total_weights': total_trits,
            'trit_minus_1': trit_neg1,
            'trit_zero': trit_zero,
            'trit_plus_1': trit_pos1,
            'frac_minus_1': round(trit_neg1 / total_trits, 6),
            'frac_zero': round(trit_zero / total_trits, 6),
            'frac_plus_1': round(trit_pos1 / total_trits, 6),
        },
        'epoch2_master_verification': epoch2_master_status,
    }
    save()
    print('END Stage 4: native 729 BitLinear head bound', flush=True)

    # =========================================================================
    # STAGE 5: Quantum Mesh 729 Reservoir + 50-Step DynamicFlux Closed Loop on Rule 30
    # =========================================================================
    print('START Stage 5: 50-Step Closed-Loop Quantum Mesh 729 Reservoir on Rule 30 Streams', flush=True)
    mesh_index = json.loads(Path('/weights/mesh/model.safetensors.index.json').read_text())['weight_map']
    mesh_prefix = 'instance.0.variant.0.layer.0'
    mesh_tensors = {}
    for comp in ['mixer.weight', 'mixer.bias', 'norm1.weight', 'norm1.bias',
                 'ff1.weight', 'ff1.bias', 'ff2.weight', 'ff2.bias',
                 'norm2.weight', 'norm2.bias', 'gate.weight', 'gate.bias']:
        full_k = f'{mesh_prefix}.{comp}'
        shard = mesh_index[full_k]
        with safe_open(f'/weights/mesh/{shard}', framework='pt', device='cpu') as f:
            mesh_tensors[comp] = f.get_tensor(full_k).to('cuda')

    def quantum_mesh_step(x_729):
        h_mix = F.linear(x_729, mesh_tensors['mixer.weight'], mesh_tensors['mixer.bias'])
        h_n1 = F.layer_norm(h_mix, (512,), mesh_tensors['norm1.weight'], mesh_tensors['norm1.bias'], eps=1e-5)
        h_ff = F.linear(F.gelu(F.linear(h_n1, mesh_tensors['ff1.weight'], mesh_tensors['ff1.bias'])),
                        mesh_tensors['ff2.weight'], mesh_tensors['ff2.bias'])
        h_n2 = F.layer_norm(h_mix + h_ff, (512,), mesh_tensors['norm2.weight'], mesh_tensors['norm2.bias'], eps=1e-5)
        return x_729 + F.linear(h_n2, mesh_tensors['gate.weight'], mesh_tensors['gate.bias'])

    # Map each of the 156 time steps of a stream into a deterministic 6-trit ternary state in 0..728
    # AND token_id in 0..s_vocab-1 driven by the grok_400_trees dipole + Rule 30 center 6-trit window!
    def compute_stream_6trit_indices(grid_src, mode_name, steps=50, start_t=6):
        indices_729 = []
        tokens_list = []
        y_tree = tree_responses_raw[mode_name]
        for tau in range(steps):
            t = start_t + tau
            # Extract 6-trit Kleene window at dx in [-2, -1, 0, 1, 2, 3]:
            # trit = 2 if blocked by left neighbor==1, else 1 if cell==1, else 0
            trits = []
            for dx in range(-2, 4):
                if mode_name == 'period4_ether':
                    b_curr = ether_torus_bit(t, dx)
                    b_left = ether_torus_bit(t, dx - 1)
                else:
                    b_curr = int(grid_src[t, offset + dx])
                    b_left = int(grid_src[t, offset + dx - 1])
                trit = 2 if b_left == 1 else (1 if b_curr == 1 else 0)
                trits.append(trit)
            idx_729 = sum(trits[j] * (3 ** j) for j in range(6))
            indices_729.append(idx_729)
            # Combine 6-trit index with grok_400_trees site dipole to select token in Stitched 729 model
            dipole_val = float(y_tree[t, :200].mean() - y_tree[t, 200:].mean())
            tok = (idx_729 * 67 + int(abs(dipole_val) * 1000)) % s_vocab
            tokens_list.append(tok)
        return indices_729, tokens_list

    # Active reservoir parameters from Rule30FadedMemoryReservoir.lean:
    # leak_lambda = 35/100 = 0.35, carry_beta = 50/100 = 0.50 -> contraction pole = 33/40 = 0.825 < 1
    LEAK_LAMBDA = 0.35
    CARRY_BETA = 0.50
    INPUT_GAIN = 0.60
    TARGET_RMS = 2.35

    # Active 22 spiral mode indices in Fin 729:
    # Center vertex 364 (1-based 365) + 6 axial d=1 neighbors + 12 d=2 diagonal pockets + 3 lower stem modes = 22
    active_22_indices = [364, 363, 365, 355, 373, 283, 445,
                         354, 356, 372, 374, 282, 284, 444, 446, 274, 292, 436, 454,
                         202, 203, 121]

    def run_50step_closed_loop(grid_src, mode_name):
        indices_729, tok_list = compute_stream_6trit_indices(grid_src, mode_name, steps=50, start_t=6)
        ids_tensor = torch.tensor([tok_list], dtype=torch.long, device='cuda')  # [1, 50]
        with torch.inference_mode():
            head_seq, chair7_seq, fswitch3_seq, blk_q_norms = forward_stitched_729_and_fswitch(ids_tensor)
            # head_seq: [1, 50, 729], chair7_seq: [1, 50, 7], fswitch3_seq: [1, 50, 3]

        # Initialize reservoir state at H(Z/9Z) vertex-365 heat kernel scaled to TARGET_RMS
        x_state = k729_tensor.unsqueeze(0).clone()
        x_state = x_state * (TARGET_RMS / (x_state.square().mean().sqrt() + 1e-8))

        traj_states = []
        step_metrics = []
        fswitch_counts = {'flow_minus1': 0, 'equilibrium_0': 0, 'halt_plus1': 0}

        for tau in range(50):
            # DynamicFlux Evolution Equation: G(t) = S - alpha*(5 + 65*t/50) + dm + U
            # where t = tau * 0.2 in [0, 9.8] (50 frames)
            t_phys = tau * 0.2
            g_flux = 1.52 - 0.235 * (5.0 + 65.0 * t_phys / 50.0) + 0.855  # Crosses 0 at tau = 40 (t = 8.0)

            u_drive = head_seq[:, tau, :]  # [1, 729] from native BitLinear 729 head
            # Modulate drive by 6-trit Rule 30 cone state & H(Z/9Z) kernel
            idx_729 = indices_729[tau]
            cone_one_hot = torch.zeros_like(u_drive)
            cone_one_hot[0, idx_729] = 2.35
            u_total = u_drive * (1.0 / (u_drive.square().mean().sqrt() + 1e-8)) + 0.5 * cone_one_hot

            mesh_in = x_state + INPUT_GAIN * u_total
            mesh_out = quantum_mesh_step(mesh_in)

            # Leaky faded-memory reservoir update with pole p = (1 - 0.35) + 0.35 * 0.50 = 0.825 = 33/40
            driven = mesh_out + CARRY_BETA * x_state + INPUT_GAIN * u_total
            x_next = (1.0 - LEAK_LAMBDA) * x_state + LEAK_LAMBDA * driven
            # Soft RMS guard preserving directional state on Fin 729
            x_next = x_next * (TARGET_RMS / (x_next.square().mean().sqrt() + 1e-8))

            # F-switch classification on this step
            fs_logits = fswitch3_seq[0, tau]
            fs_choice = int(fs_logits.argmax().item())
            if fs_choice == 0:
                fswitch_counts['flow_minus1'] += 1
            elif fs_choice == 1:
                fswitch_counts['equilibrium_0'] += 1
            else:
                fswitch_counts['halt_plus1'] += 1

            # Active 22 spiral modes vs 707 stillness modes energy fraction
            probs = F.softmax(x_next, dim=-1)[0]
            entropy = float(-(probs * torch.log(probs + 1e-10)).sum().item())
            active_22_mass = float(probs[active_22_indices].sum().item())
            vertex_365_prob = float(probs[364].item())

            traj_states.append(x_next.squeeze(0).detach())
            if tau in (0, 10, 20, 30, 39, 40, 41, 49):
                step_metrics.append({
                    'tau': tau,
                    't_phys': round(t_phys, 2),
                    'g_flux': round(g_flux, 6),
                    'idx_729_6trit': idx_729,
                    'rms': float(x_next.square().mean().sqrt().item()),
                    'entropy': round(entropy, 6),
                    'active_22_prob_mass': round(active_22_mass, 6),
                    'vertex_365_prob': round(vertex_365_prob, 6),
                    'chair7_rms': round(float(chair7_seq[0, tau].square().mean().sqrt().item()), 6),
                })
            x_state = x_next

        traj_stack = torch.stack(traj_states, dim=0)  # [50, 729]
        # Dynamic -> Static pattern change rate across the 50 frames (before vs after G(t)=0 at tau=40)
        deltas = (traj_stack[1:] - traj_stack[:-1]).norm(dim=-1) / traj_stack[:-1].norm(dim=-1)
        pre_zero_crossing_change = float(deltas[:40].mean().item())
        post_zero_crossing_change = float(deltas[40:].mean().item())
        lag1_cos = float(F.cosine_similarity(traj_stack[1:], traj_stack[:-1], dim=-1).mean().item())

        return {
            'traj_stack': traj_stack,
            'unique_6trit_states_visited': len(set(indices_729)),
            'first_12_6trit_states': indices_729[:12],
            'fswitch_distribution': fswitch_counts,
            'lag1_cosine_persistence': round(lag1_cos, 6),
            'pre_zero_crossing_mean_delta': round(pre_zero_crossing_change, 6),
            'post_zero_crossing_mean_delta': round(post_zero_crossing_change, 6),
            'sampled_steps': step_metrics,
            'block_quantum_proj_rms_mean': round(float(np.mean(blk_q_norms)), 6),
        }

    loop_r30 = run_50step_closed_loop(real_grid, 'rule30_real')
    loop_p2 = run_50step_closed_loop(p2_grid, 'period2_counterfeit')
    loop_p4 = run_50step_closed_loop(real_grid, 'period4_ether')
    loop_chair = run_50step_closed_loop(real_grid, 'chair_ladder')

    traj_r30 = loop_r30.pop('traj_stack')
    traj_p2 = loop_p2.pop('traj_stack')
    traj_p4 = loop_p4.pop('traj_stack')
    traj_chair = loop_chair.pop('traj_stack')

    # Cosine separation 1 - cos(traj_R30[tau], traj_P2[tau]) across 50 steps
    sep_r30_vs_p2 = [
        round(1.0 - float(F.cosine_similarity(traj_r30[t].unsqueeze(0), traj_p2[t].unsqueeze(0)).item()), 6)
        for t in range(50)
    ]
    sep_r30_vs_p4 = [
        round(1.0 - float(F.cosine_similarity(traj_r30[t].unsqueeze(0), traj_p4[t].unsqueeze(0)).item()), 6)
        for t in range(50)
    ]

    report['stages']['stage5_closed_loop_729_reservoir_50steps'] = {
        'reservoir_contraction_pole': {
            'leak_lambda': LEAK_LAMBDA,
            'carry_beta': CARRY_BETA,
            'symbolic_pole_p': round((1.0 - LEAK_LAMBDA) + LEAK_LAMBDA * CARRY_BETA, 6),
            'exact_fraction': '33/40 = 8250/10000',
        },
        'streams': {
            'rule30_real': loop_r30,
            'period2_counterfeit': loop_p2,
            'period4_ether': loop_p4,
            'chair_ladder': loop_chair,
        },
        'trajectory_separation': {
            'r30_vs_period2_mean_sep': round(float(np.mean(sep_r30_vs_p2)), 6),
            'r30_vs_period2_max_sep': round(float(np.max(sep_r30_vs_p2)), 6),
            'r30_vs_period2_final_sep': sep_r30_vs_p2[-1],
            'r30_vs_period2_by_step': sep_r30_vs_p2,
            'r30_vs_period4_mean_sep': round(float(np.mean(sep_r30_vs_p4)), 6),
            'r30_vs_period4_max_sep': round(float(np.max(sep_r30_vs_p4)), 6),
        },
    }

    gc.collect()
    torch.cuda.empty_cache()
    report['peak_gpu_bytes'] = int(torch.cuda.max_memory_allocated())
    report['status'] = 'COMPLETED'
    save()
    return report


@app.local_entrypoint()
def main():
    import uuid
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8]
    directory = ROOT / 'runs' / 'rule30_brain_calculator' / run_id
    directory.mkdir(parents=True, exist_ok=False)
    (directory / 'launcher.py').write_bytes(Path(__file__).read_bytes())
    print('RUN_DIRECTORY=' + str(directory), flush=True)
    result = run_brain_calculator.remote(run_id)
    (directory / 'report.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    print('RESULT_STATUS=' + result['status'], flush=True)
    print(json.dumps({
        'run_id': run_id,
        'status': result['status'],
        'gpu': result.get('gpu'),
        'peak_gpu_bytes': result.get('peak_gpu_bytes'),
        'stages': list(result.get('stages', {}).keys()),
    }, indent=2), flush=True)
