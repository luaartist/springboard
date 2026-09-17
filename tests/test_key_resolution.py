"""Deterministic local smoke test for key-resolution/binding logic (no weights loaded)."""
import sys
sys.path.insert(0, '/home/ai-conceptions/workspace/springboard')
from modal_symbiotic_loop import resolve_combined_state, classify_binding

# Mock key sets mirror the saved binding evidence (runs/integrated_brain report).
base_keys = {
    'blocks.0.attn.in_proj_weight': [4608, 1536], 'blocks.0.attn.out_proj.weight': [1536, 1536],
    'blocks.0.ln1.weight': [1536], 'blocks.0.ln2.bias': [1536],
    'blocks.0.mlp.0.weight': [6144, 1536], 'blocks.0.mlp.2.bias': [1536],
    'token_embedding.weight': [50000, 1536], 'ln_f.weight': [1536],
    'consciousness_dims.weight': [7, 1536], 'f_switch_controller.weight': [3, 7],
    'arithmetic_head.weight': [729, 1536],
}
tph_keys = {
    'token_embedding.weight': [15, 256], 'position_embedding': [1024, 256],
    'folder_layers.0.connection_weights.weight': [256, 256],
    'folder_layers.3.speech_module.text_to_phoneme.weight': [44, 256],
    'output_projection.weight': [15, 256],
}
adapter_keys = {
    'epoch2.position_embedding': [8192, 1536], 'consensus_coords': [100, 5],
    'adapter_down.weight': [256, 1536], 'adapter_up.weight': [1536, 256],
    'phase_projection.weight': [256, 5], 'lm_head.weight': [15, 1536],
}

combined = resolve_combined_state(base_keys, tph_keys, adapter_keys)
assert 'epoch2.position_embedding' in combined, 'position_embedding must come from adapters'
assert 'epoch2.blocks.0.ln1.weight' in combined, 'base keys must be prefixed epoch2.'
assert 'tph.folder_layers.0.connection_weights.weight' in combined
layers_unprefixed = sorted({int(k.split('.')[1]) for k in base_keys if k.startswith('blocks.')})
layers_prefixed = sorted({int(k.split('.')[2]) for k in combined if k.startswith('epoch2.blocks.')})
assert layers_unprefixed == [0] and layers_prefixed == [0], \
    f'layer parsers disagree: {layers_unprefixed} vs {layers_prefixed}'

expected_keys = set(combined) | {'tph.temporal_weights'}
unused = {'tph.output_projection.weight', 'tph.temporal_weights'}
report = classify_binding(expected_keys, combined, shapes={}, unused=unused)
assert report['ok'] is True, report
assert set(report['missing']) - unused == set(), f'active missing: {report["missing"]}'
assert report['ok'] is True, report

broken = dict(adapter_keys)
broken.pop('epoch2.position_embedding')
try:
    resolve_combined_state(base_keys, tph_keys, broken)
    raise SystemExit('FAIL: missing position_embedding did not raise')
except KeyError:
    pass

report2 = classify_binding(expected_keys | {'tmph.output_projection.weight'},
                           combined, shapes={}, unused=unused)
assert set(report2['missing']) - unused == {'tmph.output_projection.weight'}
assert report2['ok'] is False, report2
print('KEY_RESOLUTION_SMOKE PASS: merge, layer parse, unused allowance, negative cases')