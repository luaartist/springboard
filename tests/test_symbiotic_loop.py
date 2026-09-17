"""Deterministic test of the production loop dynamics on mock data (no weights)."""
import sys
sys.path.insert(0, '/home/ai-conceptions/workspace/springboard')
import numpy as np
from modal_symbiotic_loop import dynamics_step, site_projection

S, D = 6, 16
proj = np.array([2.0, 0.0, -1.0, 0.5, 3.0, -2.0])
Z0 = np.zeros((S, D))

# Control: no messages, no feedback -> state unchanged.
Z1, messages = dynamics_step(Z0, proj, alpha=0.0, bridge_vec=np.zeros(D), tph_vec=np.zeros(D))
assert np.isfinite(Z1).all() and np.allclose(Z1, Z0)

# Ring adjacency: site s receives neighbors s-1 and s+1 from the frozen snapshot.
Z2, messages = dynamics_step(Z0, proj, alpha=0.5, bridge_vec=np.zeros(D), tph_vec=np.zeros(D))
expected = 0.5 * (np.roll(proj, 1) + np.roll(proj, -1))
assert np.allclose(messages, expected), (messages, expected)
assert np.allclose(Z2[:, 0], expected) and np.allclose(Z2[:, 1], expected)

# Broadcast feedback reaches every site: Z[s, d] = messages[s] + 0.3 for all d.
b = np.full(D, 0.1); t = np.full(D, 0.2)
Z3, _ = dynamics_step(Z0, proj, alpha=0.5, bridge_vec=b, tph_vec=t)
assert np.allclose(Z3, expected[:, None] + 0.3), (Z3[0], expected + 0.3)
assert not np.allclose(Z3[0], Z3[3])  # distinct sites receive distinct messages

# Clipping guards saturation at the configured bound.
Z4, _ = dynamics_step(Z0, proj, alpha=0.5, bridge_vec=np.full(D, 9.0),
                      tph_vec=np.full(D, 9.0), bound=1.0)
assert np.all(Z4 == 1.0)

# Nonfinite inputs must fail loudly, not propagate silently.
try:
    dynamics_step(Z0, proj, alpha=0.5, bridge_vec=np.full(D, np.nan), tph_vec=np.zeros(D))
    raise SystemExit('FAIL: nonfinite feedback accepted')
except ValueError:
    pass

# Projection: exact RF-minus-Extra difference on a known row; shape/nonfinite guards.
row = np.array([1.0] * 200 + [0.5] * 200)
assert site_projection(row) == np.array([0.5])
assert site_projection(np.stack([row, row]))[1] == 0.5
try:
    site_projection(np.zeros(399))
    raise SystemExit('FAIL: wrong-width projection accepted')
except ValueError:
    pass
try:
    site_projection(np.full(400, np.nan))
    raise SystemExit('FAIL: nonfinite projection accepted')
except ValueError:
    pass
# Exercise the exact coordinator called remotely with measured native widths.
from modal_symbiotic_loop import coordinate_loop, token_from_signal

def simulate(condition, width=1000):
    saved = []
    def tree_call(features):
        return np.repeat(features[:, :1], 400, axis=1) + np.tile(row, (len(features), 1))
    def bridge_call(features, step):
        return np.repeat(features[:, :1], 15, axis=1)
    def tph_call(features, step):
        return np.repeat(features[:, :1], width, axis=1), {'checkpoint': str(step)}
    def save(record, arrays):
        saved.append({name: value.copy() for name, value in arrays.items()})
    records = coordinate_loop(tree_call, bridge_call, tph_call, save,
                              condition=condition, sites=6, steps=3)
    return records, saved

connected, snapshots = simulate('connected')
disconnected, controls = simulate('disconnected')
perturbed, perturbations = simulate('perturbed')
assert len(connected) == 3
assert snapshots[0]['bridge_state'].shape == (6, 15)
assert snapshots[0]['tph_state'].shape == (6, 1000)
assert all(record['state_delta_rms'] == 0 for record in disconnected)
assert all(np.array_equal(s['inputs'], s['features_next']) for s in controls)
assert np.array_equal(snapshots[0]['inputs'], controls[0]['inputs'])
assert np.array_equal(snapshots[1]['inputs'], snapshots[0]['features_next'])
assert np.array_equal(snapshots[0]['features_next'], perturbations[0]['features_next'])
assert not np.array_equal(snapshots[1]['inputs'], perturbations[1]['inputs'])
assert not np.array_equal(snapshots[-1]['features_next'], controls[-1]['features_next'])
# No fixed shared width: smaller TPH vocabularies also remain intact.
assert simulate('connected', width=7)[1][0]['tph_state'].shape == (6, 7)
for value in (-1e9, -9, 0, 9, 1e9):
    assert 0 <= token_from_signal(value, 15) < 15
try:
    simulate('typo')
    raise AssertionError('unknown condition accepted')
except ValueError:
    pass
try:
    coordinate_loop(lambda x: np.zeros((6, 400)),
                    lambda x, step: np.zeros((6, 15)),
                    lambda x, step: (np.zeros((6, 1000 + step)), {}),
                    lambda record, arrays: None, sites=6, steps=2)
    raise AssertionError('changing native width accepted')
except ValueError as exc:
    assert 'native width changed' in str(exc)
print('SYMBIOTIC_LOOP PASS: dynamics, native widths, recurrence, controls, perturbation, guards')