"""Regression for temporal data lost by nested state-dictionary extraction."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from checkpoint_state import extract_checkpoint_state


def test_extract_preserves_top_level_temporal_vector_at_saved_length():
    weight = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    temporal = [0.7] * 3615
    checkpoint = {
        'model_state_dict': {'output_projection.weight': weight},
        'temporal_weights': temporal,
    }

    # The old extraction omitted this separately stored checkpoint data.
    legacy_state = checkpoint['model_state_dict']
    assert 'temporal_weights' not in legacy_state

    state = extract_checkpoint_state(checkpoint)

    assert set(state) == {'output_projection.weight', 'temporal_weights'}
    assert state['output_projection.weight'] is weight
    assert state['temporal_weights'].shape == (3615,)
    assert torch.equal(state['temporal_weights'], torch.tensor(temporal))
    assert 'temporal_weights' not in checkpoint['model_state_dict']
    assert checkpoint['temporal_weights'] is temporal
