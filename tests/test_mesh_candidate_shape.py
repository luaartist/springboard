"""C01: experimental shape contract, not a recovered mesh forward."""
import pytest
import torch
import torch.nn.functional as F


def candidate(x, weights):
    """Step 04c design: FP32, exact GELU, LayerNorm epsilon 1e-5."""
    h_mix = F.linear(x, *weights['mixer'])
    h_norm = F.layer_norm(h_mix, (512,), *weights['norm1'], eps=1e-5)
    h_ff = F.linear(F.gelu(F.linear(h_norm, *weights['ff1']),
                         approximate='none'), *weights['ff2'])
    h_out = F.layer_norm(h_mix + h_ff, (512,), *weights['norm2'], eps=1e-5)
    return x + F.linear(h_out, *weights['gate'])


@pytest.fixture
def weights():
    generator = torch.Generator().manual_seed(404)
    state = {}
    for name, width_in, width_out in (
        ('mixer', 729, 512), ('ff1', 512, 2048),
        ('ff2', 2048, 512), ('gate', 512, 729),
    ):
        state[name] = (torch.randn(width_out, width_in, generator=generator)
                       / width_in ** 0.5, torch.zeros(width_out))
    for name in ('norm1', 'norm2'):
        state[name] = (torch.ones(512), torch.zeros(512))
    return state


def test_candidate_shape_finiteness_and_repeatability(weights):
    x = torch.randn(2, 729, generator=torch.Generator().manual_seed(405))
    original = x.clone()
    with torch.no_grad():
        output = candidate(x, weights)
        repeat = candidate(x, weights)
    assert output.shape == (2, 729)
    assert output.dtype == torch.float32
    assert torch.isfinite(output).all()
    assert torch.equal(output, repeat)
    assert torch.equal(x, original)
    assert not torch.equal(output, x)
    print('CANDIDATE_SHAPE_TEST: PASS; output_rms=' +
          str(output.square().mean().sqrt().item()))


def test_candidate_zero_gate_preserves_residual(weights):
    weights['gate'] = (torch.zeros(729, 512), torch.zeros(729))
    x = torch.randn(1, 729, generator=torch.Generator().manual_seed(406))
    assert torch.equal(candidate(x, weights), x)


def test_candidate_rejects_wrong_input_width(weights):
    with pytest.raises(RuntimeError):
        candidate(torch.zeros(1, 512), weights)


def test_candidate_rejects_wrong_gate_shape(weights):
    weights['gate'] = (torch.zeros(512, 729), torch.zeros(512))
    with pytest.raises(RuntimeError):
        candidate(torch.zeros(1, 729), weights)
