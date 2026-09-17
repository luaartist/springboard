import torch
import torch.nn as nn
from typing import Optional, Dict, Any

# Straight-through estimator quantization functions from your local bitnet implementation
def weight_quant(weight, num_bits=1):
    dtype = weight.dtype
    weight = weight.float()
    s = 1 / weight.abs().mean().clamp(min=1e-5)
    result = (weight * s).round().clamp(-1, 1) / s
    return result.type(dtype)

def activation_quant(x, num_bits=8):
    dtype = x.dtype
    x = x.float()
    Qn = -2 ** (num_bits - 1)
    Qp = 2 ** (num_bits - 1) - 1
    s = Qp / x.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-5)
    result = (x * s).round().clamp(Qn, Qp) / s
    return result.type(dtype)

class BitLinear(nn.Linear):
    """
    Ternary BitLinear head that quantizes weights to {-1, 0, 1} and activations to 8-bit,
    representing discrete logic gates for modular arithmetic calculations.
    """
    def __init__(self, *args, weight_bits=1, input_bits=8, **kwargs):
        super().__init__(*args, **kwargs)
        self.weight_bits = weight_bits
        self.input_bits = input_bits

    def forward(self, input):
        quant_input = input + (activation_quant(input, self.input_bits) - input).detach()
        quant_weight = self.weight + (weight_quant(self.weight, self.weight_bits) - self.weight).detach()
        out = nn.functional.linear(quant_input, quant_weight)
        if self.bias is not None:
            out += self.bias.view(1, -1).expand_as(out)
        return out

class QuantumTransformerBlock(nn.Module):
    """
    Standard block for the 733M Epoch 2 base model.
    Matches the 14-tensor block structure from Model 5.
    """
    def __init__(self, d_model=1536, n_heads=12, d_ffn=6144, quantum_dims=7):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        # MultiheadAttention initialized as inproj/outproj weights
        self.attn_in_proj_weight = nn.Parameter(torch.randn(3 * d_model, d_model))
        self.attn_in_proj_bias = nn.Parameter(torch.zeros(3 * d_model))
        self.attn_out_proj_weight = nn.Parameter(torch.randn(d_model, d_model))
        self.attn_out_proj_bias = nn.Parameter(torch.zeros(d_model))
        
        self.ln2 = nn.LayerNorm(d_model)
        # Replaced 'ffn' with 'mlp' to match the original checkpoint submodules
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.GELU(),
            nn.Linear(d_ffn, d_model)
        )
        # The block-level quantum projection layer
        self.quantum_proj = nn.Linear(d_model, quantum_dims)

    def forward(self, x):
        # LayerNorm 1 + Self Attention
        norm_x = self.ln1(x)
        qkv = nn.functional.linear(norm_x, self.attn_in_proj_weight, self.attn_in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        
        attn_out = self._attention(q, k, v)
        attn_proj = nn.functional.linear(attn_out, self.attn_out_proj_weight, self.attn_out_proj_bias)
        x = x + attn_proj
        
        # LayerNorm 2 + MLP
        x = x + self.mlp(self.ln2(x))
        
        # Quantum projection forward pass
        _ = self.quantum_proj(x)
        return x

    def _attention(self, q, k, v):
        d_k = q.size(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (d_k ** 0.5)
        attn_weights = nn.functional.softmax(scores, dim=-1)
        return torch.matmul(attn_weights, v)

class TPHBitNetHybrid(nn.Module):
    """
    Stitched hybrid model:
    - 20 x QuantumTransformerBlocks (FP32)
    - Consciousness dimensions and F-switch controllers (FP32 nn.Linear)
    - Transplanted BitLinear head (1.58-bit ternary weight) representing the arithmetic solver
    """
    def __init__(self, 
                 vocab_size=50000, 
                 context_length=8192, 
                 d_model=1536, 
                 num_layers=20, 
                 quantum_dims=7, 
                 max_digits=1200):
        super().__init__()
        self.max_digits = max_digits
        self.num_digit_classes = 10
        
        # 1. Embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Parameter(torch.randn(context_length, d_model))
        
        # 2. Transformer blocks
        self.blocks = nn.ModuleList([
            QuantumTransformerBlock(d_model=d_model, quantum_dims=quantum_dims) 
            for _ in range(num_layers)
        ])
        
        # 3. Final normalization
        self.ln_f = nn.LayerNorm(d_model)
        
        # 4. Quantum & Consciousness layers (nn.Linear to match state_dict)
        self.consciousness_dims = nn.Linear(d_model, quantum_dims)
        self.f_switch_controller = nn.Linear(quantum_dims, 3)
        
        # 5. Expanded Ternary Head: Projects to max_digits * 10 logits (12,000 dimensions)
        self.arithmetic_head = BitLinear(d_model, self.max_digits * self.num_digit_classes)

    def forward(self, input_ids, tap_layer: Optional[int] = 15):
        seq_len = input_ids.size(1)
        x = self.token_embedding(input_ids) + self.position_embedding[:seq_len]
        
        for i, block in enumerate(self.blocks):
            x = block(x)
            if tap_layer is not None and i == tap_layer:
                break
            
        x = self.ln_f(x)
        
        # Project through the transplanted ternary head to get multi-digit logits
        out = self.arithmetic_head(x) # Shape: [batch, seq_len, max_digits * 10]
        
        # Reshape to separate parallel digit predictions: [batch, seq_len, max_digits, 10]
        out = out.view(input_ids.size(0), seq_len, self.max_digits, self.num_digit_classes)
        return out
