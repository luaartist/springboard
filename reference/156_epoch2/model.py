import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from pathlib import Path

try:
    from modchallenge.interface.base_model import ModularMultiplicationModel
except ImportError:
    class ModularMultiplicationModel: pass

# Vocabulary & Tokenizer
VOCAB_SIZE = 15
SEP, EQ, BOS, EOS, PAD = 10, 11, 12, 13, 14

class DigitTokenizerLSD:
    """Tokenizer that processes digits in Least Significant Digit (LSD) first order."""
    def encode(self, a_str: str, b_str: str, p_str: str, ans_str: str = None) -> tuple[list[int], int]:
        a_rev = list(reversed(a_str))
        b_rev = list(reversed(b_str))
        p_rev = list(reversed(p_str))
        
        tokens = [BOS] + [int(c) for c in a_rev] + [SEP] + [int(c) for c in b_rev] + [SEP] + [int(c) for c in p_rev] + [EQ]
        target_start_idx = len(tokens)
        if ans_str is not None:
            ans_rev = list(reversed(ans_str))
            tokens += [int(c) for c in ans_rev] + [EOS]
        return tokens, target_start_idx

    def decode_digits_lsd(self, tokens: list[int]) -> list[int]:
        digits = [t for t in tokens if 0 <= t <= 9]
        # Reverse back to standard MSB-first representation for final answer
        return list(reversed(digits))

def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)

# --- Model Architecture ---
class QuantumBlock(nn.Module):
    def __init__(self, hidden_dim=1536, num_heads=12):
        super().__init__()
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.ln1 = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.ln2 = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, 6144),
            nn.GELU(),
            nn.Linear(6144, hidden_dim)
        )
        self.quantum_proj = nn.Linear(hidden_dim, 7)
        
    def forward(self, x):
        norm_x = self.ln1(x)
        attn_out, _ = self.attn(norm_x, norm_x, norm_x, need_weights=False)
        x = x + attn_out
        
        norm_x2 = self.ln2(x)
        mlp_out = self.mlp(norm_x2)
        x = x + mlp_out
        
        q_state = self.quantum_proj(x)
        return x, q_state

class QuantumEnhancedTransformer(nn.Module):
    def __init__(self, hidden_dim=1536, num_heads=12, num_layers=20):
        super().__init__()
        self.input_proj = nn.Linear(256, hidden_dim)
        self.token_type_emb = nn.Embedding(3, hidden_dim)
        
        self.token_embedding = nn.Embedding(50000, hidden_dim)
        self.position_embedding = nn.Parameter(torch.zeros(8192, hidden_dim))
        
        self.blocks = nn.ModuleList([QuantumBlock(hidden_dim, num_heads) for _ in range(num_layers)])
        self.ln_f = nn.LayerNorm(hidden_dim, eps=1e-5)
        
        # Ground-State padding projection reference (0.82 Lock)
        self.ground_reference = nn.Parameter(torch.ones(hidden_dim))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        b, t = tokens.shape
        x = self.token_embedding(tokens) + self.position_embedding[:t].unsqueeze(0)
        
        # Apply 0.82 Ground-State padding constraint
        is_pad = (tokens == PAD).unsqueeze(-1)
        ground_state = 0.82 * self.ground_reference.unsqueeze(0).unsqueeze(0) + torch.randn_like(x) * 0.01
        x = torch.where(is_pad, ground_state, x)
        
        for block in self.blocks:
            x, _ = block(x)
        return self.ln_f(x)

class SwarmBridgedModel(nn.Module):
    def __init__(self, epoch2_model: nn.Module, tph_model: nn.Module):
        super().__init__()
        self.epoch2 = epoch2_model
        self.tph = tph_model
        
        self.adapter_down = nn.Linear(1536, 256)
        self.adapter_up = nn.Linear(256, 1536)
        self.phase_projection = nn.Linear(5, 256)
        
        self.lm_head = nn.Linear(1536, VOCAB_SIZE)

    def forward(self, tokens: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        h_e2 = self.epoch2(tokens)
        h_tph = self.adapter_down(h_e2)
        
        theta = self.phase_projection(coords)
        h_modulated = h_tph * torch.cos(theta) + rotate_half(h_tph) * torch.sin(theta)
        
        for layer in self.tph.folder_layers:
            h_modulated = layer(h_modulated)
            
        h_out = self.adapter_up(h_modulated)
        logits = self.lm_head(h_out)
        return logits

class QuantumSeq2SeqSubmission(ModularMultiplicationModel):
    def load(self, model_dir: str) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = DigitTokenizerLSD()
        
        # Add model_dir to sys.path to load TPH modeling dynamically
        sys.path.append(str(Path(model_dir)))
        try:
            from modeling_tph import TPHForCausalLM
            from configuration_tph import TPHConfig
        except ImportError:
            # Local fallback mock
            class TPHConfig:
                def __init__(self, **kwargs):
                    self.vocab_size = 15
                    self.hidden_dim = 256
                    self.speech_enabled = False
            class MockTPHFolderLayer(nn.Module):
                def __init__(self, hidden_dim=256):
                    super().__init__()
                    self.connection_weights = nn.Linear(hidden_dim, hidden_dim)
                    self.layer_norm = nn.LayerNorm(hidden_dim)
                def forward(self, x):
                    return F.relu(self.layer_norm(self.connection_weights(x)))
            class TPHForCausalLM(nn.Module):
                def __init__(self, config):
                    super().__init__()
                    self.config = config
                    self.folder_layers = nn.ModuleList([MockTPHFolderLayer(256) for _ in range(5)])

        # 1. Build Model Structures
        epoch2 = QuantumEnhancedTransformer().to(self.device)
        config = TPHConfig(vocab_size=VOCAB_SIZE, hidden_dim=256, speech_enabled=False)
        tph = TPHForCausalLM(config).to(self.device)
        
        self.bridge = SwarmBridgedModel(epoch2, tph).to(self.device)

        # 2. Load base weights if present in model_dir
        epoch2_path = Path(model_dir) / "model-001.safetensors"
        if epoch2_path.exists():
            print(f"Loading base Epoch 2 safetensors...")
            from safetensors.torch import load_file
            state_dict = load_file(str(epoch2_path))
            mapped = {}
            for k, v in state_dict.items():
                if "blocks" in k or "token_embedding" in k:
                    mapped[f"epoch2.{k}"] = v
                elif "position_embedding" in k:
                    mapped["epoch2.position_embedding"] = v
            self.bridge.load_state_dict(mapped, strict=False)

        tph_path = Path(model_dir) / "model.safetensors"
        if tph_path.exists():
            print(f"Loading base TPH safetensors...")
            from safetensors.torch import load_file
            state_dict = load_file(str(tph_path))
            mapped = {}
            for k, v in state_dict.items():
                mapped[f"tph.{k}"] = v
            self.bridge.load_state_dict(mapped, strict=False)

        # 3. Load trained swarm adapters & consensus coordinates
        adapters_path = Path(model_dir) / "swarm_adapters.pt"
        if adapters_path.exists():
            print(f"Loading swarm adapters from {adapters_path}...")
            state_dict = torch.load(adapters_path, map_location=self.device)
            if 'consensus_coords' in state_dict:
                self.consensus_coords = state_dict.pop('consensus_coords').to(self.device)
            else:
                self.consensus_coords = torch.zeros(100, 5, device=self.device)
                
            # Handle size mismatch for epoch2.position_embedding
            if 'epoch2.position_embedding' in state_dict:
                ckpt_pe = state_dict['epoch2.position_embedding']
                model_pe = self.bridge.epoch2.position_embedding
                if ckpt_pe.shape != model_pe.shape:
                    print(f"Reshaping position embedding from {ckpt_pe.shape} to {model_pe.shape}")
                    min_len = min(ckpt_pe.shape[0], model_pe.shape[0])
                    with torch.no_grad():
                        model_pe[:min_len].copy_(ckpt_pe[:min_len])
                    # Remove it from state_dict to avoid load_state_dict error
                    del state_dict['epoch2.position_embedding']
                    
            self.bridge.load_state_dict(state_dict, strict=False)
        else:
            print("⚠️ Swarm adapters checkpoint not found! Using initialized weights.")
            self.consensus_coords = torch.zeros(100, 5, device=self.device)

        self.bridge.eval()

    def preprocess_a(self, a: str) -> str:
        return a

    def preprocess_b(self, b: str) -> str:
        return b

    def preprocess_p(self, p: str) -> str:
        return p

    @torch.no_grad()
    def predict_digits(self, a_enc: str, b_enc: str, p_enc: str) -> list[int]:
        return self.predict_digits_batch([(a_enc, b_enc, p_enc)])[0]

    @torch.no_grad()
    def predict_digits_batch(self, inputs: list[tuple[str, str, str]]) -> list[list[int]]:
        print(f"DEBUG inputs count: {len(inputs)}", flush=True)
        for idx, (a, b, p) in enumerate(inputs):
            print(f"DEBUG input {idx}: a_len={len(a)}, b_len={len(b)}, p_len={len(p)}", flush=True)
            if len(p) > 20:
                print(f"DEBUG input {idx} p start: {p[:100]}", flush=True)
        outputs = []
        
        for a_str, b_str, p_str in inputs:
            # 1. Initialize input token sequence
            tokens, target_start_idx = self.tokenizer.encode(a_str, b_str, p_str)
            
            # Predict up to max expected length (Tier 10 needs ~1233 digits max)
            p_val = int(p_str)
            bit_len = p_val.bit_length()
            max_gen = max(10, int(bit_len * 0.35) + 5) # estimated base-10 digit length
            
            generated_tokens = []
            
            # 2. Autoregressive generation loop
            for _ in range(max_gen):
                seq_len = len(tokens)
                tokens_t = torch.tensor([tokens], dtype=torch.long, device=self.device)
                
                # Align Schrödinger coordinate vectors
                coords_batch = []
                for t_idx in range(seq_len):
                    if tokens[t_idx] == PAD:
                        coords_batch.append([0.82] * 5)
                    else:
                        coords_batch.append(self.consensus_coords[t_idx % len(self.consensus_coords)].cpu().numpy())
                        
                coords_t = torch.tensor(np.array([coords_batch]), dtype=torch.float32, device=self.device)
                
                # Forward Pass
                logits = self.bridge(tokens_t, coords_t) # [1, seq_len, VOCAB_SIZE]
                
                # Classify next token (at the last sequence position)
                next_token = int(logits[0, -1].argmax(dim=-1).item())
                
                if next_token == EOS:
                    break
                
                generated_tokens.append(next_token)
                tokens.append(next_token)
                
            # 3. Decode reversed LSD digits back to standard MSB digits
            msb_digits = self.tokenizer.decode_digits_lsd(generated_tokens)
            
            # Strip leading zeros from standard MSB digits
            stripped_digits = []
            for d in msb_digits:
                if d != 0 or stripped_digits:
                    stripped_digits.append(d)
            outputs.append(stripped_digits)
            
        return outputs

    def max_batch_size(self) -> int:
        return 64
