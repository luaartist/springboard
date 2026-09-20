# SwarmBridgedModel Source Contract Report
**Artifact**: `springboard/reference/156_epoch2/model.py` (and supporting files)  
**Classification**: `RECOVERED_HYBRID_BRIDGE_SOURCE_CANDIDATE`  
**Date**: 2026-09-19  
**Status**: BINDING_INCOMPLETE (multiple strict=False, reshape hacks, fallback mocks)

---

## 1. File Provenance (SHA-256)

| File | SHA-256 |
|------|---------|
| `model.py` | `5080a57d04846d135b5c3a60abbfc39e5dc2c72940ba6c03b96cd774057ec0c3` |
| `hybrid_model.py` | `002e1aa885fa5dd15319e6dce6685dc2b66413185000051d4e73c273767e4d3e` |
| `modeling_tph.py` | `4097d28faacf6c3096b69ef72732e9db4a8f4363f6a25ac0575be162b30e65d6` |
| `configuration_tph.py` | `f8e071610a41879f500b869417a3a0d3065819b09e3574d533e35f1573f6963f` |
| `manifest.json` | `d0ac77acf44cd54e7b106b604f165b179a839c327c9d104458f663902b2eafd7` |
| `submission.py` | `e59e202ac775c99686e5fad1a9a328c268ae9835d893862167498154b2eab052` |

**Directory**: `springboard/reference/156_epoch2/` (6 files, 60 KB total)

---

## 2. Constructor Signature

```python
class SwarmBridgedModel(nn.Module):
    def __init__(self, epoch2_model: nn.Module, tph_model: nn.Module):
        self.epoch2 = epoch2_model          # QuantumEnhancedTransformer (1536-dim, 20 layers, 7D quantum)
        self.tph = tph_model                # TPHForCausalLM (256-dim, 5 folder_layers, speech in 3/4)
        self.adapter_down = nn.Linear(1536, 256)
        self.adapter_up = nn.Linear(256, 1536)
        self.phase_projection = nn.Linear(5, 256)   # consensus_coords input
        self.lm_head = nn.Linear(1536, VOCAB_SIZE)  # VOCAB_SIZE=15 in submission context
```

**Input Types**:
- `tokens: torch.Tensor` — (B, T) long
- `coords: torch.Tensor` — (B, T, 5) float32 (consensus_coords, shape 100×5 default)

**Output Type**:
- `logits: torch.Tensor` — (B, T, VOCAB_SIZE)

---

## 3. Forward Pass (Exact)

```python
def forward(self, tokens: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    h_e2 = self.epoch2(tokens)                    # (B, T, 1536)
    h_tph = self.adapter_down(h_e2)               # (B, T, 256)
    
    theta = self.phase_projection(coords)         # (B, T, 256) from 5-dim
    h_modulated = h_tph * torch.cos(theta) + rotate_half(h_tph) * torch.sin(theta)
    
    for layer in self.tph.folder_layers:          # 5 layers (connection_weights + LayerNorm)
        h_modulated = layer(h_modulated)
        
    h_out = self.adapter_up(h_modulated)          # (B, T, 1536)
    logits = self.lm_head(h_out)                  # (B, T, VOCAB_SIZE)
    return logits
```

**Phase Modulation**: `cos/sin` on rotated half of the 256-dim TPH state — explicit temporal/phase signal injection.

---

## 4. Checkpoint References & Load Logic

From `QuantumSeq2SeqSubmission.load()` (model.py:123):

1. **Epoch 2**:
   - Path: `{model_dir}/model-001.safetensors`
   - Mapping: keys containing `"blocks"` or `"token_embedding"` → `epoch2.{k}`
   - `position_embedding` → `epoch2.position_embedding`
   - `load_state_dict(mapped, strict=False)`

2. **TPH**:
   - Path: `{model_dir}/model.safetensors`
   - Mapping: all keys → `tph.{k}`
   - `load_state_dict(mapped, strict=False)`

3. **Swarm Adapters**:
   - Path: `{model_dir}/swarm_adapters.pt`
   - Contains: `consensus_coords` (100×5), optional `epoch2.position_embedding`
   - Position embedding reshape hack (min_len copy if shapes differ)
   - `load_state_dict(state_dict, strict=False)` after popping coords

**Fallbacks**:
- If imports fail: mock `TPHConfig`, `MockTPHFolderLayer`, `TPHForCausalLM` with 5 layers of 256-dim
- If `swarm_adapters.pt` missing: `consensus_coords = zeros(100, 5)`
- All `load_state_dict` calls use `strict=False`

---

## 5. TPHConfig Dimensions (Exact)

From [`configuration_tph.py`](springboard/reference/156_epoch2/configuration_tph.py:47):
```python
TPHConfig(
    vocab_size=1000,              # default; submission overrides to 15
    hidden_dim=256,
    max_position_embeddings=1024,
    num_folder_layers=5,
    speech_enabled=True,
    speech_layers=[3, 4],
    temporal_weight_init=0.3152,
    layer_norm_eps=1e-5,
    phoneme_features=44,
    acoustic_features=80,
    waveform_dim=1024,
    emotion_features=8,
    prosody_features=32,
    rhythm_features=16,
    ...
)
```

**TPH Model** (`modeling_tph.py`): folder_layers use `connection_weights` + `layer_norm` (no attention); speech modules nested in layers 3/4.

---

## 6. QMCP / Quantum_Mesh / External References

**None found** in `model.py`, `hybrid_model.py`, `modeling_tph.py`, or `configuration_tph.py`.

No mentions of:
- QMCP
- Quantum_Mesh
- IPFS
- Modal volumes
- recurrence / state carry
- byte-drive embedding

---

## 7. Binding Flags (BINDING_INCOMPLETE Indicators)

| Issue | Location | Severity |
|-------|----------|----------|
| `strict=False` on Epoch 2 load | model.py:171 | HIGH |
| `strict=False` on TPH load | model.py:181 | HIGH |
| `strict=False` on swarm_adapters load | model.py:205 | HIGH |
| Position embedding reshape (min_len copy) | model.py:197-203 | MEDIUM |
| Fallback mock classes on ImportError | model.py:133-150 | MEDIUM |
| `consensus_coords` default to zeros | model.py:191, 208 | LOW |
| VOCAB_SIZE=15 in submission vs 1000 in TPHConfig | model.py:16, configuration_tph.py:49 | LOW |

**Conclusion**: This is a **prototype/experimental bridge harness**, not a native production binding. Multiple fallbacks and `strict=False` indicate incomplete or mismatched checkpoints.

---

## 8. Architectural Implications (Emergent Observation)

The bridge is **not** a simple 1536↔729 adapter. It is:

```
Epoch 2 (1536-dim, 20 layers, 7D quantum)
    ↓ adapter_down
TPH state (256-dim)
    ↓ phase_projection(5→256) + cos/sin rotate_half modulation
TPH folder_layers (5 layers, connection_weights + LayerNorm, speech in 3/4)
    ↓ adapter_up
Epoch 2 space (1536-dim)
    ↓ lm_head
logits (VOCAB_SIZE)
```

This is a **phase-modulated, dimension-bridged, folder-state processor** with explicit temporal coordinate injection. The "amniotic fluid" metaphor (TPH as temporal medium) now has concrete grounding in the `phase_projection` + `folder_layers` pathway.

**No QMCP or Quantum_Mesh connection exists in source** — any integration would be speculative.

---

## 9. Next Required Steps (Per Directive)

1. **Strict source-to-checkpoint binding** for Epoch 2 (`quantum_epoch2_master.pt` 2.8 GB, 290 tensors) against `epoch2.*` expectations — flag any key mismatch, shape coercion, or random defaults.
2. **Strict source-to-checkpoint binding** for TPH (`modeling_tph.py` + `configuration_tph.py`) against `tph.*` expectations — same strictness checks.
3. If either binding fails strict criteria → label `BINDING_INCOMPLETE`.
4. **Parallel Porter–Thomas reproduction** on the identified Epoch 2 checkpoint only (preserve original matrix/tensor selection, eigenvector normalization, χ² test; separate from new controls).
5. **Do not run integrated forward** until bridge contract + both bindings pass.

---

**End of Contract Report** — awaiting binding results and Porter–Thomas reproduction.