# EPOCH2_BINDING_AUDIT — Strict Source-to-Checkpoint Binding Report

**Date:** 2026-09-19  
**Status:** `BINDING_INCOMPLETE`  
**Directive Reference:** "If any of these need filtered keys, random initialization, dummy modules, manual output tying, or shape coercion, stop with: BINDING_INCOMPLETE. Do not compensate by inventing an adapter."

This audit is read-only. No weights were mutated, no conversions performed, no integrated forward executed.

## 1. Checkpoint (Canonical Source of Truth)

**File:** [`quantum-mesh/ai-model-testing/Model_5/quantum_epoch2_master.pt`](quantum-mesh/ai-model-testing/Model_5/quantum_epoch2_master.pt)  
**Size:** ~2.93 GB (733M params)  
**Tensors:** exactly 290

### Top-Level Non-Block Keys (raw, no prefixes)
```
token_embedding.weight          [50000, 1536]
position_embedding.weight       [8192, 1536]
ln_f.weight                     [1536]
ln_f.bias                       [1536]
output.weight                   [50000, 1536]
output.bias                     [50000]
consciousness_dims.weight       [7, 1536]
consciousness_dims.bias         [7]
f_switch_controller.weight      [3, 7]
f_switch_controller.bias        [3]
```

### Per-Block Structure (blocks.0 … blocks.19, 280 tensors)
Each block contains:
- `ln1.weight/bias` [1536]
- `ln2.weight/bias` [1536]
- `attn.in_proj_weight` [4608, 1536] + `in_proj_bias` [4608]
- `attn.out_proj.weight` [1536, 1536] + `.bias` [1536]
- `mlp.0.weight` [6144, 1536] + `.bias` [6144]
- `mlp.2.weight` [1536, 6144] + `.bias` [1536]
- `quantum_proj.weight` [7, 1536] + `.bias` [7]

**Key observation:** All keys are "bare" (`blocks.N.*`, `token_embedding.weight`, etc.). There are **zero** `epoch2.` or `tph.` prefixes in the saved state_dict.

**Supporting metadata:**
- [`quantum-mesh/ai-model-testing/Model_5/safetensor_output/config.json`](quantum-mesh/ai-model-testing/Model_5/safetensor_output/config.json): `QuantumEpoch2Model`, `hidden_size=1536`, `num_hidden_layers=20`, `quantum_config.dimensions=7`, `consciousness_emergence`, `f_switch_active`, custom_components include `quantum_proj`, `consciousness_dims`, `f_switch_controller`.
- [`quantum-mesh/ai-model-testing/Model_5/safetensor_output/conversion_checkpoint.json`](quantum-mesh/ai-model-testing/Model_5/safetensor_output/conversion_checkpoint.json): 290 tensors, 733092347 params, epoch=2, pod_role=master.

## 2. Bridge Source Contract (SwarmBridgedModel)

**Primary file:** [`springboard/reference/156_epoch2/model.py`](springboard/reference/156_epoch2/model.py:96)

### Architecture in the Bridge
```python
class SwarmBridgedModel(nn.Module):
    def __init__(self, epoch2_model, tph_model):
        self.epoch2 = epoch2_model          # QuantumEnhancedTransformer (1536d)
        self.tph = tph_model
        self.adapter_down = nn.Linear(1536, 256)
        self.adapter_up   = nn.Linear(256, 1536)
        self.phase_projection = nn.Linear(5, 256)
        self.lm_head = nn.Linear(1536, VOCAB_SIZE)  # VOCAB_SIZE=15 for digit task
```

**Epoch2 submodule** (`QuantumEnhancedTransformer` + `QuantumBlock`):
- `input_proj` (256→1536), `token_type_emb`, `token_embedding`, `position_embedding`
- 20 `QuantumBlock`s (each with `attn`, `ln1/ln2`, `mlp`, `quantum_proj(1536→7)`)
- `ln_f`, `ground_reference`

**Forward (conceptual):**
```
h_e2 = self.epoch2(tokens)
h_tph = adapter_down(h_e2)
theta = phase_projection(coords)
h_mod = h_tph * cos(theta) + rotate_half(h_tph) * sin(theta)
for layer in self.tph.folder_layers: h_mod = layer(h_mod)
logits = lm_head( adapter_up(h_mod) )
```

### Load Logic (lines ~152-209 in [`model.py`](springboard/reference/156_epoch2/model.py:152))
1. Build fresh `QuantumEnhancedTransformer` + `TPHForCausalLM` (or **mocks** on ImportError).
2. Epoch2 safetensors (`model-001.safetensors`):
   - `if "blocks" in k or "token_embedding" in k: mapped[f"epoch2.{k}"] = v`
   - `elif "position_embedding" in k: mapped["epoch2.position_embedding"] = v`
   - `bridge.load_state_dict(mapped, strict=False)`
3. TPH safetensors (`model.safetensors`):
   - `mapped[f"tph.{k}"] = v` for every key
   - `load_state_dict(..., strict=False)`
4. `swarm_adapters.pt`:
   - Direct load with `strict=False`
   - **Manual reshape coercion** for `epoch2.position_embedding` (min_len copy)
   - `consensus_coords` handled separately
5. Multiple `strict=False` calls + conditional mocks + print warnings for missing adapters.

**TPH side in bridge:** Expects exactly `self.tph.folder_layers` (5 `MockTPHFolderLayer` or real). Real `TPHForCausalLM` from [`modeling_tph.py`](springboard/reference/156_epoch2/modeling_tph.py) has embeddings, speech modules, etc.

## 3. Side-by-Side Key Mapping (Epoch 2 Side)

| Checkpoint Raw Key (actual)              | Bridge Expected Key (state_dict)              | Prefix Match? | Present in Both? | Notes |
|------------------------------------------|-----------------------------------------------|---------------|------------------|-------|
| `token_embedding.weight`                | `epoch2.token_embedding.weight`              | No            | Yes (after map)  | Manual prefix in load |
| `position_embedding.weight`             | `epoch2.position_embedding`                  | No            | Yes (after map)  | Reshape hack in adapters load |
| `blocks.0.ln1.weight`                   | `epoch2.blocks.0.ln1.weight`                 | No            | Yes (after map)  | All 280 block tensors prefixed |
| `ln_f.weight`                           | `epoch2.ln_f.weight`                         | No            | Yes (after map)  | Mapped via blocks/token rule? No — falls to strict=False tolerance |
| `output.weight`                         | (none directly; bridge has own `lm_head`)    | N/A           | No               | Different head entirely (50000 vs 15) |
| `consciousness_dims.weight`             | (absent from bridge epoch2)                  | N/A           | **MISSING**      | Declared in config + ckpt; not in QuantumEnhancedTransformer |
| `f_switch_controller.weight`            | (absent)                                     | N/A           | **MISSING**      | Same |
| (bridge-only) `epoch2.input_proj.weight`| (no equivalent in ckpt top-level)            | N/A           | **EXTRA**        | Bridge creates it; ckpt does not expose |
| (bridge-only) `epoch2.ground_reference` | (no equivalent)                              | N/A           | **EXTRA**        | 0.82 padding logic not in saved ckpt |
| `blocks.0.quantum_proj.weight`          | `epoch2.blocks.0.quantum_proj.weight`        | No            | Yes (after map)  | Matches structure |

**TPH side (summary):**  
Checkpoint side for TPH is a separate small file (`tph_model_k8s_...pth` or `model.safetensors`). Bridge maps every key under `tph.*`. Real TPH has full causal LM structure; bridge path often falls back to 5-layer mock `folder_layers` only. No evidence of a single strict load of a canonical TPH checkpoint into the bridged `self.tph`.

## 4. Classification of Binding Failures

Per the directive, the following are present:

- **Filtered / remapped keys:** Yes — explicit `if "blocks" ... mapped[f"epoch2.{k}"]` logic.
- **Random initialization / fallback:** Yes — mocks for `TPHConfig`, `TPHForCausalLM`, `MockTPHFolderLayer` when import fails.
- **Manual output tying / head replacement:** Yes — bridge owns its own `lm_head(1536→15)`; checkpoint has `output(50000)`.
- **Shape coercion:** Yes — explicit min_len copy + in-place overwrite for `position_embedding`.
- **strict=False used repeatedly:** Yes (epoch2 map, tph map, adapters load).
- **Components in checkpoint but not in bridge definition:** `consciousness_dims`, `f_switch_controller`.
- **Components in bridge but not in checkpoint:** `input_proj`, `token_type_emb`, `ground_reference`.
- **Different vocab / task head:** 50000 (general) vs 15 (digit LSD task).

**No path exists today for a strict, prefix-free, coercion-free load of the 290-tensor `quantum_epoch2_master.pt` directly into `SwarmBridgedModel.epoch2`.**

## 5. TPH Binding Status (Separate but Related)

- Bridge contract assumes `tph.folder_layers` (5 layers) as the primary state carrier.
- Real modeling_tph has `TPHModel` + `TPHForCausalLM` with embeddings, LayerNorms, optional speech modules in layers 3/4.
- In 00_qmcp-server/models we have a small TPH .pth (~18 MB) and EEG .pkl, but they are not loaded by the JS server (see [`QMCP_SOURCE_AUDIT_20260919.md`](recovery/epoch2-identity-and-spectral-provenance/QMCP_SOURCE_AUDIT_20260919.md)).
- The hybrid bridge load for TPH also uses `strict=False` + full-key prefixing under `tph.*`.
- **TPH binding is also INCOMPLETE** under the same criteria.

## 6. Implications for Roadmap / "Forward Becomes Weight"

From [`ROADMAP_FORWARD_PASS_ANALYSIS.md`](recovery/epoch2-identity-and-spectral-provenance/ROADMAP_FORWARD_PASS_ANALYSIS.md) and the referenced research docs (09_UNIFIED_NPY_EEG_INTEGRATION.md, 15_UNIFIED_PHYSICS_BRAIN_ARCHITECTURE.md, TDD_ROADMAP_QUANTUM_MESH.md):

- "Forward pass" in the current QMCP is largely orchestration/telemetry (state sharing, simple Euclidean deviation, Math.random placeholders in signatures).
- The notion that a forward "turns into a weight" only when the full system is in sync + extras, at a "formidable layer", refers to coordinated convergence across distinct subsystems (Epoch2 wide representation, TPH folder state, EEG tree selection, 729 H(Z/9Z) mesh, κ differential processing) via QMCP.
- **None of that can be claimed as a learned, bound, reproducible forward until the binding audit passes for each component.**
- The current bridge is a research sketch that demonstrates a plausible wiring (phase modulation + folder layers), but it is not a verified binding to the actual 733M Epoch2 checkpoint.

**Therefore:** Any statement of the form "Epoch2 + TPH forward is now a weight" or "/qmcp/forward is neural" must be qualified with `BINDING_INCOMPLETE` until the gaps above are closed with immutable evidence (strict load report + hash of the exact adapter or source definition that matches the 290-tensor checkpoint).

## 7. Recommended Next Actions (Disciplined Order)

1. **(Parallel, independent)** Run exact Porter-Thomas reproduction on raw Epoch2 only via [`epoch2_porter_thomas_remote.py`](recovery/epoch2-identity-and-spectral-provenance/epoch2_porter_thomas_remote.py) on the `Epoch_2` Modal volume. Do not gate binding on PT results.
2. Recover or reconstruct the exact `QuantumEpoch2Model` definition that produced the 290-tensor checkpoint (including consciousness_dims and f_switch_controller as first-class submodules).
3. Either:
   - Produce a versioned, hashed adapter that performs a **strict** load after a one-time, auditable remapping, or
   - Change the bridge to host the raw checkpoint keys directly (rename submodules or use a prefix-free container).
4. For TPH: establish a single canonical checkpoint + strict load into the folder_layers path (or document why folder_layers alone is the intended state carrier).
5. Only after (2)–(4) pass without `strict=False`, coercion, or mocks, revisit integrated forward claims and "forward becomes weight" language.
6. Keep all artifacts in `recovery/epoch2-identity-and-spectral-provenance/`. Update [`INVENTORY_AND_CLASSIFICATION.md`](recovery/epoch2-identity-and-spectral-provenance/INVENTORY_AND_CLASSIFICATION.md) and this audit as new evidence appears.

## 8. References

- [`INVENTORY_AND_CLASSIFICATION.md`](recovery/epoch2-identity-and-spectral-provenance/INVENTORY_AND_CLASSIFICATION.md)
- [`QMCP_SOURCE_AUDIT_20260919.md`](recovery/epoch2-identity-and-spectral-provenance/QMCP_SOURCE_AUDIT_20260919.md)
- [`ROADMAP_FORWARD_PASS_ANALYSIS.md`](recovery/epoch2-identity-and-spectral-provenance/ROADMAP_FORWARD_PASS_ANALYSIS.md)
- [`springboard/reference/156_epoch2/model.py`](springboard/reference/156_epoch2/model.py) (SwarmBridgedModel + load)
- [`springboard/reference/156_epoch2/modeling_tph.py`](springboard/reference/156_epoch2/modeling_tph.py)
- [`springboard/reference/156_epoch2/configuration_tph.py`](springboard/reference/156_epoch2/configuration_tph.py)
- Phase3 spectral figures (figure4_porter_thomas) in the vessel-production history
- Modal volumes: Epoch_2, Quantum_PT, TPH_1667 (for remote diagnostics)

---

**Final Determination:** `BINDING_INCOMPLETE`

This document is immutable evidence. No integration, no weight mutation, no "baking" of forwards into weights is authorized until the binding gaps are closed with strict, reproducible loads against the canonical 290-tensor Epoch 2 checkpoint and a matching TPH definition.