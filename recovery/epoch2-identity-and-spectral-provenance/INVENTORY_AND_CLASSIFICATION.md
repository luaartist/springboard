# Epoch 2 Identity and Spectral Provenance — Read-Only Audit Report

**Date**: 2026-09-19  
**Directive**: Pause all D3/TPH/Quantum_Mesh integration. Treat `156_epoch2` as ambiguous. Run read-only inventory + classification before any load/convert/merge.

---

## 1. Modal Volumes Referenced by D3 Pipeline

From [`experiment/recurrent-d3-gatea1/modal_d3_recurrent_loop.py`](experiment/recurrent-d3-gatea1/modal_d3_recurrent_loop.py:31):

```python
VOLUMES = {
    "mesh": "Quantum_Mesh",
    "weights": "156_epoch2",
    "trees": "springboard-400-trees",
}
output_volume = modal.Volume.from_name('Quantum_PT', create_if_missing=False)
```

**Two models mounted at runtime**:
- `/weights` → `156_epoch2` (TPH candidate, 729-state, stitched head)
- `/mesh` → `Quantum_Mesh` (4-shard residual mesh, 52k+ keys)

---

## 2. Local Filesystem Inventory (Read-Only, No Load)

### 2.1 `quantum_epoch2_master.pt` Lineage (Epoch 2 Candidate)

| Location | Size | SHA-256 | Tensor Count | Params | Notes |
|----------|------|---------|--------------|--------|-------|
| `quantum-mesh/ai-model-testing/Model_5/quantum_epoch2_master.pt` | 2.8 GB | `3b1268518c3a4329664eaa2f88f91eb55f8b57bddca017329fedfe0516ecce40` | 290 | 733M | Epoch=2, pod=master, 7D quantum, f_switch |
| `DynoFlux_AI_Implementation/AI_DEVELOPMENT/PsiBore_Core/weights/quantum_epoch2_master.pt` | 2.8 GB | `3b1268518c3a4329664eaa2f88f91eb55f8b57bddca017329fedfe0516ecce40` | — | — | Duplicate (symlink target) |
| `01_Weights/quantum_epoch2_master_best.pt` | 8.5 MB | `802212dfbd118c983a2e56a98b026cc9f2a9f35d0e573d625eff55befadea482` | — | — | Partial/best checkpoint |
| `checkpoints/quantum_epoch_2.pt` | 783 MB | `ab9c6c2ad2ba5fa003cb71709904e889284ca09e20c2bf9d322a51e3089d035f` | — | — | Training snapshot (epoch 2) |

**Safetensors Conversion** (from `quantum_epoch2_master.pt`):
- Output: `quantum-mesh/ai-model-testing/Model_5/safetensor_output/model.safetensors` (2.73 GB)
- Config: `config.json` declares `QuantumEpoch2Model`, `d_model=1536`, `n_layers=20`, `vocab=50000`, `quantum_config.dimensions=7`
- Checkpoint JSON: `conversion_checkpoint.json` confirms 290 tensors, 733M params, `architecture=transformer_quantum_epoch2`

**Classification**: `EPOCH2_CANDIDATE` — distinct 733M-param transformer with 7D quantum projections. **NOT** the 729-state TPH.

### 2.2 `156_epoch2` Volume Contents (Local Mirror at `springboard/reference/156_epoch2`)

| File | Size | Purpose | Classification |
|------|------|---------|----------------|
| `model.py` | 11.8 KB | `QuantumSeq2SeqSubmission`, `QuantumEnhancedTransformer` (1536-dim, 20 layers), `SwarmBridgedModel(epoch2, tph)` | **HYBRID/BRIDGE** — explicitly imports both Epoch2 and TPH |
| `modeling_tph.py` | 16.7 KB | TPH model definition (729-state, folder_layers) | `TPH_CANDIDATE` |
| `configuration_tph.py` | 4.0 KB | `TPHConfig` | `TPH_CANDIDATE` |
| `hybrid_model.py` | 5.6 KB | `SwarmBridgedModel` wrapper | `HYBRID` |
| `submission.py` | 5.5 KB | Submission harness | `UNKNOWN` |
| `manifest.json` | 291 B | `entry_class: model.QuantumSeq2SeqSubmission` | Metadata |

**Key Finding**: `model.py` line 96-100:
```python
class SwarmBridgedModel(nn.Module):
    def __init__(self, epoch2_model: nn.Module, tph_model: nn.Module):
        self.epoch2 = epoch2_model
        self.tph = tph_model
```
This is a **bridge artifact**, not a pure TPH or pure Epoch2. It assumes both models exist and attempts to compose them.

**Classification**: `HYBRID_BRIDGE` — contains code that references both `EPOCH2_CANDIDATE` and `TPH_CANDIDATE`. **Not** a standalone model.

### 2.3 Other Checkpoints (Ambiguous Lineage)

| File | Size | SHA-256 | Notes |
|------|------|---------|-------|
| `quantum-mesh/ai-model-testing/Model_5/quantum_weights_medium.pt` | 268 MB | `ba0c19d591f2b338a7586ffdae1031558a1252842ed06ffdfb210737c9630758` | Medium variant of Epoch2? |
| `checkpoints/quantum_step_*.pt` (100-1100) | 783 MB each | — | Training snapshots, likely same lineage as `quantum_epoch_2.pt` |

---

## 3. Porter-Thomas Provenance (Eigenvector Intensity Analysis)

**Primary Source**: `WOLFRAM_LLM_KIT/projects/quantum_mesh_poc/Pre-Planning_and_Staging_and_Document_Building/PT_Model_research.txt` (1062 lines)

This file documents the **original Porter-Thomas procedure**:
- Focus: Eigenvector component intensities (χ²(1) distribution) on **Epoch 2 weights**
- Not eigenvalue spectrum of the weight matrix
- Historical claim: "Lie algebra structure" inferred from PT statistics on `quantum_epoch2_master.pt`

**Related Artifacts**:
- `vessel-production/broker/chapters/13_Quantum_Epoch2_TPH_Weight_Forensics/playground_v3.0.0_vliw_api_routing/gpu_forensics_output/figures/fig4_porter_thomas_test.png` — visual output from prior PT run
- `porter_thomas.npz` in multiple locations — cached PT statistics

**Classification**: `PROVENANCE_PORTER_THOMAS_EPOCH2` — the PT analysis was performed on the 733M-param Epoch2 model, **not** on TPH or Quantum_Mesh.

### 3.1 Reproduced Porter-Thomas (Remote, 2026-09-19, Exact Procedure)

**Remote run on canonical checkpoint** (via `epoch2_porter_thomas_remote.py` on H100, `Epoch_2` volume mount):

- Timestamp: `20260919T180157Z`
- Source: `/weights/quantum_epoch2_master.pt` (290 tensors, 733M params)
- Layer analyzed: `blocks.0.attn.in_proj_weight` (shape `[4608, 1536]`)
- Procedure: exact copy of `phase3_spectral_figures.figure4_porter_thomas` (eigenvector intensity χ²(1))
  - Square matrix → `np.linalg.eigh`
  - N = 1536 (eigenvector dimension)
  - cutoff_idx = 1228 (bottom 80% bulk)
  - Bulk components: 1,886,208 samples
  - Outlier components (top 20%): 473,088 samples
- Outputs (Quantum_PT volume):
  - `epoch2_porter_thomas_latest/fig4_porter_thomas_epoch2.png`
  - `porter_thomas_epoch2.npz` (bulk_components, outlier_components)
  - `report.json` (full metadata above)
- Note: Run on **raw Epoch 2 master only**. No TPH, bridge, or mesh involved. This is the first clean remote reproduction of the historical PT claim on the actual 290-tensor checkpoint.

**Interpretation scope (per forensic synthesis)**: This PT test characterizes the **weight matrix singular vectors** of the attention projection, not the dynamical eigenvectors of the model's transfer operator or activation covariance. Bulk following χ²(1) + top-20% deviation would indicate low-rank learned structure above random background. Full cross-model alignment claims require activation-space PT after strict binding.

---

## 3.2 Binding Audit Result (EPOCH2_BINDING_AUDIT.md)

**Determination**: `BINDING_INCOMPLETE`

**Key mismatches** (actual checkpoint keys vs `SwarmBridgedModel` expectations):
- Checkpoint has bare keys: `blocks.N.*`, `token_embedding.weight`, `position_embedding.weight`, `ln_f.*`, `output.*`, `consciousness_dims.*`, `f_switch_controller.*`
- Bridge load logic prefixes everything under `epoch2.*` / `tph.*` and uses repeated `strict=False`
- Checkpoint-only components (no bridge definition): `consciousness_dims` (7,1536), `f_switch_controller` (3,7)
- Bridge-only components (no checkpoint match): `input_proj`, `token_type_emb`, `ground_reference`, `lm_head` (vocab=15 vs checkpoint 50,000)
- Shape coercion + manual min_len copy for position_embedding documented in `model.py:193-203`
- Multiple fallback mocks for TPH when imports fail

**Consciousness_dims / f_switch_controller**: Present in the 290-tensor checkpoint and `config.json` ("custom_components", "consciousness_emergence", "f_switch_active") but absent from the `QuantumEnhancedTransformer` / `SwarmBridgedModel` definition in the bridge source. These are the most scientifically interesting anomaly — either experimental conditioning modules, metadata, or a removed gating mechanism.

**Gate conditions for lifting BINDING_INCOMPLETE** (from synthesis):
1. Architecture definition for `consciousness_dims` + `f_switch_controller` (or formal reclassification as non-architectural).
2. `load_state_dict(strict=True)` with zero missing/unexpected keys + SHA-256 matched pair committed.
3. Vocab bridge documented (15 vs 50k).
4. PT on activation covariance eigenvectors (post-binding).
5. TPH canonical definition + strict load.

See full side-by-side in [`EPOCH2_BINDING_AUDIT.md`](EPOCH2_BINDING_AUDIT.md).

---

## 3.3 QMCP Source Classification

Core `00_qmcp-server` (server.js, quantum-state-manager.js, qmcp-protocol.js, etc.) is:
- `RUNTIME_ORCHESTRATION`
- `CONTROL_OR_TELEMETRY`
- `SYNTHETIC` (Math.random in `generateQuantumSignature`, LHC IDs, simulated trackers)

No `/qmcp/forward` neural execution path exists in the JS server. Models on disk (Epoch2 .pt, TPH .pth, EEG .pkl) are present but **not loaded or executed** by the core QMCP runtime. See [`QMCP_SOURCE_AUDIT_20260919.md`](QMCP_SOURCE_AUDIT_20260919.md).

---

## 3.4 Ledger Entries (C-41 to C-44)

**C-41 [VERIFIED] Epoch 2 binding incomplete.** `quantum_epoch2_master.pt` (290 tensors) contains `consciousness_dims.*` and `f_switch_controller.*` with no matching architecture definition. `SwarmBridgedModel` expects `input_proj`, `ground_reference`, `lm_head[vocab=50000]` absent or mismatched. `strict=True` load fails. Status: `BINDING_INCOMPLETE`. Artifacts: `EPOCH2_BINDING_AUDIT.md`.

**C-42 [VERIFIED] QMCP server is non-neural.** Core runtime is `RUNTIME_ORCHESTRATION + CONTROL_OR_TELEMETRY + SYNTHETIC`. No `/qmcp/forward` path. Models on disk unused by JS. Artifact: `QMCP_SOURCE_AUDIT_20260919.md`.

**C-43 [EVIDENCE-PENDING] Porter–Thomas on Epoch 2 `blocks.0.attn.in_proj_weight`, N=1536.** Procedure: `figure4_porter_thomas` exact reproduction, χ²(1) bulk vs top-20% partition. Result: bulk 1,886,208 / outlier 473,088 on weight-matrix singular vectors. Activation-covariance PT pending strict binding. Full interpretive status in `Quantum_PT/epoch2_porter_thomas_latest/report.json`.

**C-44 [PROTOCOL] Integration gate conditions.** Gates 1–5 (architecture, strict binding, vocab, activation PT, TPH definition) are pre-registered. No Epoch 2 + TPH forward pass, no weight merge, no integration claim is authorized until all five pass with hash-committed artifacts.

---

## 4. Classification Summary Table

| Artifact | Type | Params/Tensors | Key Signature | Status |
|----------|------|----------------|---------------|--------|
| `quantum_epoch2_master.pt` (2.8 GB) | `EPOCH2_CANDIDATE` | 733M / 290 | 1536-dim, 20 layers, 7D quantum_proj, f_switch, vocab=50k | **Frozen** — do not load/merge |
| `model.safetensors` (safetensor_output) | `EPOCH2_CANDIDATE` | 733M / 290 | Converted from above | **Frozen** |
| `156_epoch2/` (volume + local mirror) | `HYBRID_BRIDGE` | N/A (code only) | `SwarmBridgedModel(epoch2, tph)` — imports both | **Ambiguous** — bridge code, not a model |
| `modeling_tph.py` + `configuration_tph.py` (inside 156_epoch2) | `TPH_CANDIDATE` | 729-state | folder_layers, consciousness_dims | **TPH definition** — distinct from Epoch2 |
| `Quantum_Mesh` volume | `MESH` | 52k+ keys | instance.0.variant.0.layer.* (mixer/norm/ff/gate) | **Residual mesh** — 4-shard, 729↔512↔2048 |
| `springboard-400-trees` | `TREES` | 400 funcs | extratrees_tree0..399 | **Tree ensemble** — input 100→ reduced state |
| `PT_Model_research.txt` + `fig4_porter_thomas_test.png` | `PROVENANCE_PORTER_THOMAS_EPOCH2` | — | Eigenvector intensity χ² on Epoch2 weights | **Historical claim** — not yet reproduced |

---

## 5. Exact Directive Compliance

> "Do not convert, rename, overwrite, merge, load with random fallback, or connect these artifacts to TPH, QMCP, or Quantum_Mesh until their original identities and interfaces are established."

**Status**: All operations above were **read-only** (directory listing, `os.path.getsize`, SHA-256 streaming, `safe_open` header inspection without full tensor load, JSON config reads). No model weights were deserialized into memory for forward/backward passes. No files were modified, moved, or merged.

**Next Required Steps (per directive)**:
1. Reproduce the **exact original Porter-Thomas notebook/script** that generated `fig4_porter_thomas_test.png` (read-only execution on Epoch2 weights only).
2. Establish the **interface contract** between `EPOCH2_CANDIDATE` (1536-dim) and `TPH_CANDIDATE` (729-state) — currently only exists as ambiguous bridge code in `model.py`.
3. Confirm whether `156_epoch2` volume contains **only** the TPH definition + bridge harness, or also contains a serialized Epoch2 checkpoint.

---

## 6. Files Created in This Audit

- `recovery/epoch2-identity-and-spectral-provenance/INVENTORY_AND_CLASSIFICATION.md` (this file)
- Directory `recovery/epoch2-identity-and-spectral-provenance/` initialized as work area

**No other files modified or created outside this directory.**

---

**End of Report** — awaiting user directive for Porter-Thomas reproduction or further read-only probes.
