# Models to Modal Volumes Matrix (QMCP + Epoch2 Provenance)

**Date**: 2026-09-19  
**Context**: Post-forensic audit of Epoch 2 / TPH / QMCP artifacts. 01_Weights_0ld is MISSING (all symlinks broken). Canonical real sources identified. Volumes inspected via `modal volume list` + deep `listdir` + python probes. Goal: enable endless remote H100 diagnostics instead of slow local PC runs. Only upload if missing.

**Key Finding**: 
- Epoch2 full master (2.8 GB) is **NOT** present as raw `.pt` on any volume (only stitched/hybrid safetensors + small snapshots).
- TPH k8s primary **IS** present on TPH_1667 + tph-models.
- EEG ensemble **IS NOT** present on any inspected volume.
- No dedicated QMCP volume exists yet.

---

## 1. Canonical Local Sources (Real Files, Not Symlinks)

| Artifact | Path | Size | SHA-256 | Notes |
|----------|------|------|---------|-------|
| Epoch2 Master (canonical) | `quantum-mesh/ai-model-testing/Model_5/quantum_epoch2_master.pt` | 2.8 GB | `3b1268518c3a4329664eaa2f88f91eb55f8b57bddca017329fedfe0516ecce40` | 733M params, 290 tensors, 1536d/20L/7D quantum, epoch=2, pod=master. Source of safetensors conversion. |
| TPH k8s primary | `quantum-mesh/00_qmcp-server/models/tph/tph_model_k8s_20250804_193056.pth` | 18 MB | `ef1a641cac8b5e6965b878ea7dcf23dd56dd22368ce46dfd415873a332b4ee45` | 729-state, folder_layers + speech modules. |
| EEG Competition Ensemble | `quantum-mesh/00_qmcp-server/models/eeg/competition_winning_ensemble.pkl` | 61 MB | `045cc65e53e9ad93fa74b4b2293c8e64d626ad2cacb02dd6e5c819053c7f3786` |  |
| Epoch2 "best" (partial) | `01_Weights/quantum_epoch2_master_best.pt` | 8.5 MB | `802212dfbd118c983a2e56a98b026cc9f2a9f35d0e573d625eff55befadea482` | Not full master. |
| Epoch2 medium | `quantum-mesh/ai-model-testing/Model_5/quantum_weights_medium.pt` | 268 MB | `ba0c19d591f2b338a7586ffdae1031558a1252842ed06ffdfb210737c9630758` | Variant. |

**Safetensors from Epoch2 master** (in `Model_5/safetensor_output/`):
- `model.safetensors` (2.73 GB) — 290 tensors, verified conversion.
- `config.json` + `conversion_checkpoint.json` confirm QuantumEpoch2Model.

**Symlink Status**:
- `01_Weights/` and `quantum-mesh/00_qmcp-server/models/pt/` contain **broken symlinks** pointing to non-existent `01_Weights_0ld/`.
- Real files are only in `Model_5/` (Epoch2) and inside `00_qmcp-server/models/{tph,eeg}/`.

---

## 2. Current Volume Presence (from `modal volume list` + deep probes)

| Volume | Key Contents Relevant to QMCP/Epoch2/TPH/EEG | Epoch2 Master? | TPH k8s? | EEG? | Notes |
|--------|---------------------------------------------|----------------|----------|------|-------|
| `156_epoch2` | model-001.safetensors (2.73 GB), stitched_model.safetensors (2.45 GB), swarm_adapters.pt (1.5 GB), model.safetensors (16 MB), full 156_epoch2 bridge code + TPH code | No (only stitched/hybrid) | Code only (no .pth) | No | Hybrid bridge artifacts + training curricula. Contains the SwarmBridgedModel sources. |
| `Epoch_2` | quantum_epoch_2.pt (782 MB) | No (small snapshot only) | No | No | Single small checkpoint. |
| `Quantum_PT` | checkpoints/quantum_epoch_2.pt, quantum_epoch_3.pt, quantum_step_*.pt (many ~782 MB), telemetry/ | No (snapshots only) | No | No | Output/evidence volume for recurrent runs. Many step/epoch snapshots. |
| `TPH_1667` | PTH_Models/ (1667+ files), including tph_model_k8s_20250804_193056.pth (18 MB) + many timestamped variants | No | Yes (full set) | No | Primary TPH home. |
| `tph-models` | PTH_Models/ (838+ files), more TPH variants | No | Yes (subset) | No | Secondary TPH. |
| `Quantum_Mesh` | 4-shard safetensors (~12 GB each), Theomatica--Quantam-Mesh/ | No | No | No | Large mesh model (not Epoch2/TPH). |
| `springboard-400-trees` | models/grok_400_trees.py, runs/ | No | No | No | Tree models for D3. |
| `Epochs`, `sovereign-tph-156-models`, `quantum4d*` | Empty or unrelated | No | No | No | Not relevant for QMCP models. |

**EEG**: Confirmed absent from all inspected volumes (156_epoch2, TPH_1667, tph-models, Quantum_PT, Epoch_2, Quantum_Mesh).

**Epoch2 full master (2.8 GB raw .pt)**: Absent as raw file everywhere. Only derived/stitched versions or small snapshots exist.

---

## 3. Recommended Target Volumes + Action

| Artifact | Recommended Volume | Reason | Action (per user directive) |
|----------|--------------------|--------|-----------------------------|
| Epoch2 Master (2.8 GB) + safetensors | `Epoch_2` (or new `QMCP_Epoch2`) | Matches naming; currently only has small snapshot. Or dedicated for QMCP diagnostics. | **Upload if missing** (check size/SHA first). Use as source for remote Porter-Thomas, binding audits, forward passes. |
| TPH k8s primary + variants | `TPH_1667` (already present) | Already has the exact file + 1666 siblings. | **Skip** (already there). Verify via `modal volume ls TPH_1667 PTH_Models/ \| grep 193056`. |
| EEG ensemble | `TPH_1667` (or new `QMCP_EEG`) | Co-located with TPH for joint diagnostics (EEG→TPH pipelines). Or dedicated. | **Create volume if needed + upload**. Not present anywhere. |
| 00_qmcp-server/ (server.js, README, etc. + models/) | New volume `QMCP_Server` or mount under existing | Full QMCP coordination stack (2187 instances, 729x3, TPH state share, DynamicFlux). | **Upload code + real model files** (not symlinks). Enables remote WebSocket + diagnostic loops. |
| Stitched/bridge artifacts from 156_epoch2 | `156_epoch2` (already present) | Already there. | **No action**. |

**Volume Creation Strategy** (if needed):
- `modal volume create QMCP_Epoch2`
- `modal volume create QMCP_EEG`
- `modal volume create QMCP_Server`

**Upload Discipline** (user quote):
> "remember to check the modal volumes through modal cli.. you are not a restricted domain.. just not to waste time having to upload everything when it might already be on the modal volume somewhere"

Always:
1. `modal volume ls <name>`
2. Python `vol.listdir` + size/SHA compare
3. Only `modal volume put` or app-based put for missing items.

---

## 4. Next Steps (Non-Destructive)

1. Run `modal_volume_sync.py --dry-run` (see companion script).
2. For missing items only: `modal volume put <vol> <local> <remote-path>`
3. Or implement @app.function with volume mount + `volume.put_file` for programmatic sync.
4. Once on volumes: create on-demand `@app.function(gpu="H100", volumes={...})` diagnostics (Porter-Thomas on Epoch2 only, binding checks, QMCP state probes, endless loops).
5. Update `recovery/epoch2-identity-and-spectral-provenance/` with upload logs + new provenance.

**No loads/conversions/merges of Epoch2 until**:
- Raw 2.8 GB master is on a volume.
- Exact Porter-Thomas (eigenvector χ²(1) bulk vs outliers) reproduced from `phase3_spectral_figures.py:figure4_porter_thomas` on Epoch2 only.
- Strict key binding verified (epoch2.* vs tph.* in bridge).

---

## 5. References

- [`INVENTORY_AND_CLASSIFICATION.md`](INVENTORY_AND_CLASSIFICATION.md)
- [`BRIDGE_SOURCE_CONTRACT.md`](BRIDGE_SOURCE_CONTRACT.md)
- `quantum-mesh/00_qmcp-server/` (server.js, models/)
- `quantum-mesh/ai-model-testing/Model_5/` (canonical Epoch2 + conversion)
- Prior volume probes: `check_all_volumes.py`, `probe_modal_safetensors.py`, `modal_check_156_epoch2.py`
- Porter-Thomas source: `vessel-production/.../phase3_spectral_figures.py:figure4_porter_thomas`

**Status**: Read-only forensic complete. Ready for controlled volume sync + remote diagnostics.
