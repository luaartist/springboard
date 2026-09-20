# Remote H100 Diagnostics for Epoch 2 / QMCP

**Date**: 2026-09-19  
**Status**: Models staged on Modal volumes. First on-demand diagnostic ready.

## Available Volumes (post-upload)

- `Epoch_2`:
  - `quantum_epoch2_master.pt` (full 2.8 GB canonical raw master, SHA `3b12685...`)
  - `quantum_epoch_2.pt` (smaller snapshot)

- `TPH_1667`:
  - `PTH_Models/` (1667+ variants, including `tph_model_k8s_20250804_193056.pth`)
  - `EEG/competition_winning_ensemble.pkl`

- `Quantum_PT`: Evidence / telemetry output volume (use for all diagnostic artifacts).

## Running the Porter-Thomas Diagnostic (Epoch 2 only)

This reproduces the **exact** eigenvector intensity test from `phase3_spectral_figures.py:figure4_porter_thomas`:

```bash
modal run recovery/epoch2-identity-and-spectral-provenance/epoch2_porter_thomas_remote.py
```

What it does:
- Mounts `/weights` → `Epoch_2` (raw master)
- Mounts `/evidence` → `Quantum_PT`
- Loads the 2.8 GB `quantum_epoch2_master.pt`
- Extracts representative weight matrices
- Computes eigendecomposition
- Splits bulk (bottom 80%) vs outliers (top 20%)
- Plots N·|v_i|² histograms against χ²(1) PDF
- Saves:
  - `fig4_porter_thomas_epoch2.png`
  - `porter_thomas_epoch2.npz`
  - `report.json`
- Also writes a copy to `epoch2_porter_thomas_latest/`

**Important**:
- This is Epoch 2 **only**. No TPH, no bridge, no mesh.
- Intended to confirm the original Porter-Thomas claim on the raw master before any integration work.

## Future / Planned Diagnostics (to be added)

- `epoch2_keymap_binding_remote.py` — strict key/shape binding check (epoch2.* vs tph.* in SwarmBridgedModel)
- `qmcp_state_share_probe.py` — basic QMCP server state sharing + 729x3 topology test
- `eeg_to_tph_pipeline_remote.py` — EEG ensemble → TPH speech module forward (when needed)

## How to Add New Diagnostics

1. Create a new `xxx_remote.py` in this directory.
2. Use the standard pattern:
   ```python
   vol_epoch2 = modal.Volume.from_name("Epoch_2", create_if_missing=False)
   vol_tph = modal.Volume.from_name("TPH_1667", create_if_missing=False)
   vol_evidence = modal.Volume.from_name("Quantum_PT", create_if_missing=True)

   @app.function(volumes={"/weights/epoch2": vol_epoch2, ...}, gpu="H100", ...)
   def run_xxx():
       ...
       # write artifacts to /evidence/<run_id>/
   ```
3. Document in this file.
4. Always run with `modal run ...` after a volume pre-check.

## Pre-flight Checklist Before Any New Remote Run

```bash
modal volume ls Epoch_2 | grep epoch2_master
modal volume ls TPH_1667 | grep -E '(193056|EEG)'
```

## Provenance Reminder

All remote runs must write to `Quantum_PT` with timestamps. Never mutate the source volumes.

**Current goal**: Reproduce the original Porter-Thomas result on the **raw** Epoch 2 master (now on volume) before resuming any D3/TPH/bridge integration.
