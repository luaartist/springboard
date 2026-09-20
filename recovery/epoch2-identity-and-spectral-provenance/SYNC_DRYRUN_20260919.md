# Modal Volume Sync Dry-Run Results — 2026-09-19

**Script**: [`modal_qmcp_volume_sync.py`](modal_qmcp_volume_sync.py) (also symlinked as `modal_volume_sync.py`)

**Command executed**:
```
python3 recovery/epoch2-identity-and-spectral-provenance/modal_qmcp_volume_sync.py --dry-run
```

**Mode**: DRY-RUN (report only, no writes)

## Results Summary

| Local Source | Target Volume | Remote Path | Status | Action | Reason |
|--------------|---------------|-------------|--------|--------|--------|
| `quantum-mesh/ai-model-testing/Model_5/quantum_epoch2_master.pt` (2.93 GB, SHA `3b12685...`) | `Epoch_2` | `quantum_epoch2_master.pt` | MISSING_ON_VOLUME | would_upload | Not found on Epoch_2 (current volume only has small ~782 MB snapshot `quantum_epoch_2.pt`) |
| `quantum-mesh/00_qmcp-server/models/tph/tph_model_k8s_20250804_193056.pth` (18 MB, SHA `ef1a641c...`) | `TPH_1667` | `PTH_Models/tph_model_k8s_20250804_193056.pth` | PRESENT | none | Size/name match found (volume already contains the full 1667+ TPH set) |
| `quantum-mesh/00_qmcp-server/models/eeg/competition_winning_ensemble.pkl` (63.8 MB, SHA `045cc65e...`) | `TPH_1667` | `EEG/competition_winning_ensemble.pkl` | MISSING_ON_VOLUME | would_upload | Not found on TPH_1667 (or any other inspected volume) |

**Additional note from script**:
- Epoch2 safetensors conversion (`Model_5/safetensor_output/model.safetensors`) was also considered in the matrix logic but the explicit dry-run focused on the three primary artifacts above.
- 01_Weights_0ld is confirmed absent (all references are broken symlinks).

## Volume State at Time of Dry-Run (recap from prior probes)

- `Epoch_2`: Only `quantum_epoch_2.pt` (~782 MB)
- `TPH_1667`: Full PTH_Models/ with 1667+ .pth files including the exact k8s 20250804_193056
- `tph-models`: Subset of TPH variants
- `156_epoch2`: Hybrid/stitched safetensors + bridge code (no raw 2.8 GB Epoch2 master, no EEG)
- `Quantum_PT`: Many step/epoch snapshots + telemetry (no full master)
- No `QMCP_*` dedicated volumes exist yet.
- EEG absent everywhere.

## Recommended Next (per user directive: check first, no waste uploads)

1. Re-confirm with CLI if desired:
   ```
   modal volume ls Epoch_2
   modal volume ls TPH_1667 | grep -E '(193056|eeg|EEG)'
   ```

2. If proceeding:
   - Create dedicated volumes if wanted: `modal volume create QMCP_Epoch2`, `modal volume create QMCP_EEG`
   - Run the script with `--upload` **only for the missing items**, or use `modal volume put` manually.
   - Example targeted:
     ```
     python3 .../modal_qmcp_volume_sync.py --upload --local quantum-mesh/ai-model-testing/Model_5/quantum_epoch2_master.pt --volume Epoch_2 --remote quantum_epoch2_master.pt
     ```

3. After upload: mount the volumes in new `@app.function(gpu="H100")` diagnostics for:
   - Exact Porter-Thomas on the raw Epoch2 master only (eigenvector χ²(1) bulk vs top-20% outliers)
   - Strict binding verification (epoch2.* keys vs tph.*)
   - QMCP server + state share tests
   - Endless / on-demand remote runs

**No uploads performed in this run.** All actions were advisory only.

**Files updated in this phase**:
- `MODELS_TO_VOLUMES_MATRIX.md`
- `modal_qmcp_volume_sync.py` (and alias `modal_volume_sync.py`)
- This log: `SYNC_DRYRUN_20260919.md`

**Status**: Dry-run reviewed. Ready for controlled upload step when user directs.
