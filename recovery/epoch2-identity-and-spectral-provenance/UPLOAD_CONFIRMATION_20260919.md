# Upload Confirmation — 2026-09-19

**Pre-upload checks performed** (via `modal volume ls` + python `listdir`):
- `Epoch_2` contained only the small snapshot `quantum_epoch_2.pt`
- `TPH_1667` contained the TPH models but no EEG

**Uploads executed** (using `modal volume put` after CLI verification):
1. Epoch2 master (canonical 2.8 GB):
   - Local: `quantum-mesh/ai-model-testing/Model_5/quantum_epoch2_master.pt`
   - SHA: `3b1268518c3a4329664eaa2f88f91eb55f8b57bddca017329fedfe0516ecce40`
   - Command: `modal volume put Epoch_2 .../quantum_epoch2_master.pt quantum_epoch2_master.pt`
   - Result: ✓ Uploaded

2. EEG ensemble:
   - Local: `quantum-mesh/00_qmcp-server/models/eeg/competition_winning_ensemble.pkl`
   - SHA: `045cc65e53e9ad93fa74b4b2293c8e64d626ad2cacb02dd6e5c819053c7f3786`
   - Command: `modal volume put TPH_1667 .../competition_winning_ensemble.pkl EEG/competition_winning_ensemble.pkl`
   - Result: ✓ Uploaded

**Post-upload verification**:
- `Epoch_2` now lists:
  - `quantum_epoch_2.pt`
  - `quantum_epoch2_master.pt` (full 2.8 GB master)
- `TPH_1667` now lists:
  - `PTH_Models/` (full set including 20250804_193056)
  - `EEG/competition_winning_ensemble.pkl`

**Notes**:
- No volumes were overwritten.
- TPH primary was already present — no action taken.
- 01_Weights_0ld remains absent (symlinks ignored; only real files from Model_5/ and 00_qmcp-server/ were used).
- These files are now available for H100 remote diagnostics (Porter-Thomas on raw Epoch2 only, binding audits, QMCP state sharing, EEG→TPH pipelines, etc.).

**Next recommended**:
- Mount `Epoch_2` and `TPH_1667` (with EEG subpath) in new `@app.function(gpu="H100")` entrypoints.
- Reproduce exact `figure4_porter_thomas` on the mounted `quantum_epoch2_master.pt`.
- Strict keymap binding check between Epoch2 (1536d) and TPH (256d) via the bridge contract.
- Create dedicated QMCP coordination volume if full server.js + 2187-instance logic is needed for distributed runs.

**Status**: Critical models now on Modal volumes. Ready for remote endless diagnostics.
