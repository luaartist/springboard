# SPRINGBOARD recovery and training-history checkpoint

## Durable evidence (2026-09-17)

23 temporary evidence files were COPIED, not moved, into:
`/home/ai-conceptions/workspace/springboard/evidence/tmp-recovery-20260917T055317290128Z/`

The manifest in that directory records original absolute paths, destination paths,
sizes and SHA-256 hashes. All 23 copies were independently rechecked successfully.
Original files remain at their previous locations; no training paths were changed.
New inspection logs are under `/home/ai-conceptions/workspace/springboard/evidence/`.
Run records are under `/home/ai-conceptions/workspace/springboard/runs/`.
These local copies survive normal temporary-directory cleanup, but are not an
independent backup against disk failure.

## Training-history findings: keep distinct model families separate

- `/home/ai-conceptions/workspace/000_EEG_CLI/training_log.txt` records a TPH
  training attempt that failed during optimizer initialization (missing optree._C).
  It is not proof of a completed training run for the 400 trees.
- `/home/ai-conceptions/workspace/000_EEG_CLI/EEG_Competition/training_log.txt`
  records data loading and partial feature extraction, but no completed ensemble
  training in the inspected file.
- `/home/ai-conceptions/workspace/000_EEG_CLI/COMPLETE_PACKAGE/feature_utils.py`
  constructs ten metric-summary features, not the established 400-tree pipeline.
- `/home/ai-conceptions/workspace/00_MUTAGEN_GANK_CHALLENGE_1/export_ch1_validation_data.py`
  creates 38,700 flattened values and references evolved_challenge1_forest_50forests.
  Its saved predictions must NOT be treated as reference predictions for the
  RF-200 + ExtraTrees-200 export without establishing the relationship.
- Its old source paths `/home/ai-conceptions/workspace/HBN_EEG_Dataset/processed_ccd_data`
  and `/home/ai-conceptions/workspace/HBN_EEG_Dataset/ccd_labels.csv` are absent.
- The 400-tree export says it came from competition_winning_ensemble.pkl.
  The corresponding training script, preprocessing, feature ordering, original
  ensemble weighting and held-out split have not yet been identified.

## Bounded discovery

`/home/ai-conceptions/workspace/springboard/evidence/training-filename-index.json`
contains filename-only discovery to two directory levels. 000_EEG_CLI: 92
folders scanned. Inbox_For_Wallace: stopped at 120 folders with 696 pending.
This is NOT an exhaustive search. No drive-wide content search was used in this
continuation. Grok CLI help exposed configuration switches, not a file-list
syntax; no guessed Grok command or autonomous agent task was executed.

## Harness repaired and executed

`/home/ai-conceptions/workspace/springboard/crossfire_harness.py`:
- Removed malformed syntax from the earlier generated file.
- Corrected branch counts to 200 each (full aliases remain 400).
- Checked finite outputs in both baseline and perturbed-input stages.

Verified command:
`python -B /home/ai-conceptions/workspace/springboard/crossfire_harness.py`

Result: exit 0; expected counts, finite outputs, identical-alias agreement and
deterministic repetition all passed. Evidence:
`/home/ai-conceptions/workspace/springboard/evidence/harness-after-fix.log`

Run:
`/home/ai-conceptions/workspace/springboard/runs/run_20260917T060456Z_seed7_perturb_f4.json`

Limitations: synthetic seeded input only; unvalidated mean aggregation; aliases
execute sequentially, not concurrently. No learning, feedback, EEG accuracy or
consciousness demonstrated. Run files use exclusive creation (no overwrite),
not filesystem-enforced immutability. Same tag within the same second can collide.
Checks are printed after the run record is written; the JSON alone is not a
pass certificate. No Modal compute launched or new uploads made in this continuation.

## Next focused work

Find the exporter and original competition_winning_ensemble.pkl pipeline through
bounded directory indexes. Preserve exact provenance before copying more assets.
Then compare exported and original predictions on matching features; assess
held-out EEG labels separately. Do not truncate unrelated feature vectors to fit.
