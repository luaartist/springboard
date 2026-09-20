# Archive — reservoir sweep artifacts

**Policy (as of 2026-09-20 ~10:20Z, by user instruction): nothing is ever
deleted.** Superseded artifacts are MOVED into `archive/superseded/` and raw
run logs are copied into `archive/logs_*/`. Everything in this tree is
committed and versioned. `model_line_summary.py` only aggregates
`corridor_*.csv` at the parent level, so the top level always reflects the
current record while this archive keeps the full history reachable in the
working tree (not just git history).

## Honest accounting — files deleted BEFORE this policy existed

The following six artifact sets were removed with `rm` before the
store-and-version policy was adopted (during the 09:29–09:49Z corridor
debugging pass). They were **never committed to git** and are therefore not
recoverable as files. This deletion was a mistake in process. Their entire
scientific content — the ERROR rows and full tracebacks — is preserved
verbatim in:

- the experiment repo commit messages `89fcf72`, `97f9981`, `deac146`
  (each quotes the traceback that produced the rows), and
- `archive/logs_20260920/` raw logs for the runs that reached execution.

| Deleted artifact | What it contained | Where its content survives |
|---|---|---|
| `corridor_epoch2_brain_19pt_20260920T092935Z.*` | 19 ERROR rows: `TypeError: 'Function' object is not callable` | commit `89fcf72` message |
| `corridor_tph_19pt_20260920T092943Z.*` | 19 ERROR rows: same call-path failure | commit `89fcf72` message |
| `corridor_qstep_19pt_20260920T092950Z.*` | 19 ERROR rows: same call-path failure | commit `89fcf72` message |
| `corridor_epoch2_brain_smoke_20260920T094038Z.*` | 1 ERROR row: `AttributeError: 'Function' object has no attribute 'fn'` | commit `89fcf72` message; `logs_20260920/smoke_epoch2.log` |
| `corridor_epoch2_brain_smoke_20260920T094339Z.*` | 1 ERROR row: `KeyError: 'finite'` (gate indexing bug) | commit `97f9981` message; `logs_20260920/smoke_epoch2_v2.log` |
| `corridor_tph_19pt_20260920T094926Z.*` | 19 ERROR rows: `AttributeError: 'TPHForCausalLM' object has no attribute 'model'` | commit `deac146` message |

The /tmp console logs of the 09:29Z failed loop were overwritten by the
relaunch; the tracebacks above are the complete information those logs held
(beyond standard Modal startup banners).

## Layout

- `logs_20260920/` — raw stdout logs of every smoke / corridor / seed-verification
  run of 2026-09-20, copied from /tmp (volatile) so they are versioned.
- `superseded/` — superseded CSV/JSON artifact sets, moved (never deleted)
  out of the top-level glob when a newer run of the same experiment replaces
  them. Each keeps its original filename (run-ID timestamped).
