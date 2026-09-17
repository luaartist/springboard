# Springboard — Local Work Checklist

Purpose: maintain progress through small reversible changes and durable check-ins.
Unchecked items are planned work, not claims of completion.

## Working rules

- Continue agreed local work without requesting permission at every checkbox.
- Check in at milestone/session boundaries; record blockers and continue independent work.
- Pause for unexpected user changes, destructive actions, unclear scope, cloud spending or publication outside authorization.
- No automatic GitHub pushes, Modal uploads/jobs, IBM jobs, or credential sharing.
- Preserve the verified trees during array/coupling experiments.
- Separate hypotheses, source observations, and measured results.
- Retain promising unverified ideas on a back-burner list with a proposed test.

## 1. Local recovery baseline

- [x] Establish local Git history; checklist-only recovery point: ead4fab.
- [x] Review ignore rules for environments, credentials, caches, generated data and large artifacts (.gitignore).
- [x] Capture reviewed working code/configuration in a separate baseline commit (3d8d8eb).
- [x] Record model size/hash; decide artifact policy before committing the 97 MB model (models/MODEL_MANIFEST.md).
- [x] Create a local experiment branch and make small focused commits (experiment/vessel-alpha-tree-array).
- [ ] Arrange independent backup; same-disk Git cannot protect against disk failure.

Git protects only captured content. A checklist-only commit does NOT back up the model,
evidence, runs or other untracked files. Avoid broad staging and destructive cleanup.

## 2. Bounded source trail

- [x] Inspect canonical TPH swarm plan and 156-node rationale.
- [x] Inspect Modal/Ray actor and Qiskit comparison source.
- [x] Distinguish separate eight-qubit simulations from one coupled 156-site lattice.
- [x] Read installed Grok CLI help before attempting file operations.
- [x] Locate documented Grok file-write functionality; verified live (see 2026-09-17 check-in).
- [ ] Maintain an index of absolute source paths, roles, limitations and evidence links.
- [ ] Keep speculative spiral/physics mappings deferred until a testable bridge exists.

## 3. Tree-array mathematical contract

- [x] Define X[plane, site, step, feature] with 100 feature slots.
- [x] Define Y[plane, site, step, tree] with 400 individual responses.
- [x] Record numeric tree order and RF/ExtraTrees family membership.
- [x] Separate site-specific persistent state from shared immutable model code.
- [x] Specify trigger, silence, adjacency, response projection and next-state update.
- [x] Label synthetic experiments separately from original EEG feature semantics.
- [x] Preserve individual responses; treat mean reduction as experimental until verified.
- [x] Use Wolfram for dimension checks, invariants, toy cases and boundedness assumptions.
- [x] Account for threshold discontinuities; do not assume smooth tree dynamics.

## 4. Small local validation first

- [x] Implement a tiny CPU baseline with fixed seeds and explicit configuration.
- [x] Test shapes, ordering, finite outputs and deterministic repetition.
- [x] Test zero coupling and no external trigger as separate controls.
- [x] Compare a localized intervention with coupling disabled and enabled.
- [x] Record propagation, not just identical-output agreement.
- [x] Control gate randomness independently of model differences.
- [x] Fail explicitly on missing dependencies; reject fabricated fidelity and silent fallbacks.
- [x] Record actual commands, outcomes, limitations and artifact paths.

## 5. Quimb / Ray / Qiskit / Modal gates

- [ ] Specify encoding and normalization before claiming quantum-state semantics.
- [ ] Compare small quimb cases with dense references; measure truncation error.
- [ ] Verify Qiskit bit ordering and probability conventions on matching circuits.
- [ ] Add Ray after local correctness; bound resources and define state ownership.
- [ ] Define one-volume namespaces for model identity, plane/site state, config and runs.
- [ ] Specify persistence, writer ownership and synchronization; storage is not coupling.
- [ ] Verify remote artifact identity before deployment; upload history is not a fresh checksum.
- [ ] Record resource estimates and obtain agreement before paid compute/hardware jobs.

## 6. Promotion to the delivery repository

- [ ] Review experiment diff/tests; preserve losing experiments locally.
- [ ] Identify delivery repository and branch explicitly.
- [ ] Review dependencies, secrets, generated files and model storage policy.
- [ ] Transfer selected files/commits, not the entire scratch history by default.
- [ ] Validate in the delivery checkout; record source/destination commit IDs.
- [ ] Push only when authorized; record the promoted artifact manifest.

## End-of-session check-in template

Append dated entries. Annotate corrections rather than erasing earlier results.

- Date / milestone / branch:
- Files changed (absolute paths):
- Checks actually executed and outcomes:
- Evidence / run records:
- Commit / recovery point:
- Not tested / unresolved assumptions:
- Blockers and independent work that can continue:
- Next concrete action:
- Cloud jobs / uploads / pushes performed:

## Check-in — 2026-09-17 — Local checklist

- Scope: checklist creation only; no model changes or research expansion.
- File: /home/ai-conceptions/workspace/springboard/CHECKLIST.md
- Grok help: exit 0; exposes --config, --development and --help, not file-write syntax.
- Help output: /tmp/springboard-grok-help-checklist.txt (temporary, not durable evidence).
- Creation uses the local editor rather than an undocumented Grok command.
- Local Git initialized at /home/ai-conceptions/workspace/springboard; repository root verified. No remote configured at inspection.
- Checklist-only recovery commit will be identifiable by subject: docs: establish local experiment checklist.
- Final commit ID and validation outcome are reported in the task handoff; working-code/model baseline remains pending.
- Next action: review ignore rules and choose the working-code baseline.
- Model/cloud execution, uploads and pushes: none for this task.

### Completion annotation — 2026-09-17

- Baseline committed locally on main: ead4fab (docs: establish local experiment checklist).
- Baseline validation: git diff --cached --check passed; commit contained only CHECKLIST.md (106 lines).
- Saved checklist read back successfully after resumption; recovery checkbox updated above.
- Remaining baseline work: ignore-rule review and explicit selection of code/model artifacts. Existing untracked files are not backed up by this commit.
- This annotation is a follow-up documentation change, not a model or experiment execution result.

## Check-in — 2026-09-17 — Grok CLI file operations verified

- Reference followed: /home/ai-conceptions/workspace/vessel-production/Prologue/000/GROK_COMMANDS_REFERENCE.md
- grok-dev = shell function piping the safe word into Grok_Research_Tool/publish_out_vm/GrokCLI.
- Verified live, exit 0: `grok-dev grok files --path [dir] --operation list` (16 files listed in torchlean4physics_128_study/results).
- Verified live, exit 0: `grok-dev grok write --path [file] --content [text]` and `--append`.
- Evidence file: /home/ai-conceptions/workspace/springboard/evidence/grok-write-append-test.txt (86 bytes, write + append).
- Structured writes: append concatenates without a newline; end each --content with \n for separated sections.
- No model execution, cloud jobs, uploads or pushes in this check-in.

## Check-in — 2026-09-17 — First live firing of local entry points

- 400-tree harness fired: `python3 -B crossfire_harness.py`; exit 0; checks passed:
  expected_tree_counts, all_outputs_finite, identical_aliases_match_exactly, deterministic_repeat.
- New run record: /home/ai-conceptions/workspace/springboard/runs/run_20260917T104939Z_seed7_perturb_f4.json.
- Epoch2/TPH coupling script fired and failed as predicted: exit 1, FileNotFoundError on
  Model_5/safetensor_output/model.safetensors. Clean failure, no fabricated output.
- Command logs (temporary): /tmp/harness_run_20260917.log, /tmp/coupling_run_20260917.log.
- No GPU, no Modal/IBM jobs, no uploads or pushes.

## Check-in — 2026-09-17 — Tree-Array Contract & Verification

- Date / milestone / branch: 2026-09-17 / tree-array contract & baseline / branch: experiment/vessel-alpha-tree-array
- Files changed (absolute paths):
  - /home/ai-conceptions/workspace/springboard/.gitignore (new)
  - /home/ai-conceptions/workspace/springboard/models/MODEL_MANIFEST.md (new)
  - /home/ai-conceptions/workspace/springboard/runs/.gitkeep (new)
  - /home/ai-conceptions/workspace/springboard/tree_array_contract.py (new)
  - /home/ai-conceptions/workspace/springboard/evidence/contract-verification-20260917.log (new)
  - /home/ai-conceptions/workspace/springboard/CHECKLIST.md (updated)
- Checks actually executed and outcomes:
  - WolframLanguageEvaluator: verified tensor dimensions {1, 4, 100}, {1, 4, 400}, {1, 4, 16}, {4, 4} and spectral radius = 1.
  - tree_array_contract.py verification:
    - tree_catalog_400_exact: true (200 RF + 200 ExtraTrees)
    - all_outputs_finite: true
    - zero_coupling_independence_passed: true (A=0 proves site 0 intervention does not propagate to site 1)
    - coupled_propagation_observed: true (A[1,0]=0.5 propagates message to site 1)
    - deterministic_repeat_passed: true (identical seed reproduces exact responses and messages)
- Evidence / run records:
  - /home/ai-conceptions/workspace/springboard/evidence/contract-verification-20260917.log
  - /home/ai-conceptions/workspace/springboard/models/MODEL_MANIFEST.md
- Commits / recovery points:
  - bba6598 (build: define ignore rules and model artifact policy manifest)
  - 3d8d8eb (feat: capture working crossfire harness, aliases, and decision logic baseline)
- Not tested / unresolved assumptions:
  - Original competition feature meanings remain unresolved (current tests use synthetic vectors with bounds).
  - Multi-plane context configurations deferred until single-plane dynamics characterized.
- Blockers and independent work that can continue:
  - None. Ready for multi-step trajectory simulations and persistence.
- Next concrete action:
  - Characterize multi-step trajectory simulations (relaxation / attractors across cyclic and grid topologies) and persist structured run artifacts under runs/.
- Cloud jobs / uploads / pushes performed: None.

