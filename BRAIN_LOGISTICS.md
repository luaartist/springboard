# Brain Logistics — vessel-alpha

2026-09-17 | Local design map, not a deployment manifest.
“Brain” means the experimental computational system, not demonstrated biological cognition.
EXISTS = inspected code/artifact; PROPOSED = not built for this ensemble; REFERENCE = related work.

## Signal map

```text
Run configuration / seeds / limits [PROPOSED]
                 |
                 v
Trigger -> Input adapter -> Site inputs [PROPOSED multi-site layer]
                                 |
Fixed tree model [EXISTS] --------+
                                 v
                    400-tree evaluation [EXISTS]
                                 |
                                 v
                    Full response array [PROPOSED]
                          /                \
                         v                  v
                    Observables       Coupling messages
                         |              [PROPOSED]
                         |                  |
                         |            Next-state rule
                         |                  |
                         |             Site memory
                         |                  |
                         |             next inputs
                         v
                 Recorder / checkpoints [PROPOSED extension]
                 config, inputs, state, outputs, errors, hashes
                         |
                    inspection / later UI

Coordinator: clock, snapshots, scheduling, limits and recovery.
Side lab: Wolfram mathematics; quimb encoding; Qiskit comparisons.
Execution: local CPU reference -> bounded Ray -> Modal later.
```

## Inventory

| Part | Status / boundary |
|---|---|
| Model | EXISTS: 97,054,705-byte source, RF 200 + ExtraTrees 200; keep fixed |
| Local harness | EXISTS: synthetic 100-input vector, tree calls, perturbation, JSON runs |
| Mean reducer | EXISTS: experimental; original competition aggregation unresolved |
| all_trees_copy | EXISTS: same functions selected again, not independent state |
| Original EEG adapter | Unresolved; do not invent meanings for feature slots |
| Site/plane bank | PROPOSED: independent persistent state and input mapping |
| Coupling operator | PROPOSED: explicit graph, messages and next-state rule |
| Checkpointing | PROPOSED: beyond the current run JSON files |
| 156-TPH Ray/quimb | REFERENCE: separate small circuits are not one coupled lattice |
| Modal artifact | Historical upload evidence; no fresh remote checksum in this task |
| DynamicFlux / Go / UI / Lean / locker | REFERENCE: wider architecture, not verified tree integration |

## Mathematical interfaces — proposed

Plane p = named context/configuration, not a physical-dimension claim.
Site s = independent state, not necessarily another process or model file.
Step t = logical time. Feature k = one of 100 inputs. Tree j = one of 400 functions.
Record exact numeric tree ordering and family membership.

Y[p,s,t,j] = f_j(X[p,s,t,:]).
Preserve all responses before reduction; [2 families, 200 trees] is a reindexing.

Let Z be site state, U external input, A directed connectivity, and P projection:

X[p,s,t,:] = E_p(Z[p,s,t], U[p,s,t])
M[p,s,t] = sum_(q,r) A[(p,s),(q,r)] * P_q(Y[q,r,t,:])
Z[p,s,t+1] = Phi_p(Z[p,s,t], U[p,s,t], M[p,s,t])

E/P/Phi, dimensions, units and bounds still need specification and tests.
Synthetic input semantics are not original EEG provenance. Trees have discontinuous thresholds.
Tensor-shaped data alone establishes neither entanglement nor learning.

## Clock, ownership and recovery — proposed

1. Validate model identity, config, input shape, seeds and limits.
2. Freeze snapshot t; evaluate all sites against that snapshot.
3. Compute messages from step-t outputs, never partially updated neighbors.
4. Compute next state and observables; reject invalid/nonfinite values explicitly.
5. One recorder persists a complete step before marking its checkpoint complete.
6. Advance only after successful recording; preserve failure diagnostics.

Key results by (run ID, step, plane, site). Retries must not duplicate committed results.
Resume from the last complete checkpoint with matching model/config and random-generator state.
Configuration changes create new run lineage. Test synchronization before multi-container use.

## Memory and placement

- Fixed model: canonical artifact; processes may still load separate in-memory copies.
- Working memory: per-site state, inputs and messages; coordinator-owned initially.
- Response memory: full tree vectors; bounded buffers plus durable recording.
- Persistent memory: configurations, checkpoints and evidence, not automatically learned weights.
- One volume: namespace by run/plane/site; storage is not a coupling mechanism or live message bus.
- Ray: later scheduling and state ownership, not the mathematics of interaction.
- Git: reviewed code/docs/config; model and generated artifacts need their own backup policy.

## First experiment and later connections

Start with one plane, two sites, CPU and fixed seeds; add cross-plane edges after controls pass.
Compare no trigger, trigger with zero coupling, and the same trigger with coupling enabled.
Define silence separately as absent input, unchanged responses, or halted scheduling.
Measure intervention propagation; identical outputs alone are not evidence of coupling.

Wolfram: dimensions, invariants, toy cases and boundedness assumptions.
Quimb: explicit encoding, normalization, dense-reference and truncation tests.
Qiskit: matching circuits and bit ordering; control randomness and disallow constant fallback fidelity.
Ray/Modal: scale after local correctness and agreement on resource limits.

## Source anchors

- Model: /home/ai-conceptions/workspace/springboard/models/grok_400_trees.py
- Harness: /home/ai-conceptions/workspace/springboard/crossfire_harness.py
- Workflow: /home/ai-conceptions/workspace/springboard/CHECKLIST.md
- Swarm plan: /home/ai-conceptions/workspace/vessel-production/brainstorm/014_TPH_SWARM_IMPLEMENTATION_PLAN_CANONICAL.md
- Site rationale: /home/ai-conceptions/workspace/vessel-production/brainstorm/016_156_QUIMB_SWARM_JUSTIFICATION.md

## Check-in — 2026-09-17

Scope: local logistics map. Prior recovery point: 3ffb0f8.
Next: specify E/P/Phi and two-site acceptance criteria before implementation.
No model changes/execution, cloud jobs, uploads or GitHub pushes.
Existing performance/physics claims in architecture notes are not validated by this map.
Documentation validation and the map commit are reported in the task handoff.

## Callable full-model status — 2026-09-17

The map is a design, not a callable assembly; no single local entry point currently fires
trees + TPH + Epoch2 + speech together. Callable today: the 400-tree harness only.
Research basis found: torchlean4physics_128_study/results/epoch2_tph_coupled_layer_trace_tph_npy.json
records a real [1,1536] Epoch2+TPH+NPY coupled smoke pass (1536 = 6 x 256 adapter), and
epoch2_tph_behavior_probe_tph.json records baseline-vs-coupled behavior (top-k overlap 8/10,
logit cosine 0.9961), explicitly labeled "not trained production fusion".
Registry check this date: TPH_Basis_v001.safetensors present (17,035,980 bytes);
Model_5/ and Model_4/ directories exist but contain no safetensors; quantum-mesh/instances/
instance_000 NPY path missing at its documented root. The Epoch2/speech coupling therefore
cannot fire locally until those artifacts are restored (candidates: Modal volumes Epoch_2 /
156_epoch2, EEG_COMPETITION_BACKUP* archives, 01_Weights).
No inspected source connects the 400-tree ensemble to the Epoch2/TPH/speech stack; wiring
them is a PROPOSED adapter task subject to the same controls as the two-site experiment.
FALSIFICATION_DEFINITIVE.json (2026-06-08) already falsifies particle-physics claims for
that speech model; it remains usable as a coupling component, not as physics evidence.

### Live fire results — 2026-09-17

- 400-tree harness: exit 0; all four checks true; run_20260917T104939Z_seed7_perturb_f4.json written.
- Epoch2/TPH coupling: exit 1, FileNotFoundError on Model_5 safetensors — missing-artifact failure is clean and explicit.
- Verdict: the tree ensemble fires today; full-brain fire awaits Epoch2/Model_5 + NPY artifact restoration.
