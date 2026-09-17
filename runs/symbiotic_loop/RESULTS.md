# Modal dynamics results — 2026-09-17

## Verified execution

The current /home/ai-conceptions/workspace/springboard/modal_symbiotic_loop.py matches the completed connected, disconnected, and perturbed launcher snapshots byte-for-byte.
SHA-256: `3d31ea96466fb481a17c8a0eff4c95302cd59dd2b1b9518dd74f742257dee245`.

| Condition | Local result directory under /home/ai-conceptions/workspace/springboard/runs/symbiotic_loop | Status | Step delta RMS (0, 1, 2) | Final site-mean std |
|---|---|---|---|---|
| Connected | /home/ai-conceptions/workspace/springboard/runs/symbiotic_loop/20260917T131515024272Z_connected | EXECUTED | 0.310961, 0.453935, 0.611520 | 0.149211 |
| Disconnected | /home/ai-conceptions/workspace/springboard/runs/symbiotic_loop/20260917T131602450208Z_disconnected | EXECUTED | 0, 0, 0 | 0.028618 |
| Perturbed | /home/ai-conceptions/workspace/springboard/runs/symbiotic_loop/20260917T131603768647Z_perturbed | EXECUTED | 0.310961, 0.453951, 0.611458 | 0.149213 |

Each completed condition executed three steps, 156 sites, 400 trees/site: 187,200 tree evaluations, 468 site-level bridge forwards, and three batched TPH forwards. TPH speech modules on layers 3 and 4 executed at every step. Native last-position output widths are 15 (bridge) and 1,000 (TPH), retained in separate state channels. No clipping occurred in any of the three completed conditions. Input/output finite guards passed. Perturbed step 0 matched connected exactly; adding 0.1 to site 0 feature 0 before step 1 produced small differences in later messages and state metrics, while bridge-logit RMS remained identical at reported precision.

Connected mean absolute ring message: 0.194105, 0.237895, 0.295491. Disconnected messages: zero. The disconnected feature-state delta is zero by construction: all state-driving links are disabled; internal observer channels still accumulate outputs. Saved bridge coordinates and selected TPH checkpoint change with step even in the control. Thus this is not evidence of autonomous stability or a causal decomposition of individual components.

## Scope and interpretation

**Overall INCOMPLETE_SYSTEM.** This is a limited experimental coordinator, not the approved full brain. Only three of 1,667 TPH checkpoints participate in this loop, with one bridge and no duplicated backbones, Epoch_2 binding, or executable mesh. TPH speech is called but not fed back. Filename scheduling is not verified temporal semantics.

Tree functions are unchanged and all 400 are called. Original tree preprocessing/application aggregation has NOT been recovered. Ring links, RF-minus-Extra messages, channel means, numeric token encoding, synthetic initial inputs and clipping are experimental boundary rules. Means cross the boundary; raw individual tree outputs and full-width model output channels are retained. They are not checkpoint-trained connections.

No prediction, emergence, consciousness, or long-term stability claim follows from three finite steps. The teacher-forced bridge probe always predicted token 2 at scored answer positions, so incidental correct digits do not establish task correlation.

## Separate component evidence (not directly comparable conditions)

- Bridge probe EXECUTED: /home/ai-conceptions/workspace/springboard/runs/bridge_probe/20260917T124618218432Z/result.json. Three finite forwards; logits RMS 5.234818, 5.215770, 5.223703. Prompt lengths differ from loop inputs.
- Integrated baseline INCOMPLETE_SYSTEM: /home/ai-conceptions/workspace/springboard/runs/integrated_brain/20260917T121607Z_9d8a9c7f/report.json. All 1,667 TPH checkpoints executed independently, zero failed/nonfinite. Trees executed. Epoch_2 binding, stitched launcher head, original bridge loader and mesh integration did not execute successfully.
- Native shape measurement: /home/ai-conceptions/workspace/springboard/runs/output_shapes/20260917T131315831625Z/result.json. Bridge [1,7,15], TPH [1,8,1000], both float32 and finite. The earlier 16-wide TPH claim was a slicing mistake.

## Persistence and verification

Each loop step commits raw arrays to Quantum_PT under /telemetry/springboard/symbiotic_loop/<remote_run_id>; remote IDs are recorded in each local result.json. Local results contain final EXECUTED status. Known persistence defect in the frozen runner: the remote result is not committed again after final status is assigned, so its last committed status may read RUNNING despite completed arrays. Failure results also lack a final remote commit. This defect is documented, not silently patched after source verification.

Local checks passed: /home/ai-conceptions/workspace/springboard/tests/test_key_resolution.py and /home/ai-conceptions/workspace/springboard/tests/test_symbiotic_loop.py. The latter calls the exact production coordinator with mock outputs of widths 15/1000 and 15/7, checks recurrence, controls, perturbation, invalid condition, and rejection of changing channel widths. Mock outputs are used only in tests, never remote model runs.
