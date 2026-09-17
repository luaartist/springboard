# Integrated brain trials — 2026-09-17

## Goal and authorization
User requested a broad Modal-first experiment, learning from failures rather than limiting work to tensor slices. Keep scripts, source snapshots, logs and interpretations in durable project directories. No user-created temporary files. Weights remain on existing Modal volumes; no replacement checkpoints.

## Source/history review
Grok file listing was used on:
- /home/ai-conceptions/workspace/torchlean4physics_128_study
- /home/ai-conceptions/workspace/torchlean4physics_128_study/scripts
- /home/ai-conceptions/workspace/torchlean4physics_128_study/results
- /home/ai-conceptions/workspace/torchlean4physics_128_study/model_registry/Model_5/PsiBore_Core

Source copies downloaded from 156_epoch2 are retained at /home/ai-conceptions/workspace/springboard/reference/156_epoch2 (six source/manifest files; no weights).
The local coupled-layer runner explicitly uses one projection and one folder layer. It is not reused as a full brain inference runtime.
156_epoch2/model.py contains QuantumEnhancedTransformer and SwarmBridgedModel, plus a permissive loader that disables speech. The new runner instantiates classes directly and rejects missing active parameters rather than using that loader's random fallbacks.

## Attempt A: direct binding diagnostic
Script: /home/ai-conceptions/workspace/springboard/modal_epoch2_direct_forward.py
Log: /home/ai-conceptions/workspace/springboard/runs/epoch2_direct_forward/launch_20260917.log
App: ap-uRZJOScmunxtA6ugGJiqSL
L40S, 16 GiB requested host memory, 600-second function timeout, one container, retries=0.
Attempts Epoch_2 checkpoint against hybrid_model.py defaults with strict loading; full depth only if binding succeeds.
Last observed at creation of this record: image built, zero Modal tasks, no model result. Queue/startup time is not necessarily bounded by the function execution timeout.

## Attempt B: broad integration experiment
Script: /home/ai-conceptions/workspace/springboard/modal_brain_integrated_trial.py
Log: /home/ai-conceptions/workspace/springboard/runs/integrated_brain/launch_20260917.log
H100, 64 GiB requested host memory, 3600-second function timeout, one container, retries=0.
Remote durable results: Quantum_PT volume, /telemetry/springboard/<run_id>.
Local request/launcher snapshot/report: /home/ai-conceptions/workspace/springboard/runs/integrated_brain/<run_id>.

Stages, independently recording exact exceptions:
1. All 400 trees at 156 sites, three seeds; retain inputs and individual responses.
2. Full-depth candidates for Epoch_2 and stitched_model, requiring active checkpoint coverage.
3. Existing trained bridge using base checkpoint, TPH checkpoint and swarm adapters. Three seeds × 156 arithmetic examples × four coordinate conditions: saved, zero, tree-derived, cyclically shifted tree-derived. Hook block execution counts and available speech side branches.
4. Every discovered TPH checkpoint: full token-to-logit forward plus speech branches; per-checkpoint JSONL diagnostics and periodic committed progress. Seeds rotate between checkpoints (not a full seed factorial).
5. Mesh shard schema: metadata only. No executable architecture is bound; never counted as inference.

## Interpretation constraints
- Execution is not evidence of brain capability, consciousness or particle physics.
- Tree inputs are synthetic, not EEG-calibrated; tree-to-coordinate projection is explicitly untrained.
- Supplied bridge attention has no causal mask: teacher-forced scores can leak answer information and are not generation accuracy.
- Speech tensors are numerical outputs, not established intelligible speech.
- Missing temporal_weights buffer is allowed only because it is unused by the supplied forward. Missing active parameters fail binding.
- No recurrent site coupling or full mesh integration is claimed. Overall status remains INCOMPLETE_SYSTEM.
- Artifact names and sizes alone do not establish architecture compatibility. Source SHA-256 values and binding differences are captured remotely.

## Results
Completed baseline: /home/ai-conceptions/workspace/springboard/runs/integrated_brain/20260917T121607Z_9d8a9c7f/report.json.
- TPH: 1,667 discovered and executed, zero failures and zero nonfinite results; about 1,209.81 seconds for that stage. This was independent checkpoint execution, not a recurrent full-line system.
- Trees executed; Epoch_2 and stitched candidates failed; original bridge stage failed; mesh remained ARCHITECTURE_BINDING_REQUIRED. Overall INCOMPLETE_SYSTEM.
- Stitched failure was the launcher constructing 720 outputs for a 729-output checkpoint. It remains unfixed in that historical launcher.
- Bridge failure was requiring unused tph.output_projection.weight. The separate bridge probe subsequently executed with checkpoint-backed active parameters. Epoch_2 architecture mapping remains unresolved.

## Follow-up: native-output measurement and limited recurrent coordinator
- Native-shape probe: app ap-uHsvYMPC05OVoZ4ioywhBP. Result: /home/ai-conceptions/workspace/springboard/runs/output_shapes/20260917T131315831625Z/result.json.
- Bridge logits [1, 7, 15], TPH logits [1, 8, 1000], both finite float32. The previous 16-wide claim came from a sliced vector and was incorrect. No shared vocabulary semantics are established.
- Connected run: app ap-3hDd8HhkuMRfHUrUPHliOy; /home/ai-conceptions/workspace/springboard/runs/symbiotic_loop/20260917T131515024272Z_connected/result.json. Completed three steps at 156 sites, 62,400 tree calls per step; separate full-width bridge/TPH channels; TPH speech module calls observed on layers 3 and 4.
- Source SHA-256: 3d31ea96466fb481a17c8a0eff4c95302cd59dd2b1b9518dd74f742257dee245; current runner verified identical to the executed launcher snapshot.
- State delta RMS by step: 0.3109605333, 0.4539350240, 0.6115198394. Clipped fraction zero throughout. These are coordinator dynamics, not capability scores.
- Coordinator connections are explicitly experimental (RF-minus-Extra scalar messages, ring adjacency, channel-mean feedback, numerical token encoding, clipping). They are not the recovered tree application pipeline or original brain architecture.
- Still INCOMPLETE_SYSTEM: only three TPH checkpoints in this loop, one bridge, no duplicated backbones or mesh, no speech feedback. Filename scheduling does not establish temporal checkpoint semantics.
- Per-step raw arrays and full-width persistent channels saved to Quantum_PT under /telemetry/springboard/symbiotic_loop/98bbdc712a0a4cacb947714eff4c1108. The remote report is committed after each step; its last committed status may remain RUNNING because the historical runner does not commit after setting final status. The local returned result records EXECUTED.
- Existing and expanded local tests passed; expanded test directly invokes the production coordinator with 15/1000 and 15/7 widths, recurrence, controls, perturbation, invalid condition, and width-change rejection.
