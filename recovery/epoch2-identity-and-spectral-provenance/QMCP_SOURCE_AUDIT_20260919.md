# QMCP Source Audit — Classification of Endpoints and Functions
**Date**: 2026-09-19  
**Scope**: `quantum-mesh/00_qmcp-server/` (core JS + supporting Python adapters)  
**Goal**: Classify every major path as one of:
- `RECOVERED_NEURAL_FORWARD` — actual learned model forward (weights loaded + executed)
- `RUNTIME_ORCHESTRATION` — routes, coordinates, or transports work to other components
- `CONTROL_OR_TELEMETRY` — monitoring, safety, validation, heartbeats, metrics
- `SYNTHETIC_OR_PLACEHOLDER` — Math.random, stubs, fake signatures, demo data
- `UNRESOLVED` — needs deeper inspection or external component

**Directive reminder**: This is read-only source classification. No integration, no weight mutation, no "baking". Porter-Thomas and bridge binding audits run in parallel and are independent gates.

---

## 1. Executive Summary

**Core finding**: The QMCP server (server.js + quantum-state-manager.js + qmcp-protocol.js) is **primarily a coordination, state-sharing, and orchestration layer**. It does **not** contain a recovered neural forward pass for the documented `/qmcp/forward` endpoint.

- No code path matches `POST /qmcp/forward` that loads weights and runs a model forward.
- `TPH_STATE_SHARE` is state transport + simple statistical consistency check (not a neural forward).
- Many protocol utilities are synthetic (Math.random signatures, placeholder entropy, etc.).
- Real model files exist on disk (`models/tph/*.pth`, `models/eeg/*.pkl`) but are **not loaded or executed** by the Node server.
- Some Python adapters (`eeg_particle_adapter.py`) do perform real tree-based prediction, but they are not wired into the QMCP server message loop.
- Distributed compute (`modules/distributed-compute.js`) is a task router that delegates execution to external workers.

**Classification distribution (core paths)**:
- RECOVERED_NEURAL_FORWARD: 0 (in the JS server)
- RUNTIME_ORCHESTRATION: many (routing, state sharing, task distribution)
- CONTROL_OR_TELEMETRY: many (heartbeat, safety, LHC validation, metrics)
- SYNTHETIC_OR_PLACEHOLDER: several (quantum signatures, entropy deltas, simulated state in trackers)
- UNRESOLVED: a few (worker operation execution lives on remote workers; exact behavior depends on what the worker client actually runs)

---

## 2. Message Routing Table (server.js:routeMessage)

| Message Type | Handler | Classification | Notes |
|--------------|---------|----------------|-------|
| `heartbeat` | `handleHeartbeat` | CONTROL_OR_TELEMETRY | Metrics + liveness only. No model. |
| `parameter_sync` | `handleParameterSync` → `stateManager.updateGlobalParameters` | RUNTIME_ORCHESTRATION | Merge + conflict detection + broadcast. No weights. |
| `tph_state_share` | `handleTPHStateShare` → `stateManager.updateTPHState` | RUNTIME_ORCHESTRATION + CONTROL_OR_TELEMETRY | Stores payload, runs simple avg/deviation check, sends to neighbors. **Not a neural forward**. |
| `dynamicflux_safety` | `handleDynamicFluxSafety` → `updateFluxState` | CONTROL_OR_TELEMETRY | Deviation monitoring + safety broadcast. |
| `flavor_slice_marker` | `handleFlavorSliceMarker` | RUNTIME_ORCHESTRATION | Marker coordination + neighbor propagation. |
| `time_reversal_sync` | `handleTimeReversalSync` | RUNTIME_ORCHESTRATION | Time state propagation. |
| `quantum_mesh_update` | `handleQuantumMeshUpdate` | RUNTIME_ORCHESTRATION | Topology/state update routing. |
| `emergency_shutdown` | `handleEmergencyShutdown` | CONTROL_OR_TELEMETRY | Triggers safety protocol. |
| `state_request` / `state_response` | `handleStateRequest` / `handleStateResponse` | CONTROL_OR_TELEMETRY | Query + response for global/neighbor/mesh segment state. |
| `lhc_check_in` / `lhc_validate` / `lhc_check_out` (extended) | LHCValidationService | CONTROL_OR_TELEMETRY | Yang-Mills correction + validation queue. Uses `Math.random()` for IDs. |

**Key absence**: No handler for a `forward`, `neural_forward`, `run_forward`, or `qmcp_forward` message type in the switch.

---

## 3. TPH Path Deep Dive (the most "model-like" surface)

**Entry**: `server.js:311`
```js
handleTPHStateShare(message, sourceInstanceId) {
  const { tphState, stateType } = message.payload;
  this.stateManager.updateTPHState(sourceInstanceId, tphState, stateType);
}
```

**quantum-state-manager.js:137**
```js
updateTPHState(instanceId, tphState, stateType) {
  this.state.tphStates.set(instanceId, { ...tphState, lastUpdate: Date.now(), stateType });
  this.validateTPHConsistency();
  ... send to neighbors ...
}
```

**validateTPHConsistency + calculateTPHDeviation (live code, lines ~154-206)**:
- Computes simple arithmetic mean across numeric fields.
- Euclidean deviation: `sqrt(sum((s - avg)^2)) / |avg|`.
- **No weight loading, no matrix multiply, no activation, no tree traversal.**
- Contrast: `RESEARCH_MAPPING/quantum-state-manager-FIXED.js` and `neural-weight-loader.js` contain the intended real neural version using NPY weights. Those are **not** the files loaded at runtime in the main tree.

**Classification for TPH path in current server**: `RUNTIME_ORCHESTRATION` (state transport + lightweight consistency telemetry). The "TPH" name refers to the payload semantic, not an executed model.

**Models on disk**:
- `models/tph/tph_model_k8s_20250804_193056.pth` (18 MB)
- `models/eeg/competition_winning_ensemble.pkl` (61 MB)
- These are **never `require()`d or loaded** by server.js, quantum-state-manager.js, or connection-pool.js.

---

## 4. Protocol Utilities (qmcp-protocol.js)

| Function | Classification | Evidence |
|----------|----------------|----------|
| `generateQuantumSignature(state)` | SYNTHETIC_OR_PLACEHOLDER | Returns `quantum_sig_${Date.now()}_${Math.random()...}` |
| `generateSymbolicReferences(markers)` | SYNTHETIC_OR_PLACEHOLDER | Placeholder comment + trivial return |
| `calculateEntropyDelta(timeState)` | SYNTHETIC_OR_PLACEHOLDER | `forwardEntropy - reverseEntropy` (no actual computation) |
| `generateShutdownSequence`, `generateRecoveryPlan` | SYNTHETIC_OR_PLACEHOLDER | Placeholder comments |
| `generateChecksum` | CONTROL_OR_TELEMETRY (weak) | Simple (non-crypto) checksum for framing integrity |

**Message factories** themselves are clean data containers — classification applies to the utility functions they call.

---

## 5. Other Notable Files

### distributed-compute.js
- Task submit / queue / assign / result collection.
- Delegates actual work to registered workers via WebSocket.
- **Classification**: `RUNTIME_ORCHESTRATION`.
- No model loading here; operations are named strings sent to workers.

### lhc_validation_service.js
- Check-in / validate / check-out with Yang-Mills κ correction.
- Uses `Math.random()` for validation IDs.
- **Classification**: `CONTROL_OR_TELEMETRY` (with synthetic ID generation).

### kissing-keyframe-tracker.js (and similar viz helpers)
- Contains `Math.random()` for "simulated state".
- **Classification**: `SYNTHETIC_OR_PLACEHOLDER` (when used for real state).

### eeg_particle_adapter.py (Python, not loaded by Node server)
- Does call real `wolfram_forest.predict()` and `quantum_forest.predict()` (decision trees).
- This is the closest thing to "recovered neural forward" in the broader directory, but it is an **adapter**, not invoked by the QMCP message loop.
- **Classification if wired in**: would be `RECOVERED_NEURAL_FORWARD` (tree-based). Currently: external / not integrated.

### worker_client.py
- Client that connects to `/worker` and executes tasks delegated by the compute manager.
- Actual model execution (if any) would live here or in code the worker spawns.
- From current inspection, the server side does not dictate or load specific weights for these tasks.

---

## 6. Source-Contract Table (Core Paths)

| Path / Symbol | Input Schema (observed) | What it calls / does | Weight file used | Output Schema | Status / Classification |
|---------------|-------------------------|----------------------|------------------|---------------|-------------------------|
| `POST /instance/{id}` (WS connect) | URL path or query `instanceId` | ConnectionPool.addConnection + welcome heartbeat | None | Welcome heartbeat JSON | RUNTIME_ORCHESTRATION |
| `routeMessage` switch | `{type, payload, instanceId}` | Dispatches to typed handlers | None | Side effects + responses | RUNTIME_ORCHESTRATION |
| `handleTPHStateShare` | `{tphState, stateType}` | `stateManager.updateTPHState` + neighbor broadcast | None (payload only) | TPH state echoed to neighbors | RUNTIME_ORCHESTRATION + CONTROL_OR_TELEMETRY |
| `updateTPHState` + `validateTPHConsistency` | Map of numeric fields | Arithmetic mean + Euclidean deviation | None | Updated Map + safety log if deviation high | CONTROL_OR_TELEMETRY (simple stats) |
| `calculateTPHDeviation` (live) | Two plain objects | Sum of squared diffs | None | Scalar deviation | CONTROL_OR_TELEMETRY |
| `generateQuantumSignature` | Any state | `quantum_sig_${ts}_${random}` | None | Synthetic string | SYNTHETIC_OR_PLACEHOLDER |
| `submitTask` (distributed-compute) | `operation, args, kwargs` | Find worker + send task | None (delegated) | Promise of result from worker | RUNTIME_ORCHESTRATION |
| `LHC_CHECK_IN` etc. | Particle data | Yang-Mills correction + queue | None | Validation ID + corrected data | CONTROL_OR_TELEMETRY |
| `models/tph/*.pth` on disk | — | Never loaded by server | — | — | UNRESOLVED (present but unused) |
| `models/eeg/*.pkl` on disk | — | Never loaded by server | — | — | UNRESOLVED (present but unused) |
| `eeg_particle_adapter.py:predict_particle_evolution` | ParticleStateVector + time | `wolfram_forest.predict` (tree) | competition_winning_ensemble.pkl (indirect) | Velocity update | RECOVERED_NEURAL_FORWARD (tree) — but not called from QMCP server |
| `/qmcp/forward` (documented in roadmaps) | — | Does not exist in code | — | — | UNRESOLVED / MISSING |

---

## 7. Implications for "Forward Pass Becomes Weight"

- The server can **receive** state via `TPH_STATE_SHARE` and **propagate** it.
- It can **orchestrate** work via the distributed compute grid.
- It does **not** execute a learned forward that would produce new weights to "bake".
- Any claim that "transient outputs become candidate weight updates" must be implemented **outside** the current server (e.g., in a worker that actually runs a model, then proposes an update via a yet-to-be-defined message, which would then be written to an immutable evidence path only).

Current code has **no weight mutation paths** for the main models.

---

## 8. Recommendations (Audit Perspective)

1. **Add the missing contract**: If `/qmcp/forward` (or equivalent) is intended to be a real neural entry point, it must be implemented (or explicitly documented as delegated to workers) with:
   - Declared weight file + hash
   - Declared forward function
   - Input/output tensor schemas
   - Deterministic execution mode for audit

2. **Replace or label placeholders**:
   - `generateQuantumSignature` should either call real Qiskit/crypto or be renamed `generateSyntheticQuantumSignature` with clear "demo only" marking.

3. **Make the live vs. intended TPH deviation explicit**:
   - The simple Euclidean version is what runs today.
   - The neural NPY version lives in RESEARCH_MAPPING. Decide which is authoritative and wire it (or document the gap).

4. **Model loading audit**:
   - Confirm whether any worker client or external process is supposed to load `tph_model_k8s_*.pth` and `competition_winning_ensemble.pkl`.
   - If yes, add a registration / capability report so the server knows which workers can actually run real forwards.

5. **Sync contract formalization** (as previously requested):
   - For every state type (tph, flux, flavor, time, mesh, parameter), define: schema, producer, consumer, shape, dtype, hash, tolerance, transition rules.

---

## 9. Relation to Epoch 2 / Bridge Work

This audit is independent of the Epoch 2 Porter-Thomas and bridge binding tracks. The QMCP server currently has no knowledge of `quantum_epoch2_master.pt`, `SwarmBridgedModel`, or the 1536↔256 adapter. Any future integration would appear as:
- A new message type or operation name
- A worker capability that can run the bridged forward
- Explicit weight hashes in the contract table

Until then, the server remains a **coordination fabric**, not the forward executor.

---

**Status**: Core JS server audit complete for the listed files. Python adapters noted where relevant but not loaded by the server. No neural forward recovered inside the QMCP message loop.

Next parallel tracks (per prior guidance):
- Run remote Epoch 2 Porter-Thomas on `Epoch_2` volume (raw master only).
- Strict binding audit for Epoch 2 source + checkpoint and TPH source + checkpoint.
- Define explicit sync contracts for the state types that do exist.

All artifacts remain read-only; no weights were loaded, mutated, or merged.
