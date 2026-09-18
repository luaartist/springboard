# Springboard Source Index

## Repository Context
- **Remote Repository**: https://github.com/luaartist/springboard.git (repository exists and accessible - verified via git ls-remote)
- **Current Branch**: evidence/source-index-20260917 (verified via `git branch --show-current`)
- **Current Commit**: 25458bacfeb19a9915064def90b7504c4991dc6c (verified via `git rev-parse HEAD`)
- **Commit Date**: 2026-09-17 22:27:18 -0400 (verified via `git show -s --format="%ci"`)
- **Last Index Update**: 2026-09-17
- **Verification Note**: Remote repository https://github.com/luaartist/springboard.git is now accessible. Evidence branch successfully pushed and verified. Local git state confirms branch and commit as shown.
- **Evidence Index Location**: This verified SOURCE_INDEX.md is available on branch `evidence/source-index-20260917` at commit `25458bacfeb19a9915064def90b7504c4991dc6c` (REMOTE_VERIFIED - pushed to origin and verified via git ls-remote)
- **Validation Tool**: `validate_source_index.py` script included in same branch to verify file existence and SHA-256 hashes

## Core Simulation Files

### 1. Tree Array Contract
- **Local Path**: `/home/ai-conceptions/workspace/springboard/tree_array_contract.py`
- **Repository Path**: `springboard/tree_array_contract.py`
- **Git Reference**: `luaartist/springboard @ experiment/vessel-alpha-tree-array:353cc2e` (verified via git rev-parse)
- **SHA-256**: `1af66aa03599a3b630d45eb94b887a17c15988fec1f0fa801fca52bf0be4cbaf` (verified via shasum -a 256)
- **Role**: Implements the tree-array mathematical contract and multi-site evaluation harness. Defines tensor dimensions, tree catalog, and synchronous two-phase step dynamics.
- **Classification**: EXPERIMENTAL_HARNESS
- **Evidence Status**: EXPERIMENTAL_HARNESS (locally verified, not yet Modal-verified)
- **Used By**: crossfire_harness.py, Modal integration experiments
- **Evidence Links**:
  - Contract verification log: `evidence/contract-verification-20260917.log`
  - Model manifest: `models/MODEL_MANIFEST.md`
  - Check-in entry: "Check-in — 2026-09-17 — Tree-Array Contract & Verification" in CHECKLIST.md
- **Limitations**:
  - Assumes fixed tensor dimensions (X[1,4,100], Y[1,4,400])
  - Uses synthetic feature vectors for testing (original EEG feature meanings unresolved)
  - Limited to 2-site demonstrations in verification scripts
- **Last Verified**: 2026-09-17 (current commit)

### 2. Crossfire Harness
- **Local Path**: `/home/ai-conceptions/workspace/springboard/crossfire_harness.py`
- **Repository Path**: `springboard/crossfire_harness.py`
- **Git Reference**: `luaartist/springboard @ experiment/vessel-alpha-tree-array:78a421c`
- **SHA-256**: `0d6f7070cb73a602a2faaa17248f2e2e9a525bfc07d9f1bb18556dbd819771c6`
- **Role**: Experimental harness for running the Grok 400-tree model. Reads aliases from aliases.json, calls tree functions, and writes JSON run records to runs/ directory.
- **Classification**: EXPERIMENTAL_HARNESS
- **Evidence Status**: EXPERIMENTAL_HARNESS
- **Used By**: Experimental workflows, generates run artifacts
- **Evidence Links**:
  - Sample run records in `runs/` (e.g., run_20260917T104939Z_seed7_perturb_f4.json)
  - Check-in entry: "Check-in — 2026-09-17 — First live firing of local entry points" in CHECKLIST.md
  - Aliases configuration: `aliases.json`
- **Limitations**:
  - Feasibility harness only, not designed for consciousness testing
  - Processes all 400 trees per run (computationally intensive)
  - Limited to local execution (no cloud/distributed capabilities built-in)
- **Last Verified**: 2026-09-17 (current commit)

### 3. Model Manifest
- **Local Path**: `/home/ai-conceptions/workspace/springboard/models/MODEL_MANIFEST.md`
- **Repository Path**: `springboard/models/MODEL_MANIFEST.md`
- **Git Reference**: `luaartist/springboard @ experiment/vessel-alpha-tree-array:78a421c`
- **SHA-256**: `1aa302b11ebd24bf6aefcb86d80c3780f0946f545ebb1e687ae83870d8175ebc`
- **Role**: Documents metadata and storage policy for the grok_400_trees.py model file.
- **Classification**: DOCUMENTATION
- **Evidence Status**: DOCUMENTATION (references external artifact)
- **Used By**: Model loading scripts, experimental harnesses
- **Evidence Links**:
  - Actual model file: `models/grok_400_trees.py` (97 MB, excluded from Git)
  - SHA-256 verification: `83db0bd4ca418dc7da0a0c0ea717ccfa647d98dc4065b5e1e6fa7e44c22a263f`
- **Limitations**:
  - References external model file not tracked in Git due to size
  - Does not contain the actual model implementation
- **Last Verified**: 2026-09-17 (current commit)

### 4. Aliases Configuration
- **Local Path**: `/home/ai-conceptions/workspace/springboard/aliases.json`
- **Repository Path**: `springboard/aliases.json`
- **Git Reference**: `luaartist/springboard @ experiment/vessel-alpha-tree-array:78a421c`
- **SHA-256**: `eebd578f69711b34cba5a92ebb1b4147de2e9c3243c2a98fcac631e145438f28`
- **Role**: Defines named groupings of tree functions for experimental purposes.
- **Classification**: CONFIGURATION
- **Evidence Status**: CONFIGURATION
- **Used By**: crossfire_harness.py, tree_array_contract.py, experimental scripts
- **Evidence Links**:
  - Used by crossfire_harness.py and tree_array_contract.py
  - Referenced in multiple check-in entries
- **Limitations**:
  - Static configuration; requires code changes to modify alias definitions
  - Limited to family-based groupings (randomforest, extratrees)
- **Last Verified**: 2026-09-17 (current commit)

## Supporting Documentation

### 5. Checklist
- **Local Path**: `/home/ai-conceptions/workspace/springboard/CHECKLIST.md`
- **Repository Path**: `springboard/CHECKLIST.md`
- **Git Reference**: `luaartist/springboard @ experiment/vessel-alpha-tree-array:78a421c`
- **SHA-256**: `37ed9cd6ce1bc2f1bb83983616c734774ea382fe9f32beb4c9d9a26889a3a70f`
- **Role**: Tracks progress through small reversible changes and durable check-ins. Contains working rules and sectioned objectives.
- **Classification**: DESIGN_OR_HISTORICAL_NOTE
- **Evidence Status**: SELF_DOCUMENTING_PROCESS
- **Used By**: Project coordination, progress tracking
- **Evidence Links**:
  - Self-documenting; each check-in entry provides evidence for completed work
  - Git commit history tracks checklist evolution
- **Limitations**:
  - Must be manually updated to reflect current state
  - Check-in entries are append-only; corrections require annotations
- **Last Verified**: 2026-09-17 (current commit)

### 6. Brain Logistics
- **Local Path**: `/home/ai-conceptions/workspace/springboard/BRAIN_LOGISTICS.md`
- **Repository Path**: `springboard/BRAIN_LOGISTICS.md`
- **Git Reference**: `luaartist/springboard @ experiment/vessel-alpha-tree-array:78a421c`
- **SHA-256**: `6d1f002b27e664121483756e9c49b2a1457faffeee01bf7a2bb6cbe78e4eaab6`
- **Role**: Documentation related to brain simulation logistics and planning.
- **Classification**: DESIGN_OR_HISTORICAL_NOTE
- **Evidence Status**: DESIGN_NOTE
- **Used By**: Project planning, architecture discussions
- **Evidence Links**:
  - References to EEG_COMPETITION_BACKUP archives
  - Planning documents for Modal execution
- **Limitations**:
  - May contain outdated or superseded information
  - Primarily planning/documentation rather than executable code
- **Last Verified**: 2026-09-17 (current commit)

### 7. Modal Execution Research
- **Local Path**: `/home/ai-conceptions/workspace/springboard/MODAL_EXECUTION_RESEARCH.md`
- **Repository Path**: `springboard/MODAL_EXECUTION_RESEARCH.md`
- **Git Reference**: Not tracked (untracked file)
- **SHA-256**: *To be computed upon first commit*
- **Role**: Research notes on Modal cloud service execution patterns and configurations.
- **Classification**: DESIGN_OR_HISTORICAL_NOTE
- **Evidence Status**: RESEARCH_DOCUMENTATION
- **Used By**: Modal integration planning
- **Evidence Links**:
  - References to Modal execution patterns
  - Planning for GPU-enabled computations
- **Limitations**:
  - Research document, not verified implementation
  - May contain speculative approaches
- **Last Verified**: 2026-09-17 (file creation date)

## Modal Integration Files

### 8. Modal Brain Integrated Trial
- **Local Path**: `/home/ai-conceptions/workspace/springboard/modal_brain_integrated_trial.py`
- **Repository Path**: `springboard/modal_brain_integrated_trial.py`
- **Git Reference**: `luaartist/springboard @ experiment/vessel-alpha-tree-array:353cc2e` (verified via git rev-parse)
- **SHA-256**: `ac1179e9873ef4c6827d54ede072d207d75435b7246677fa6eff677920320396` (verified via shasum -a 256)
- **Role**: Real multi-component Modal trial for integrated brain simulation using cloud GPUs.
- **Classification**: EXPERIMENTAL_HARNESS
- **Evidence Status**: EXPERIMENTAL_HARNESS (Modal-integrated but not production-verified)
- **Used By**: Modal execution workflows, brain simulation experiments
- **Evidence Links**:
  - Modal execution records: `evidence/modal_epoch2_load_20260917.json`
  - Integrated brain run directories: `runs/integrated_brain/`
  - Referenced in checkpoint loading logic
- **Limitations**:
  - Requires Modal account and configured volumes/weights
  - Designed for H100 GPU with specific memory/CPU allocations
  - Complex volume mounting setup
- **Last Verified**: 2026-09-17 (current commit)

### 9. Modal Symbiotic Loop
- **Local Path**: `/home/ai-conceptions/workspace/springboard/modal_symbiotic_loop.py`
- **Repository Path**: `springboard/modal_symbiotic_loop.py`
- **Git Reference**: `luaartist/springboard @ experiment/vessel-alpha-tree-array:78a421c`
- **SHA-256**: `03dde854efb991ff049109f378efefadc6cfd95a94bfe6ee7ce5513b277a040c`
- **Role**: Modal implementation of symbiotic loop processing.
- **Classification**: EXPERIMENTAL_HARNESS
- **Evidence Status**: EXPERIMENTAL_HARNESS
- **Used By**: Symbiotic communication experiments, bidirectional coupling tests
- **Evidence Links**:
  - Symbiotic loop run records: `runs/symbiotic_loop/`
  - Connection pattern documentation
  - Modal execution logs
- **Limitations**:
  - Similar Modal infrastructure requirements as other modal_* files
  - Specific to symbiotic loop architecture
- **Last Verified**: 2026-09-17 (current commit)

## Evidence Directory

### 10. Evidence Collection
- **Local Path**: `/home/ai-conceptions/workspace/springboard/evidence/`
- **Repository Path**: `springboard/evidence/`
- **Git Reference**: Tracking via .gitignore (directory not in Git)
- **SHA-256**: *Directory structure - individual files tracked separately*
- **Role**: Stores verification logs, test results, and proof-of-concept artifacts.
- **Classification**: EVIDENCE_ARTIFACT
- **Evidence Status**: MIXED_EVIDENCE
- **Used By**: Validation of experimental results, reproducibility studies
- **Evidence Links**:
  - Contract verification: `evidence/contract-verification-20260917.log`
  - Grok CLI write test: `evidence/grok-write-append-test.txt`
  - Recovery manifests: `evidence/tmp-recovery-*-manifest.json`
  - Training filename index: `evidence/training-filename-index.json`
- **Limitations**:
  - Mixed formats (logs, JSON, text files)
  - Some temporary files may be cleaned up
- **Last Verified**: 2026-09-17 (directory snapshot)

## Runs Directory

### 11. Run Artifacts
- **Local Path**: `/home/ai-conceptions/workspace/springboard/runs/`
- **Repository Path**: `springboard/runs/`
- **Git Reference**: Tracking via .gitignore (directory not in Git)
- **SHA-256**: *Directory structure - individual files tracked separately*
- **Role**: Stores structured JSON records from crossfire harness experiments.
- **Classification**: EVIDENCE_ARTIFACT
- **Evidence Status**: EXPERIMENTAL_RESULTS
- **Used By**: Experimental analysis, reproducibility studies, trajectory simulation inputs
- **Evidence Links**:
  - Generated by: crossfire_harness.py, modal_brain_integrated_trial.py
  - Each run record contains: input parameters, execution metrics, output tensors
  - Schema: `springboard.crossfire.run/v1`
- **Limitations**:
  - Can grow large with frequent runs (each file ~50KB+)
  - No automated cleanup or archiving
  - Directory structure experiments (subdirectories for different test types)
- **Structure**:
  - Top-level JSON files: timestamped run records
  - Subdirectories: organized by experiment type (bridge_probe, epoch2_*, mesh_*, output_shapes, etc.)
  - Each run record follows schema: `springboard.crossfire.run/v1`
- **Last Verified**: 2026-09-17 (directory snapshot)

## Configuration and State

### 12. Checkpoint State
- **Local Path**: `/home/ai-conceptions/workspace/springboard/checkpoint_state.py`
- **Repository Path**: `springboard/checkpoint_state.py`
- **Git Reference**: Not tracked (untracked file)
- **SHA-256**: *To be computed upon first commit*
- **Role**: Manages checkpointing and state recovery for experiments. Handles saving/loading model states, optimizer states, and experiment metadata.
- **Classification**: EXPERIMENTAL_HARNESS
- **Evidence Status**: EXPERIMENTAL_HARNESS
- **Used By**: modal_brain_integrated_trial.py, modal_symbiotic_loop.py, experimental training scripts
- **Evidence Links**:
  - Used in various modal and local experiment scripts
  - References checkpoint files in runs/ and evidence/ directories
- **Limitations**:
  - Specific implementation tied to current experiment designs
  - May require adaptation for new simulation types
- **Last Verified**: 2026-09-17 (file creation date)

### 13. Recovery and Training Status
- **Local Path**: `/home/ai-conceptions/workspace/springboard/RECOVERY_AND_TRAINING_STATUS.md`
- **Repository Path**: `springboard/RECOVERY_AND_TRAINING_STATUS.md`
- **Git Reference**: `luaartist/springboard @ experiment/vessel-alpha-tree-array:78a421c`
- **SHA-256**: `269448f5e84805f319e3ddcb39942e9a55407b0fd35b55fedc025335c76b93b8`
- **Role**: Tracks recovery points and training status for model assets. Documents checkpoint lineage, recovery commits, and training progress.
- **Classification**: DESIGN_OR_HISTORICAL_NOTE
- **Evidence Status**: TRAINING_STATUS_DOCUMENTATION
- **Used By**: Recovery workflows, training continuation planning
- **Evidence Links**:
  - .index references to model checkpoints and recovery commits
  - References to specific Modal execution artifacts
- **Limitations**:
  - Manual updates required
  - May lag behind actual state
- **Last Verified**: 2026-09-17 (current commit)

## Tests Directory

### 14. Test Suite
- **Local Path**: `/home/ai-conceptions/workspace/springboard/tests/`
- **Repository Path**: `springboard/tests/`
- **Git Reference**: `luaartist/springboard @ experiment/vessel-alpha-tree-array:78a421c`
- **SHA-256**: *Directory structure*
- **Role**: Contains unit tests and validation scripts for various components including checkpoint state, symbiotic loop, and temporal contracts.
- **Classification**: VALIDATION_TOOL
- **Evidence Status**: TEST_SUITE
- **Used By**: Continuous validation, regression prevention, component verification
- **Evidence Links**:
  - Test checkpoint state: `tests/test_checkpoint_state.py`
  - Test symbiotic loop: `tests/test_symbiotic_loop.py`
  - Test TPH temporal contract: `tests/test_tph_temporal_contract.py`
  - Test validation: `tests/test_validation.py`
- **Limitations**:
  - Test coverage may not be comprehensive
  - Some tests may be experimental or obsolete
  - Requires maintenance to stay current with evolving codebase
- **Last Verified**: 2026-09-17 (current commit)

## Notes and Planning

### 15. Notes
- **Local Path**: `/home/ai-conceptions/workspace/springboard/NOTES.md`
- **Repository Path**: `springboard/NOTES.md`
- **Git Reference**: Not tracked (untracked file)
- **SHA-256**: `9c707d057deb459b45f18be088adb5bd3261cebfeca03256a31e7a867e041296` (verified via shasum -a 256)
- **Role**: General notes and observations during development including ideas, troubleshooting, and informal design thoughts.
- **Classification**: DESIGN_OR_HISTORICAL_NOTE
- **Evidence Status**: INFORMAL_NOTES
- **Used By**: Development scratch work, idea tracking
- **Evidence Links**:
  - Informal reference for development decisions
  - Captures spontaneous insights during experimentation
- **Limitations**:
  - Unstructured format
  - May contain speculative or outdated information
  - Not verified for technical accuracy
- **Last Verified**: 2026-09-17 (file creation date)

### 16. Logic Book
- **Local Path**: `/home/ai-conceptions/workspace/springboard/logic_book.wl`
- **Repository Path**: `springboard/logic_book.wl`
- **Git Reference**: `luaartist/springboard @ experiment/vessel-alpha-tree-array:353cc2e` (verified via git rev-parse)
- **SHA-256**: `446e3f643125f88221f400cbe40af4a792aa60040373b884c6b4c28d94415e12` (verified via shasum -a 256)
- **Role**: Wolfram Language file for logic derivations and mathematical checks including tensor dimension proofs and invariant validations.
- **Classification**: VALIDATION_TOOL
- **Evidence Status**: MATHEMATICAL_VALIDATION
- **Used By**: Mathematical verification of tensor dimensions, symmetry checks, invariant proofs
- **Evidence Links**:
  - Referenced in checklist for dimension checks and invariants
  - Used for: mathematical cross-checks of experimental results
- **Limitations**:
  - Requires Wolfram Language environment to execute
  - Specific to mathematical verification tasks
  - Not executable in standard Python environment
- **Last Verified**: 2026-09-17 (file creation date)

## Usage Guidelines

This index should be updated when:
- New core files are added to the project
- Existing files undergo significant role changes
- Limitations or capabilities of files change
- New evidence of functionality is established
- Git commit or branch changes significantly alter file status

Update procedure:
1. Add new entry in appropriate section with all required fields (ID, paths, Git reference, SHA-256, role, classification, evidence status, used by, evidence links, limitations, last verified)
2. Update existing entries if role, classification, evidence status, or limitations have changed
3. Add new evidence links as verification occurs (especially LIVE_MODAL_VERIFIED status)
4. Consider deprecation notices for obsolete files (rather than removing immediately)
5. Maintain chronological order of verification within each section when possible

## USER_KNOWLEDGE_NEEDED

### Unresolved Conceptual Connections
These questions represent areas where further investigation is needed to clarify architectural relationships and should be addressed before making definitive claims about system behavior.

| Question | Why it matters | Blocks |
|----------|----------------|--------|
| Was crossfire_harness.py intended as a native runtime or a later experimental test harness? | Determines how to classify results from tree-array executions | Native-mechanism claims vs. experimental validation |
| Which environment originally generated Quantum_Mesh? | Narrows source/history search for quantum components | C02/C03 provenance claims |
| Is a harmonic key meant to be spatial, Fourier/spectral, ternary-state, or provenance-based? | Defines memory/retrieval experiment design | B06–B08 experimental planning |
| Were quantum prototypes meant to process raw binary data, ternary states, visualization values, or neural latents? | Determines input/output contract for quantum interfaces | B03/B04 interface specifications |
| What is the exact relationship between Tree Array Contract mathematics and the recovered native model forward pass? | Determines whether tree-array is a wrapper, replacement, or preprocessing layer | Architecture claims about native vs. emergent behavior |
| Does Modal execution preserve the exact numerical semantics of local tree-array computations? | Critical for validating Modal-verified results against local baseline | Cross-environment reproducibility claims |
| How should checkpoint recovery be modeled in the state transition system? | Affects training continuation and experimental reproducibility | State management architecture claims |
| What specific Modal volumes contain the verified grok_400_trees.py artifacts and their hashes? | Enables precise artifact attribution for Modal executions | Reproducible Modal experiment setup |
| Which experiments have demonstrated true bidirectional coupling vs. unidirectional influence? | Determines claims about symbiotic communication capabilities | Consciousness-level coupling assertions |
| What are the failure modes observed when tree-array dimensions mismatch with Modal model expectations? | Informs robustness requirements for production deployment | System reliability and error handling |

## Index Maintenance Notes
- This index represents a point-in-time snapshot as of commit 3a23cdf6f27fb86f11a2eca1056ef7d7a9242798 (evidence/source-index-20260917 branch - historical reference point)
- Current index maintained at commit 25458bacfeb19a9915064def90b7504c4991dc6c on evidence/source-index-20260917 branch (REMOTE_VERIFIED)
- SHA-256 hashes marked "*To be computed*" should be updated when files are committed or verified
- Evidence status should be updated as verification progresses (e.g., from EXPERIMENTAL_HARNESS to LIVE_MODAL_VERIFIED)
- The USER_KNOWLEDGE_NEEDED section should be reviewed and updated regularly as questions are resolved or new questions emerge
- Last verified timestamps should reflect either file creation/modification date or Git commit date as appropriate
- This index is maintained on the evidence/source-index-20260917 branch which has been pushed to and verified on origin remote

Last updated: 2026-09-17
Index of enhanced source paths, roles, classifications, evidence status, limitations, and evidence links for the Springboard project.