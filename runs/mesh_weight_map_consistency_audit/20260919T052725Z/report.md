# C03 Audit: Quantum Mesh Weight Map Consistency - 20260919T052725Z

**Run Command:**
```
modal run springboard/mesh_weight_map_consistency_audit.py
```

**Status:** MESH_WEIGHT_MAP_CONSISTENCY_PASS
**Modal App ID:** ta-01M2W24AMXD6YZBMZ56FPFQ6XR
**Volume:** Quantum_Mesh mounted at /vol/quantum_mesh

## Summary
- Indexed key count: 52488
- Unique shards referenced: 4
- Observed keys total: 52488

## Comparisons
- missing_from_observed: 0
- unindexed_in_shards: 0
- wrong_shard_assignment: 0
- duplicate_keys_across_shards: 0
- missing_shards: 0
- orphan_keys: 0
- missing_count: 0
- unindexed_count: 0
- wrong_assignment_count: 0
- duplicate_count: 0
- missing_shard_count: 0
- orphan_count: 0

## Artifact Identity Reference
- prior_run_id: 20260919T030808Z
- prior_result_sha256: 21067869e20a0b2f3dea98ef25f6faab46954c0bd16285f151fb28a275816f81
- index_sha256: 089cffbe22cc88b5638fe1b0aad1dc30a8e7efd9098c0a9d90793d87cc23042b
- shard_sha256:
  - model-00001-of-00004.safetensors: f8f5a8a0d7bff108a48abec55cba1edf3f7f44530b84fbaa072535a999efd883
  - model-00002-of-00004.safetensors: 01f36c855cbc01678f75da60fd7885fd72d81b9a76efeaa1804e184f5d191398
  - model-00003-of-00004.safetensors: d1e77839d5582906a1aee8bc786972342818be1ed5851480e333d80a96838840
  - model-00004-of-00004.safetensors: 7e6511857db6e377cb277222fbbba78f1bd696942e4322ce1a0c5d5fd2d17bed


## Notes
- Read-only: no writes to volume.
- Uses safetensors.safe_open per-shard (get_tensor only for shape/dtype/numel/rank on bounded samples).
- Reuses known hashes from Phase1 20260919T030808Z; does not re-hash 50GB+ files.
- Full result in result.json for machine consumption.
