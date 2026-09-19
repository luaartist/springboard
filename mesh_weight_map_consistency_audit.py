#!/usr/bin/env python3
"""
Modal Mesh Weight Map Consistency Audit (C03 Phase 2)
Read-only audit of Quantum_Mesh volume.
Loads index weight_map, opens each of the 4 shards with safe_open (no full load),
compares keys, assignments, counts, samples.
Reuses known hashes from prior Phase1 (no re-hashing of large files).
Produces result.json + report.md under runs/mesh_weight_map_consistency_audit/<run_id>/
Status: MESH_WEIGHT_MAP_CONSISTENCY_PASS or appropriate failure status.
"""

import modal
import json
import os
import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional, Set


def utc_run_id() -> str:
    """Return UTC run id in format like 20260919T024227Z."""
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def atomic_write_json(path: Path, data: Any) -> None:
    """Atomically write JSON data to path (write .tmp then os.replace)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True, ensure_ascii=False)
    os.replace(tmp, p)


def write_markdown_report(path: Path, result: Dict[str, Any]) -> None:
    """Write a human-readable markdown summary report for the weight-map consistency audit."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    run_id = result.get("run_id", utc_run_id())
    lines: List[str] = []
    lines.append(f"# C03 Audit: Quantum Mesh Weight Map Consistency - {run_id}")
    lines.append("")
    lines.append("**Run Command:**")
    lines.append("```")
    lines.append("modal run springboard/mesh_weight_map_consistency_audit.py")
    lines.append("```")
    lines.append("")
    lines.append(f"**Status:** {result.get('status', 'UNKNOWN')}")
    lines.append(f"**Modal App ID:** {result.get('modal_app_id', 'N/A')}")
    lines.append(f"**Volume:** {result.get('volume_name', 'Quantum_Mesh')} mounted at {result.get('mount_path', '/vol/quantum_mesh')}")
    lines.append("")
    lines.append("## Summary")
    summary = result.get("summary", {})
    lines.append(f"- Indexed key count: {summary.get('indexed_key_count', 0)}")
    lines.append(f"- Unique shards referenced: {summary.get('unique_shards_referenced', 0)}")
    lines.append(f"- Observed keys total: {summary.get('observed_key_total', 0)}")
    lines.append("")
    lines.append("## Comparisons")
    comp = result.get("comparisons", {})
    for k, v in comp.items():
        if isinstance(v, (list, tuple)):
            lines.append(f"- {k}: {len(v)}")
            if v:
                lines.append(f"  examples: {v[:5]}")
        else:
            lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append("## Artifact Identity Reference")
    ref = result.get("artifact_identity_reference", {})
    lines.append(f"- prior_run_id: {ref.get('prior_run_id', 'N/A')}")
    lines.append(f"- prior_result_sha256: {ref.get('prior_result_sha256', 'N/A')}")
    lines.append(f"- index_sha256: {ref.get('index_sha256', 'N/A')}")
    shard_h = ref.get("shard_sha256", {})
    if shard_h:
        lines.append("- shard_sha256:")
        for s, h in shard_h.items():
            lines.append(f"  - {s}: {h}")
    lines.append("")
    errs = result.get("errors", [])
    if errs:
        lines.append("## Errors")
        for e in errs:
            lines.append(f"- {e}")
    lines.append("")
    lines.append("## Notes")
    lines.append("- Read-only: no writes to volume.")
    lines.append("- Uses safetensors.safe_open per-shard (get_tensor only for shape/dtype/numel/rank on bounded samples).")
    lines.append("- Reuses known hashes from Phase1 20260919T030808Z; does not re-hash 50GB+ files.")
    lines.append("- Full result in result.json for machine consumption.")
    content = "\n".join(lines) + "\n"
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp, p)


# Known hashes from Phase1 (20260919T030808Z result.json) - do not recompute
KNOWN_INDEX_SHA256 = "089cffbe22cc88b5638fe1b0aad1dc30a8e7efd9098c0a9d90793d87cc23042b"
KNOWN_SHARD_SHA256 = {
    "model-00001-of-00004.safetensors": "f8f5a8a0d7bff108a48abec55cba1edf3f7f44530b84fbaa072535a999efd883",
    "model-00002-of-00004.safetensors": "01f36c855cbc01678f75da60fd7885fd72d81b9a76efeaa1804e184f5d191398",
    "model-00003-of-00004.safetensors": "d1e77839d5582906a1aee8bc786972342818be1ed5851480e333d80a96838840",
    "model-00004-of-00004.safetensors": "7e6511857db6e377cb277222fbbba78f1bd696942e4322ce1a0c5d5fd2d17bed",
}
PRIOR_RUN_ID = "20260919T030808Z"
# Computed locally from the copied Phase1 result.json
PRIOR_RESULT_SHA256 = "21067869e20a0b2f3dea98ef25f6faab46954c0bd16285f151fb28a275816f81"

SHARDS = [
    "model-00001-of-00004.safetensors",
    "model-00002-of-00004.safetensors",
    "model-00003-of-00004.safetensors",
    "model-00004-of-00004.safetensors",
]


def run_weight_map_consistency_audit_logic(volume_path: str) -> Dict[str, Any]:
    """Core logic: load index, parse weight_map, safe_open each shard, compare."""
    from safetensors import safe_open

    root = Path(volume_path)
    result: Dict[str, Any] = {
        "status": "RUNNING",
        "volume_name": "Quantum_Mesh",
        "mount_path": volume_path,
        "run_id": utc_run_id(),
        "modal_app_id": os.environ.get("MODAL_APP_ID") or os.environ.get("MODAL_TASK_ID"),
        "errors": [],
        "summary": {},
        "comparisons": {},
        "per_shard": {},
        "artifact_identity_reference": {
            "prior_run_id": PRIOR_RUN_ID,
            "prior_result_sha256": PRIOR_RESULT_SHA256,
            "index_sha256": KNOWN_INDEX_SHA256,
            "shard_sha256": KNOWN_SHARD_SHA256,
        },
        "bounded_samples": {},
    }

    try:
        index_path = root / "model.safetensors.index.json"
        if not index_path.is_file():
            result["errors"].append("index file missing at /vol/quantum_mesh/model.safetensors.index.json")
            result["status"] = "MESH_WEIGHT_MAP_CONSISTENCY_FAIL"
            return result

        index_json = json.loads(index_path.read_text())
        weight_map: Dict[str, str] = index_json.get("weight_map", {})
        indexed_key_count = len(weight_map)
        unique_shards = sorted(set(weight_map.values()))

        result["summary"]["indexed_key_count"] = indexed_key_count
        result["summary"]["unique_shards_referenced"] = len(unique_shards)
        result["summary"]["weight_map_metadata"] = index_json.get("metadata", {})

        # Build expected per shard from index
        expected_per_shard: Dict[str, Set[str]] = {s: set() for s in SHARDS}
        for k, s in weight_map.items():
            if s in expected_per_shard:
                expected_per_shard[s].add(k)
            else:
                # shard referenced but not in our known list
                if s not in expected_per_shard:
                    expected_per_shard[s] = set()
                expected_per_shard[s].add(k)

        observed_per_shard: Dict[str, List[str]] = {}
        observed_key_total = 0
        shard_key_counts: Dict[str, Dict[str, Any]] = {}

        for shard in SHARDS:
            shard_path = root / shard
            if not shard_path.is_file():
                result["errors"].append(f"shard missing: {shard}")
                continue

            try:
                with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                    keys = list(f.keys())
                    observed_per_shard[shard] = keys
                    observed_key_total += len(keys)

                    # Bounded samples: first 5 + last 5 (or all if small)
                    sample_keys = keys[:5] + (keys[-5:] if len(keys) > 10 else [])
                    samples = []
                    for k in sample_keys:
                        try:
                            t = f.get_tensor(k)
                            samples.append({
                                "key": k,
                                "shape": list(t.shape),
                                "dtype": str(t.dtype),
                                "numel": int(t.numel()),
                                "rank": int(t.ndim),
                            })
                        except Exception as e:
                            samples.append({"key": k, "error": str(e)})
                    result["bounded_samples"][shard] = samples

                    shard_key_counts[shard] = {
                        "observed_count": len(keys),
                        "expected_from_index": len(expected_per_shard.get(shard, [])),
                    }
            except Exception as e:
                result["errors"].append(f"safe_open failed for {shard}: {e}")
                observed_per_shard[shard] = []

        result["summary"]["observed_key_total"] = observed_key_total
        result["per_shard"] = shard_key_counts

        # === Comparisons ===
        index_keys: Set[str] = set(weight_map.keys())
        all_observed: Set[str] = set()
        for ks in observed_per_shard.values():
            all_observed.update(ks)

        missing = sorted(index_keys - all_observed)  # in index, not observed in any shard
        unindexed = sorted(all_observed - index_keys)  # observed but not in index

        # Wrong assignment: key present in a shard but index maps it to different shard
        wrong_assignment: List[str] = []
        for shard, keys in observed_per_shard.items():
            for k in keys:
                if k in weight_map and weight_map[k] != shard:
                    wrong_assignment.append(f"{k} observed_in={shard} index_says={weight_map[k]}")

        # Duplicates: keys that appear in >1 shard's observed keys
        key_to_shards: Dict[str, List[str]] = {}
        for shard, keys in observed_per_shard.items():
            for k in keys:
                key_to_shards.setdefault(k, []).append(shard)
        duplicates = sorted([k for k, ss in key_to_shards.items() if len(ss) > 1])

        # Missing shards (referenced in index but file not present)
        missing_shards = [s for s in unique_shards if s not in [p.name for p in (root / s for s in SHARDS) if (root / s).is_file()]] if unique_shards else []

        # Orphans: keys in observed but their index shard is not among the 4 we opened (or index missing entry)
        orphan_keys = sorted([k for k in all_observed if k not in weight_map or weight_map.get(k) not in SHARDS])

        comparisons = {
            "missing_from_observed": missing,
            "unindexed_in_shards": unindexed,
            "wrong_shard_assignment": wrong_assignment,
            "duplicate_keys_across_shards": duplicates,
            "missing_shards": missing_shards,
            "orphan_keys": orphan_keys,
            "missing_count": len(missing),
            "unindexed_count": len(unindexed),
            "wrong_assignment_count": len(wrong_assignment),
            "duplicate_count": len(duplicates),
            "missing_shard_count": len(missing_shards),
            "orphan_count": len(orphan_keys),
        }
        result["comparisons"] = comparisons

        # Strict pass condition
        is_pass = (
            len(missing) == 0 and
            len(unindexed) == 0 and
            len(wrong_assignment) == 0 and
            len(duplicates) == 0 and
            len(missing_shards) == 0 and
            len(orphan_keys) == 0 and
            len(result["errors"]) == 0
        )

        result["status"] = "MESH_WEIGHT_MAP_CONSISTENCY_PASS" if is_pass else "MESH_WEIGHT_MAP_CONSISTENCY_FAIL"

        # Add counts summary
        result["summary"]["pass"] = is_pass
        result["summary"]["total_comparisons_checked"] = 6

    except Exception as e:
        result["errors"].append(f"audit logic exception: {e}")
        result["status"] = "MESH_WEIGHT_MAP_CONSISTENCY_FAIL"

    return result


# Modal app setup
app = modal.App("mesh-weight-map-consistency-audit")

image = (
    modal.Image.debian_slim(python_version='3.11')
    .pip_install('torch==2.5.1', index_url='https://download.pytorch.org/whl/cpu')
    .pip_install('safetensors==0.4.5')
    .add_local_file(
        "/home/ai-conceptions/workspace/springboard/mesh_weight_map_consistency_audit.py",
        "/root/mesh_weight_map_consistency_audit.py",
        copy=True
    )
    .env({"PYTHONPATH": "/root"})
)


@app.function(
    image=image,
    volumes={"/vol/quantum_mesh": modal.Volume.from_name("Quantum_Mesh", create_if_missing=False)},
    timeout=1800,
)
def run_weight_map_consistency_audit() -> Dict[str, Any]:
    print("DEBUG: run_weight_map_consistency_audit started", flush=True)
    raw = run_weight_map_consistency_audit_logic("/vol/quantum_mesh")
    # Ensure run_id and identity ref are present
    if "run_id" not in raw:
        raw["run_id"] = utc_run_id()
    if "artifact_identity_reference" not in raw:
        raw["artifact_identity_reference"] = {
            "prior_run_id": PRIOR_RUN_ID,
            "prior_result_sha256": PRIOR_RESULT_SHA256,
            "index_sha256": KNOWN_INDEX_SHA256,
            "shard_sha256": KNOWN_SHARD_SHA256,
        }
    print(f"DEBUG: audit complete status={raw.get('status')}", flush=True)
    return raw


@app.local_entrypoint()
def main():
    print("Starting C03 weight map consistency audit (remote)...", flush=True)
    result = run_weight_map_consistency_audit.remote()

    run_id = None
    if isinstance(result, dict):
        run_id = result.get("run_id")
    if not run_id:
        run_id = utc_run_id()

    out_dir = Path("runs/mesh_weight_map_consistency_audit") / run_id
    atomic_write_json(out_dir / "result.json", result)
    write_markdown_report(out_dir / "report.md", result)

    print(json.dumps(result, indent=2), flush=True)
    print(f"\n[local_entrypoint] Artifacts written to: {out_dir}", flush=True)

    if result.get("status") == "MESH_WEIGHT_MAP_CONSISTENCY_PASS":
        # Create a marker file for evidence (C03_FULL_...PASS style)
        marker = out_dir / f"C03_FULL_WEIGHT_MAP_CONSISTENCY_PASS_{run_id}.txt"
        marker.write_text(f"Status: {result.get('status')}\nRun: {run_id}\n")
        print(f"Marker written: {marker}", flush=True)


if __name__ == "__main__":
    print("Use 'modal run springboard/mesh_weight_map_consistency_audit.py' (uses @app.local_entrypoint)")
    print("Or 'modal run springboard/mesh_weight_map_consistency_audit.py::run_weight_map_consistency_audit' for direct call.")
