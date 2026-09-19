#!/usr/bin/env python3
"""
Modal Mesh Index Schema Inspection Job
Read-only inspection of Quantum_Mesh volume to find and analyze safetensors index files.
Enumerates files, computes hashes, reports JSON schema, and returns structured results.

Supports:
- `modal run ...::inspect_quantum_mesh_volume` (direct remote call)
- `modal run ...` (via @app.local_entrypoint for reliable artifact capture)
"""

import modal
import json
import hashlib
import os
import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple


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
    """Write a human-readable markdown summary report for the audit result."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    run_id = result.get("run_id", utc_run_id())
    lines: List[str] = []
    lines.append(f"# C03 Audit: Quantum Mesh Identity Inspection - {run_id}")
    lines.append("")
    lines.append("**Run Command:**")
    lines.append("```")
    lines.append("modal run springboard/mesh_index_schema_inspect.py")
    lines.append("```")
    lines.append("")
    lines.append(f"**Status:** {result.get('status', 'UNKNOWN')}")
    lines.append(f"**Modal App ID:** {result.get('modal_app_id', 'N/A')}")
    lines.append(f"**Volume:** {result.get('volume_name', 'Quantum_Mesh')} mounted at {result.get('mount_path', '/vol/quantum_mesh')}")
    lines.append("")
    summary = result.get("summary", {})
    lines.append("## Summary")
    lines.append(f"- Total files: {summary.get('total_files', 0)}")
    lines.append(f"- Safetensors: {summary.get('safetensors_count', 0)}")
    lines.append(f"- Index candidates: {summary.get('index_candidates_count', 0)}")
    lines.append(f"- JSON files: {summary.get('json_files_count', 0)}")
    lines.append("")
    files = result.get("files", {})
    if isinstance(files, dict):
        for category in ["safetensors", "index_candidates", "json_files", "other"]:
            items = files.get(category, [])
            if items:
                lines.append(f"### {category} ({len(items)})")
                for item in items[:5]:
                    pth = item.get("path", str(item)) if isinstance(item, dict) else str(item)
                    sz = item.get("size", "?") if isinstance(item, dict) else "?"
                    lines.append(f"- `{pth}` ({sz} bytes)")
                if len(items) > 5:
                    lines.append(f"  ... ({len(items) - 5} more)")
                lines.append("")
    hashes = result.get("hashes", {})
    lines.append(f"## Hashes: {len(hashes)} computed")
    schemas = result.get("schemas", {})
    lines.append(f"## Schemas extracted: {len(schemas)}")
    errs = result.get("errors", [])
    if errs:
        lines.append("## Errors")
        for e in errs:
            lines.append(f"- {e}")
    lines.append("")
    lines.append("## Notes")
    lines.append("- SHA-256 computed with progress reporting (8MiB chunks, progress per GiB).")
    lines.append("- Full result in result.json for machine consumption.")
    content = "\n".join(lines) + "\n"
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp, p)


# The actual inspection logic that works on a given directory path
def inspect_volume_logic(volume_path: str) -> Dict[str, Any]:
    # Helper functions (these must be serializable)
    def sha256_stream(file_path: Path, chunk_size: int = 8 * 1024 * 1024) -> Optional[str]:
        """Compute SHA-256 with progress prints every ~1GiB. chunk_size default 8MiB."""
        try:
            h = hashlib.sha256()
            file_size = file_path.stat().st_size
            bytes_read = 0
            last_reported = 0
            GiB = 1024 * 1024 * 1024
            rel_name = file_path.name
            with open(file_path, "rb") as f:
                while True:
                    chunk = f.read(chunk_size)
                    if not chunk:
                        break
                    h.update(chunk)
                    bytes_read += len(chunk)
                    if (bytes_read - last_reported) >= GiB or bytes_read == file_size:
                        print(f"HASH_PROGRESS file={rel_name} bytes={bytes_read}/{file_size}", flush=True)
                        last_reported = bytes_read
            sha = h.hexdigest()
            print(f"HASH_COMPLETE file={rel_name} bytes={bytes_read} sha256={sha}", flush=True)
            return sha
        except Exception:
            return None

    def get_json_schema(file_path: Path) -> Optional[Dict[str, Any]]:
        """Extract top-level keys from JSON file as schema representation."""
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return {"top_level_keys": list(data.keys())}
                else:
                    return {"type": str(type(data).__name__), "is_dict": False}
        except Exception as e:
            return {"error": f"Failed to parse JSON: {e}"}

    volume_path_obj = Path(volume_path)
    if not volume_path_obj.exists():
        return {"error": f"Volume mount point {volume_path} does not exist"}

    # Initialize results structure
    results = {
        "volume_name": "Quantum_Mesh",  # We know this from the volume name
        "mount_point": volume_path,
        "scan_timestamp": str(Path().cwd()),  # Will be replaced with actual timestamp
        "files": {
            "safetensors": [],
            "index_candidates": [],
            "json_files": [],
            "other": []
        },
        "hashes": {},
        "schemas": {},
        "summary": {
            "total_files": 0,
            "safetensors_count": 0,
            "index_candidates_count": 0,
            "json_files_count": 0
        }
    }

    try:
        # Walk the volume directory
        for file_path in volume_path_obj.rglob("*"):
            if file_path.is_file():
                results["summary"]["total_files"] += 1

                relative_path = str(file_path.relative_to(volume_path_obj))
                file_size = file_path.stat().st_size
                print(f"Processing file: {relative_path} (size: {file_size} bytes)", flush=True)

                # Categorize file
                if file_path.suffix == ".safetensors":
                    results["files"]["safetensors"].append({
                        "path": relative_path,
                        "size": file_size
                    })
                elif file_path.name.endswith(".index.json") or file_path.name in ["manifest.json", "model_index.json"]:
                    results["files"]["index_candidates"].append({
                        "path": relative_path,
                        "size": file_size
                    })
                elif file_path.suffix == ".json":
                    results["files"]["json_files"].append({
                        "path": relative_path,
                        "size": file_size
                    })
                
                # Compute hash for all files
                file_hash = sha256_stream(file_path)
                if file_hash:
                    results["hashes"][relative_path] = file_hash
                
                # Extract schema for JSON files
                if file_path.suffix == ".json":
                    schema = get_json_schema(file_path)
                    if schema:
                        results["schemas"][relative_path] = schema
                else:
                    results["files"]["other"].append({
                        "path": relative_path,
                        "size": file_size
                    })

                # Compute hash
                file_hash = sha256_stream(file_path)
                if file_hash:
                    results["hashes"][relative_path] = file_hash

                # Extract schema for JSON files
                if file_path.suffix == ".json":
                    schema = get_json_schema(file_path)
                    if schema:
                        results["schemas"][relative_path] = schema

    except Exception as e:
        return {"error": f"Error walking volume: {e}"}

    # Determine result type based on findings
    safetensors_count = len(results["files"]["safetensors"])
    index_candidates_count = len(results["files"]["index_candidates"])
    json_files_count = len(results["files"]["json_files"])

    if safetensors_count > 0 and index_candidates_count > 0:
        result_type = "SAFETENSORS_WITH_INDEX"
    elif safetensors_count > 0:
        result_type = "SAFETENSORS_ONLY"
    elif index_candidates_count > 0:
        result_type = "INDEX_ONLY"
    else:
        result_type = "NO_MATCHING_FILES"

    results["result_type"] = result_type
    results["scan_timestamp"] = str(Path().cwd())  # Overwrite with actual timestamp

    # Build summary
    results["summary"]["safetensors_count"] = safetensors_count
    results["summary"]["index_candidates_count"] = index_candidates_count
    results["summary"]["json_files_count"] = json_files_count
    results["summary"]["total_files"] = len(results["files"]["safetensors"]) + len(results["files"]["index_candidates"]) + len(results["files"]["json_files"]) + len(results["files"]["other"])

    return results


# Modal app setup
app = modal.App("mesh-index-schema-inspect")

# Use a minimal image - only need standard library for file inspection and JSON
image = (
    modal.Image.debian_slim()
    .add_local_file(
        "/home/ai-conceptions/workspace/springboard/mesh_index_schema_inspect.py",
        "/root/mesh_index_schema_inspect.py",
        copy=True
    )
    .env({"PYTHONPATH": "/root"})
)

@app.function(
    image=image,
    volumes={"/vol/quantum_mesh": modal.Volume.from_name("Quantum_Mesh", create_if_missing=False)},
    timeout=1800,
    serialized=True,
)
def inspect_quantum_mesh_volume() -> Dict[str, Any]:
    print("DEBUG: inspect_quantum_mesh_volume started", flush=True)
    # The volume is mounted at /vol/quantum_mesh
    raw = inspect_volume_logic("/vol/quantum_mesh")
    run_id = utc_run_id()
    # Build bounded result dict per spec (preserve existing structures for hashes/schemas/files)
    if isinstance(raw, dict) and "error" in raw:
        bounded = {
            "status": "ERROR",
            "modal_app_id": os.environ.get("MODAL_APP_ID") or os.environ.get("MODAL_TASK_ID"),
            "volume_name": "Quantum_Mesh",
            "mount_path": "/vol/quantum_mesh",
            "files": raw.get("files", {}),
            "index_candidates": raw.get("files", {}).get("index_candidates", []) if isinstance(raw.get("files"), dict) else [],
            "safetensors_metadata": {},
            "errors": [raw.get("error")],
            "hashes": raw.get("hashes", {}),
            "schemas": raw.get("schemas", {}),
            "result_type": raw.get("result_type"),
            "summary": raw.get("summary", {}),
            "scan_timestamp": raw.get("scan_timestamp"),
            "run_id": run_id,
        }
    else:
        bounded = {
            "status": "MESH_INDEX_SCHEMA_INSPECTED",
            "modal_app_id": os.environ.get("MODAL_APP_ID") or os.environ.get("MODAL_TASK_ID"),
            "volume_name": "Quantum_Mesh",
            "mount_path": "/vol/quantum_mesh",
            "files": raw.get("files", {}) if isinstance(raw, dict) else {},
            "index_candidates": (raw.get("files", {}) or {}).get("index_candidates", []) if isinstance(raw, dict) and isinstance(raw.get("files"), dict) else [],
            "safetensors_metadata": {},
            "errors": [],
            "hashes": raw.get("hashes", {}) if isinstance(raw, dict) else {},
            "schemas": raw.get("schemas", {}) if isinstance(raw, dict) else {},
            "result_type": raw.get("result_type") if isinstance(raw, dict) else None,
            "summary": raw.get("summary", {}) if isinstance(raw, dict) else {},
            "scan_timestamp": raw.get("scan_timestamp") if isinstance(raw, dict) else None,
            "run_id": run_id,
        }
    return bounded


@app.local_entrypoint()
def main():
    result = inspect_quantum_mesh_volume.remote()
    # Create timestamped output dir: runs/mesh_identity_audit/<run_id>
    # Use utc_run_id() helper if needed, or datetime.
    # Atomically write:
    #   result.json
    #   report.md (summary)
    # Also print(json.dumps(result, indent=2))

    run_id = None
    if isinstance(result, dict):
        run_id = result.get("run_id")
    if not run_id:
        run_id = utc_run_id()

    out_dir = Path("runs/mesh_identity_audit") / run_id
    atomic_write_json(out_dir / "result.json", result)
    write_markdown_report(out_dir / "report.md", result)

    print(json.dumps(result, indent=2), flush=True)

    print(f"\n[local_entrypoint] Artifacts written to: {out_dir}", flush=True)


# Note: if __name__ kept for direct python invocation (prints usage).
# Preferred: modal run springboard/mesh_index_schema_inspect.py
# Or direct remote: modal run springboard/mesh_index_schema_inspect.py::inspect_quantum_mesh_volume
if __name__ == "__main__":
    print("Use 'modal run springboard/mesh_index_schema_inspect.py' (uses @app.local_entrypoint)")
    print("Or 'modal run springboard/mesh_index_schema_inspect.py::inspect_quantum_mesh_volume' for direct call.")
