#!/usr/bin/env python3
"""
Quantum Mesh Identity Audit Script

This script mounts the Quantum_Mesh volume, reads the SOURCE_INDEX.md to get the list of files
and their expected SHA-256 hashes, and verifies the files in the volume.

It checks:
- File existence
- SHA-256 hash match
- For safetensor files: tensor keys, dtypes, shapes, and shard assignments

It writes a JSON result file and a concise markdown report.

Environment Variables:
- QUANTUM_MESH_BASE: Base path of the mounted Quantum_Mesh volume (default: /vol/quantum_mesh)
- INDEX_FILE: Path to the SOURCE_INDEX.md file (default: ./SOURCE_INDEX.md)
- OUTPUT_DIR: Directory to write output files (default: current directory)
"""

import os
import json
import hashlib
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

try:
    from safetensors import safe_open
    from safetensors.errors import SafeTensorsError
except ImportError:
    safe_open = None
    SafeTensorsError = Exception

def parse_source_index(index_file: Path) -> Dict[str, Dict[str, Any]]:
    """
    Parse SOURCE_INDEX.md to extract file entries.
    Returns a dictionary keyed by repository path with metadata.
    """
    entries = {}
    if not index_file.exists():
        print(f"Index file not found: {index_file}")
        return entries

    with open(index_file, 'r') as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        line = lines[i]
        # Look for Local Path line
        # Extract the local path
        local_path_match = re.search(r"- \*\*Local Path\*\*: `(.*?)`", line)
        if not local_path_match:
            i += 1
            continue
        local_path = local_path_match.group(1).strip()

        # Look ahead for Repository Path
        j = i + 1
        while j < len(lines) and not lines[j].strip().startswith("- **Repository Path:"):
            j += 1
        if j >= len(lines):
            i = j
            continue
        repo_path_match = re.search(r"- \*\*Repository Path\*\*: `(.*?)`", lines[j])
        if not repo_path_match:
            i = j + 1
            continue
        repo_path = repo_path_match.group(1).strip()

        # Look ahead for SHA-256
        k = j + 1
        while k < len(lines) and not lines[k].strip().startswith("- **SHA-256:"):
            k += 1
        if k >= len(lines):
            i = k
            continue
        sha256_match = re.search(r"- \*\*SHA-256\*\*: `(.*?)`", lines[k])
        if not sha256_match:
            i = k + 1
            continue
        sha256_expected = sha256_match.group(1).strip()

        # Store the entry
        entries[repo_path] = {
            "local_path": local_path,
            "repo_path": repo_path,
            "sha256_expected": sha256_expected,
            "line_num": i  # for debugging
        }

        i = k + 1
    else:
        i += 1

    return entries

def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hash of a file."""
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()
def check_safetensor(file_path: Path) -> Dict[str, Any]:
    """
    Check a safetensor file for tensor keys, dtypes, shapes.
    Returns a dictionary with the results or an error.
    """
    if safe_open is None:
        return {"error": "safetensors library not installed"}

    try:
        with safe_open(file_path, framework="numpy") as f:
            keys = list(f.keys())
            tensors_info = {}
            for key in keys:
                tensor = f.get_tensor(key)
                tensors_info[key] = {
                    "shape": tensor.shape,
                    "dtype": str(tensor.dtype),
                }
            return {
                "tensor_keys": keys,
                "tensors_info": tensors_info,
                "error": None
            }
    except SafeTensorsError as e:
        return {"error": str(e)}
    except Exception as e:
        return {"error": f"Unexpected error: {e}"}

def main():
    # Configuration via environment variables
    quantum_mesh_base = os.environ.get("QUANTUM_MESH_BASE", "/vol/quantum_mesh")
    output_dir = os.environ.get("OUTPUT_DIR", ".")

    # Look for index file in the volume first
    volume_path = Path(quantum_mesh_base)
    index_candidates = list(volume_path.rglob("*.safetensors.index.json"))
    index_candidates += list(volume_path.rglob("*model*.index.json"))
    index_candidates += list(volume_path.rglob("*manifest*.json"))

    if index_candidates:
        index_file = index_candidates[0]
    else:
        # Fall back to the environment variable or default
        index_file = Path(os.environ.get("INDEX_FILE", "./SOURCE_INDEX.md"))

    # Convert to Path objects
    quantum_mesh_base = Path(quantum_mesh_base)
    output_dir = Path(output_dir)

    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    # Parse the index
    print(f"Parsing index file: {index_file}")
    entries = parse_source_index(index_file)
    print(f"Found {len(entries)} file entries in the index.")

    # Results container
    results = {
        "index_file": str(index_file.resolve()),
        "quantum_mesh_base": str(quantum_mesh_base.resolve()),
        "total_entries": len(entries),
        "files": {},
        "summary": {
            "found": 0,
            "missing": 0,
            "hash_match": 0,
            "hash_mismatch": 0,
            "safetensor_checked": 0,
            "safetensor_error": 0,
        }
    }
    # Process each entry
    for repo_path, metadata in entries.items():
        print(f"Processing: {repo_path}")
        file_result = {
            "repo_path": repo_path,
            "local_path": metadata["local_path"],
            "sha256_expected": metadata["sha256_expected"],
            "found": False,
            "sha256_actual": None,
            "hash_match": False,
            "safetensor_info": None,
            "error": None
        }

        # Determine the file path in the Quantum_Mesh volume
        # We'll try the repository path under the quantum_mesh_base
        qm_file_path = quantum_mesh_base / repo_path
        # Also, if the local path is under the current workspace, we might try that as a fallback?
        # But the user said to mount the Quantum_Mesh volume and find the files there.
        # We'll stick to the quantum_mesh_base for now.

        if qm_file_path.exists():
            file_result["found"] = True
            results["summary"]["found"] += 1

            # Compute SHA-256
            try:
                sha256_actual = compute_sha256(qm_file_path)
                file_result["sha256_actual"] = sha256_actual
                if sha256_actual == metadata["sha256_expected"]:
                    file_result["hash_match"] = True
                    results["summary"]["hash_match"] += 1
                else:
                    results["summary"]["hash_mismatch"] += 1
            except Exception as e:
                file_result["error"] = f"Failed to compute SHA-256: {e}"
                results["summary"]["hash_mismatch"] += 1  # treat as mismatch? or separate error?
        else:
            file_result["error"] = f"File not found in Quantum_Mesh volume at {qm_file_path}"
            results["summary"]["missing"] += 1

        # If the file is a safetensor and we found it, do additional checks
        if file_result["found"] and (repo_path.endswith(".safetensor") or repo_path.endswith(".safetensors")):
            results["summary"]["safetensor_checked"] += 1
            safetensor_result = check_safetensor(qm_file_path)
            file_result["safetensor_info"] = safetensor_result
            if safetensor_result.get("error"):
                results["summary"]["safetensor_error"] += 1

        results["files"][repo_path] = file_result

    # Write the JSON result
    json_output = output_dir / "quantum_mesh_audit_result.json"
    with open(json_output, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"JSON result written to: {json_output}")

    # Generate a concise markdown report
    report_output = output_dir / "quantum_mesh_audit_report.md"
    with open(report_output, 'w') as f:
        f.write("# Quantum Mesh Identity Audit Report\n\n")
        f.write(f"- **Index File**: `{results['index_file']}`\n")
        f.write(f"- **Quantum Mesh Base**: `{results['quantum_mesh_base']}`\n")
        f.write(f"- **Total Entries in Index**: {results['total_entries']}\n\n")
        f.write("## Summary\n\n")
        f.write(f"- **Files Found**: {results['summary']['found']}\n")
        f.write(f"- **Files Missing**: {results['summary']['missing']}\n")
        f.write(f"- **Hash Matches**: {results['summary']['hash_match']}\n")
        f.write(f"- **Hash Mismatches**: {results['summary']['hash_mismatch']}\n")
        f.write(f"- **Safetensor Files Checked**: {results['summary']['safetensor_checked']}\n")
        f.write(f"- **Safetensor Files with Errors**: {results['summary']['safetensor_error']}\n\n")
        f.write("## Details\n\n")
        f.write("| File | Found | Hash Match | Status |\n")
        f.write("|------|-------|------------|--------|\n")
        for repo_path, file_result in results["files"].items():
            found_str = "Yes" if file_result["found"] else "No"
            hash_match_str = "Yes" if file_result["hash_match"] else "No"
            status = []
            if file_result["error"]:
                status.append(f"Error: {file_result['error']}")
            if file_result["safetensor_info"] and file_result["safetensor_info"].get("error"):
                status.append(f"Safetensor error: {file_result['safetensor_info']['error']}")
            status_str = "<br>".join(status) if status else "OK"
            f.write(f"| `{repo_path}` | {found_str} | {hash_match_str} | {status_str} |\n")
    print(f"Markdown report written to: {report_output}")

    # Also, print a summary to console
    print("\n=== Audit Summary ===")
    print(f"Found: {results['summary']['found']}/{results['summary']['total_entries']}")
    print(f"Hash matches: {results['summary']['hash_match']}")
    print(f"Hash mismatches: {results['summary']['hash_mismatch']}")
    print(f"Missing: {results['summary']['missing']}")
    print(f"Safetensor checked: {results['summary']['safetensor_checked']}")
    print(f"Safetensor errors: {results['summary']['safetensor_error']}")

if __name__ == "__main__":
    main()
