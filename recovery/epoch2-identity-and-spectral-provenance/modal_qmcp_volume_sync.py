#!/usr/bin/env python3
"""
Non-destructive Modal Volume Sync for QMCP / Epoch2 / TPH / EEG models.

Usage (always check first):
  python modal_qmcp_volume_sync.py --dry-run
  python modal_qmcp_volume_sync.py --dry-run --volume Epoch_2

  # After review, upload only missing items:
  python modal_qmcp_volume_sync.py --upload --volume Epoch_2

  # Specific artifact
  python modal_qmcp_volume_sync.py --upload --local quantum-mesh/ai-model-testing/Model_5/quantum_epoch2_master.pt --volume Epoch_2 --remote quantum_epoch2_master.pt

Rules:
- Never overwrites if size matches (and optionally SHA if local file).
- 01_Weights_0ld is known-missing; script resolves to canonical real paths (Model_5/, 00_qmcp-server/models/).
- Always run with --dry-run first.
- Uses Modal Python SDK (volume.listdir + volume.put_file for uploads).

This enables "endless remote diagnostics" on H100 instead of slow local PC runs.
"""

import argparse
import hashlib
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import modal
except ImportError:
    print("modal package required: pip install modal")
    sys.exit(1)

# Canonical real sources (01_Weights_0ld is MISSING / all symlinks broken)
CANONICAL = {
    "epoch2_master": {
        "local": "quantum-mesh/ai-model-testing/Model_5/quantum_epoch2_master.pt",
        "size": 2932397772,
        "sha256": "3b1268518c3a4329664eaa2f88f91eb55f8b57bddca017329fedfe0516ecce40",
        "recommended_volume": "Epoch_2",
        "remote_name": "quantum_epoch2_master.pt",
    },
    "tph_k8s_primary": {
        "local": "quantum-mesh/00_qmcp-server/models/tph/tph_model_k8s_20250804_193056.pth",
        "size": 18097639,
        "sha256": "ef1a641cac8b5e6965b878ea7dcf23dd56dd22368ce46dfd415873a332b4ee45",
        "recommended_volume": "TPH_1667",  # already present on TPH_1667 and tph-models
        "remote_name": "PTH_Models/tph_model_k8s_20250804_193056.pth",
    },
    "eeg_ensemble": {
        "local": "quantum-mesh/00_qmcp-server/models/eeg/competition_winning_ensemble.pkl",
        "size": 64000000,  # approximate; script will use actual
        "sha256": "045cc65e53e9ad93fa74b4b2293c8e64d626ad2cacb02dd6e5c819053c7f3786",
        "recommended_volume": "TPH_1667",  # or create QMCP_EEG
        "remote_name": "EEG/competition_winning_ensemble.pkl",
    },
}

# Also consider uploading the safetensors conversion of Epoch2
EPOCH2_SAFETENSORS = {
    "local": "quantum-mesh/ai-model-testing/Model_5/safetensor_output/model.safetensors",
    "recommended_volume": "Epoch_2",
    "remote_name": "quantum_epoch2_master.safetensors",
}

# QMCP server code (optional but useful for remote coordination)
QMCP_SERVER_FILES = [
    "quantum-mesh/00_qmcp-server/server.js",
    "quantum-mesh/00_qmcp-server/README.md",
    "quantum-mesh/00_qmcp-server/LOCK_MECHANISM_DESIGN.md",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_actual_size(path: Path) -> int:
    return path.stat().st_size


def volume_exists(name: str) -> bool:
    try:
        modal.Volume.from_name(name, create_if_missing=False)
        return True
    except Exception:
        return False


def list_volume_contents(name: str, max_items: int = 50) -> List[Tuple[str, int]]:
    try:
        vol = modal.Volume.from_name(name, create_if_missing=False)
        items = list(vol.listdir("/", recursive=True))
        out = []
        for it in items[:max_items]:
            p = getattr(it, "path", str(it))
            sz = getattr(it, "size", 0) or 0
            out.append((p, sz))
        return out
    except Exception as e:
        print(f"  [WARN] Could not list {name}: {e}")
        return []


def find_in_volume(contents: List[Tuple[str, int]], remote_name: str, expected_size: Optional[int] = None) -> bool:
    for p, sz in contents:
        if remote_name in p or p.endswith(remote_name.split("/")[-1]):
            if expected_size is None or abs(sz - expected_size) < 1024 * 1024:  # ~1MB tolerance for metadata
                return True
    return False


def check_one(local_path: str, vol_name: str, remote_name: str, expected_sha: Optional[str] = None, dry_run: bool = True) -> Dict:
    result = {
        "local": local_path,
        "volume": vol_name,
        "remote": remote_name,
        "status": "UNKNOWN",
        "action": "none",
        "reason": "",
    }

    lp = Path(local_path)
    if not lp.exists():
        result["status"] = "MISSING_LOCAL"
        result["reason"] = "Local file does not exist (symlink to 01_Weights_0ld or deleted)"
        return result

    actual_size = get_actual_size(lp)
    actual_sha = sha256_file(lp) if expected_sha else None

    if not volume_exists(vol_name):
        result["status"] = "VOLUME_MISSING"
        result["reason"] = f"Volume {vol_name} does not exist (create it first)"
        result["action"] = "create_volume" if not dry_run else "would_create"
        return result

    contents = list_volume_contents(vol_name)
    present = find_in_volume(contents, remote_name, expected_size=actual_size)

    if present:
        result["status"] = "PRESENT"
        result["reason"] = "Size match (or name match) found on volume"
        result["action"] = "none"
        return result

    # Not present
    result["status"] = "MISSING_ON_VOLUME"
    result["reason"] = f"Not found on {vol_name} (size={actual_size})"
    result["action"] = "upload" if not dry_run else "would_upload"

    if expected_sha and actual_sha and actual_sha != expected_sha:
        result["reason"] += " | WARNING: local SHA mismatch with recorded canonical"

    return result


def upload_one(local_path: str, vol_name: str, remote_name: str) -> bool:
    lp = Path(local_path)
    if not lp.exists():
        print(f"  [SKIP] {local_path} does not exist")
        return False

    try:
        vol = modal.Volume.from_name(vol_name, create_if_missing=True)
        # Use put_file for single file
        with open(lp, "rb") as f:
            vol.put_file(remote_name, f)
        print(f"  [UPLOADED] {local_path} -> {vol_name}:{remote_name}")
        return True
    except Exception as e:
        print(f"  [ERROR] upload failed: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Non-destructive sync of QMCP/Epoch2/TPH/EEG models to Modal volumes")
    parser.add_argument("--dry-run", action="store_true", default=True, help="Default: only report, do not upload")
    parser.add_argument("--upload", action="store_true", help="Actually perform uploads for missing items (after --dry-run review)")
    parser.add_argument("--volume", type=str, default=None, help="Limit to a specific volume")
    parser.add_argument("--local", type=str, default=None, help="Upload a specific local file")
    parser.add_argument("--remote", type=str, default=None, help="Remote name when using --local")
    args = parser.parse_args()

    dry_run = not args.upload

    print("=== QMCP / Epoch2 / TPH / EEG → Modal Volume Sync (non-destructive) ===")
    print(f"Mode: {'DRY-RUN (report only)' if dry_run else 'UPLOAD (will write)'}")
    print("Always run --dry-run first. Check volumes via modal CLI before uploading.\n")

    reports = []

    # 1. Handle explicit single file
    if args.local:
        vol = args.volume or "Epoch_2"
        remote = args.remote or Path(args.local).name
        r = check_one(args.local, vol, remote, dry_run=dry_run)
        reports.append(r)
        if r["action"] == "upload" and not dry_run:
            upload_one(args.local, vol, remote)
        print(r)
        return

    # 2. Standard matrix
    for key, meta in CANONICAL.items():
        local = meta["local"]
        vol = args.volume or meta["recommended_volume"]
        remote = meta["remote_name"]
        expected_sha = meta.get("sha256")
        r = check_one(local, vol, remote, expected_sha=expected_sha, dry_run=dry_run)
        reports.append(r)

        if r["action"] == "upload" and not dry_run:
            upload_one(local, vol, remote)

    # 3. Epoch2 safetensors (derived)
    if Path(EPOCH2_SAFETENSORS["local"]).exists():
        vol = args.volume or EPOCH2_SAFETENSORS["recommended_volume"]
        remote = EPOCH2_SAFETENSORS["remote_name"]
        r = check_one(EPOCH2_SAFETENSORS["local"], vol, remote, dry_run=dry_run)
        reports.append(r)
        if r["action"] == "upload" and not dry_run:
            upload_one(EPOCH2_SAFETENSORS["local"], vol, remote)

    # Summary
    print("\n=== SUMMARY ===")
    for r in reports:
        status = r["status"]
        action = r["action"]
        print(f"[{status}] {r['local']} -> {r['volume']}:{r['remote']} | {action} | {r['reason']}")

    missing = [r for r in reports if "MISSING" in r["status"]]
    if missing:
        print(f"\n{missing} items need attention.")
        if dry_run:
            print("Re-run with --upload (after reviewing) to push only the missing ones.")
    else:
        print("\nAll tracked artifacts appear present on their target volumes (or volumes missing).")

    print("\nReminder: Use `modal volume ls <name>` and python inspectors before any upload.")
    print("Target volumes for QMCP diagnostics: Epoch_2, TPH_1667, (create QMCP_EEG / QMCP_Server if needed).")


if __name__ == "__main__":
    main()
