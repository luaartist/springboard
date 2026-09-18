#!/usr/bin/env python3
"""
Minimal validation script for SOURCE_INDEX.md
Checks that listed files exist and computes their SHA-256 hashes for comparison.
"""

import hashlib
import os
import re
import sys

def sha256sum(filepath):
    """Compute SHA-256 hash of a file."""
    try:
        with open(filepath, 'rb') as f:
            return hashlib.sha256(f.read()).hexdigest()
    except FileNotFoundError:
        return None
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return None

def extract_file_info(line):
    """Extract file path from a line like '- **Local Path**: `/path/to/file`'"""
    match = re.search(r'- \*\*Local Path\*\*: \`([^`]+)\`', line)
    if match:
        return match.group(1)
    return None

def main():
    index_file = "SOURCE_INDEX.md"
    
    if not os.path.exists(index_file):
        print(f"Error: {index_file} not found")
        sys.exit(1)
    
    print(f"Validating {index_file}...")
    print("=" * 50)
    
    # Read the file
    with open(index_file, 'r') as f:
        lines = f.readlines()
    
    # Find all local paths
    file_paths = []
    for i, line in enumerate(lines):
        path = extract_file_info(line)
        if path:
            file_paths.append((i+1, path))  # Store line number and path
    
    # Check each file
    missing_files = []
    existing_files = []
    
    for line_num, path in file_paths:
        if os.path.exists(path):
            existing_files.append((line_num, path))
            # Compute and display hash
            hash_val = sha256sum(path)
            if hash_val:
                print(f"[LINE {line_num}] ✓ {path}")
                print(f"         SHA-256: {hash_val}")
            else:
                print(f"[LINE {line_num}] ! {path} (could not compute hash)")
        else:
            missing_files.append((line_num, path))
            print(f"[LINE {line_num}] ✗ {path} (FILE NOT FOUND)")
    
    print("=" * 50)
    print(f"Summary: {len(existing_files)} files found, {len(missing_files)} files missing")
    
    if missing_files:
        print("\nMissing files:")
        for line_num, path in missing_files:
            print(f"  Line {line_num}: {path}")
        return 1
    else:
        print("\nAll listed files exist!")
        return 0

if __name__ == "__main__":
    sys.exit(main())