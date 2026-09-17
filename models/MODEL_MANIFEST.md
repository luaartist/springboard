# Springboard Model Manifest: 400-Tree Decision Forest

## Artifact Metadata

- **Filename:** `grok_400_trees.py`
- **Relative Path:** `models/grok_400_trees.py`
- **Absolute Path:** `/home/ai-conceptions/workspace/springboard/models/grok_400_trees.py`
- **File Size:** 97,054,705 bytes (~97.1 MB)
- **SHA-256 Checksum:** `83db0bd4ca418dc7da0a0c0ea717ccfa647d98dc4065b5e1e6fa7e44c22a263f`
- **Format:** Pure Python module containing hardcoded `if/else` decision tree branches.
- **Tree Composition:**
  - 200 Random Forest trees (`randomforest_tree0` .. `randomforest_tree199`)
  - 200 ExtraTrees (`extratrees_tree0` .. `extratrees_tree199`)
  - Total: 400 trees
- **Input Vector:** 100 features (`features[0]` .. `features[99]`)
- **Output:** Individual scalar leaf prediction per tree function.

## Artifact Git & Storage Policy

1. **Local Preservation:** The file `models/grok_400_trees.py` remains in place on the local filesystem for direct execution by `crossfire_harness.py`.
2. **Repository Protection:** To prevent Git repository bloat (a 97 MB text file would permanently inflate `.git` packfiles and slow down operations), `models/*.py` is excluded from git tracking via `.gitignore`.
3. **Integrity Verification:** Any environment re-instantiating the model must verify its SHA-256 matches `83db0bd4ca418dc7da0a0c0ea717ccfa647d98dc4065b5e1e6fa7e44c22a263f`.
4. **Source Lineage:** Extracted from `TempleOS/challenge1_ALL_400_trees_for_grok.py`.
