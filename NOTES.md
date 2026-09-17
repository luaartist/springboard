# SPRINGBOARD — Provenance-Screened Publishing Layer
**Status:** planning → prototype | **Created:** 2026-09-17 | **Kernel:** `/home/ai-conceptions/workspace/provenance-core/` (5/5 tests pass)

## 0. Verified ground truth (this session, with evidence)

| Asset | Status | Evidence |
|---|---|---|
| Provenance core (hash → 729 position → qutrit → hash-chained ledger) | ✅ BUILT | live: `/etc/hostname` → position 238, qutrit −1 |
| 400-tree hardcoded ensemble | ✅ REAL | `TempleOS/challenge1_ALL_400_trees_for_grok.py`, 97,054,705 bytes; RF-200 + ExtraTrees-200 |
| **"Lost" model weights** | ✅ **THE FILE IS THE MODEL** | thresholds + leaf values in source; tree0 extracted & executed standalone (see proof output) |
| dq handlers | ✅ exist (private) | local `dq-spec-A/`; GitHub `luaartist/dq-deworm{,-dev,-mcp}`, `dq-spec` |
| Modal compute | ✅ authenticated | 10 volumes (`Epochs`, `Epoch_2`, `156_epoch2`…), 5 deployed apps |
| Pyodide requirements | ✅ official docs | Chrome/Firefox 112+, Safari 16.4+; WebWorker for heavy compute; Node ≥18 |
| Anthropic "WellBeing Grant" | ⚠️ NOT VERIFIED | no such program found in search — treat as bonus, not plan |

## 1. Core concept (one sentence)

An arXiv-like layer where papers are never stored, only provenance: browser pages resolve CIDs/hashes, client-side Pyodide fetches encrypted content from IPFS, verifies SHA-256 against the tamper-evident ledger, decrypts, sanitizes (dq handlers), renders — while a calibrated decision-tree model (the "conscious pegboard") decides what consolidates, with every decision inspectable.

## 2. Architecture layers (where code kicks in / gaps)

- **L5 SITE** (FastAPI + pegboard page) — GAP: not built yet. Serves ledger entries only: position, qutrit, consolidates, OTS.
- **L4 BROWSER LAYER** (Pyodide in WebWorker) — pyodide.js via CDN; heavy work in WebWorker (doc-verified). Fetch CID from CORS IPFS gateway; verify SHA-256 vs ledger BEFORE render; decrypt zip client-side (WebCrypto AES-GCM preferred). GAP: key distribution design.
- **L4.5 PDF SANITIZATION** (dq-spec / dq-deworm) — parse in isolation, strip embedded JS/launch actions. GAP: private repos, APIs unreviewed.
- **L3 DECISION MACHINERY** — hardcoded trees = auditable System-One decisions. PROOF DONE: tree0 extracted & executed standalone, 0.02s, no sklearn/pickle. GAP: paper-screening feature spec (§4).
- **L2 LEDGER** — provenance-core ✅ DONE (5/5 tests).
- **L1 STORAGE** — Local integration candidate: `/home/ai-conceptions/workspace/vessel-production/infrastructure/IPFS-hash_locker/`. README advertises HLK v1, signatures, AEAD, OTS and storage backends, plus a 28-passed badge; these claims and tests have NOT been independently validated this session. Examples reference encrypted-bundle and manifest APIs; examples alone do not prove implementation correctness. GAP: implementation review, test execution, browser interoperability, key distribution, pinning and signature/key-derivation review.
- **L1.5 CID COMPUTATION** — ✅ VERIFIED 2026-09-17: `/home/ai-conceptions/.local/bin/ipfs add --only-hash -Q /tmp/prov_test.txt` returned `bafkreibgk5g2hdkn3whklz3qjnposxamztkm7n3ddfmldyumgxf42kb74e`; file SHA-256 was `26574da38d4ddd8ea5e7704b5ee95c0cccd4cfb7631958b1e28c35cbcd283fe1`. No daemon was started by this test; network isolation and existing daemon status were not checked. This proves local CID computation, NOT remote availability or browser verification. Gateway 403 remains unresolved. Older binary directories exist under `/home/ai-conceptions/workspace/MyCSharpApp/00_Quarantine/10_IPFS_Visualization/ipfs_versions/`.
- **BROWSER CHECK STATUS** — `/usr/bin/google-chrome` and `/usr/bin/firefox` are present on PATH as of this inspection; runnable headless/browser E2E support is not yet validated. No SPRINGBOARD browser implementation was found in `/home/ai-conceptions/workspace/springboard/` or `/home/ai-conceptions/workspace/provenance-core/`.
- **L0 IDENTITY + PAYOUTS** — provenance coin, bounties. DEFERRED (legal/financial design).

| Jev (TypeSafe AI) | ✅ typesafe.ai | System One Models; RLCD calibration; typed decisions + confidence; perf claims unverified |
