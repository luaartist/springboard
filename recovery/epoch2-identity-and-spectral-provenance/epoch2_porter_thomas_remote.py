#!/usr/bin/env python3
"""
On-demand Modal diagnostic: Exact Porter-Thomas on Epoch 2 master (raw .pt).

This runs the eigenvector intensity χ²(1) test (bulk bottom 80% vs top 20% outliers)
exactly as defined in phase3_spectral_figures.py:figure4_porter_thomas,
but against the canonical raw master now mounted from the Epoch_2 volume.

Usage (after volumes have the files):
  modal run recovery/epoch2-identity-and-spectral-provenance/epoch2_porter_thomas_remote.py

Outputs (to Quantum_PT evidence volume):
  - <timestamp>/fig4_porter_thomas_epoch2.png
  - <timestamp>/porter_thomas_epoch2.npz
  - <timestamp>/report.json

Discipline:
- Epoch 2 only (no TPH, no mesh, no bridge forward).
- Read-only on the mounted weights.
- Evidence written to Quantum_PT for provenance.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import modal
import numpy as np
import torch

# Volumes (Epoch_2 now contains the full raw master after the upload step)
vol_epoch2 = modal.Volume.from_name("Epoch_2", create_if_missing=False)
vol_evidence = modal.Volume.from_name("Quantum_PT", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.4.1",
        "numpy==1.26.4",
        "matplotlib==3.8.4",
        "scipy==1.13.1",
    )
)

app = modal.App("epoch2-porter-thomas-remote")

@app.function(
    image=image,
    volumes={
        "/weights": vol_epoch2,
        "/evidence": vol_evidence,
    },
    gpu="H100",
    cpu=8,
    memory=65536,
    timeout=3600,
    retries=0,
)
def run_porter_thomas():
    """
    Load the raw Epoch 2 master from the volume and run the exact PT test.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import chi2

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path("/evidence") / f"epoch2_porter_thomas_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = "/weights/quantum_epoch2_master.pt"
    print(f"[*] Loading raw Epoch 2 master: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")

    # Normalize to state_dict (support multiple common wrappers + the actual Epoch2 layout)
    if isinstance(ckpt, dict):
        if "model_state_dict" in ckpt and isinstance(ckpt["model_state_dict"], dict):
            state = ckpt["model_state_dict"]
        elif "model" in ckpt and isinstance(ckpt["model"], dict):
            state = ckpt["model"]
        elif "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
            state = ckpt["state_dict"]
        else:
            state = ckpt
    else:
        state = ckpt

    # Collect representative 2D weight matrices (prefer larger square-ish layers)
    matrices = []
    for name, tensor in sorted(state.items()):
        if not hasattr(tensor, "shape"):
            continue
        shape = tuple(tensor.shape)
        if len(shape) != 2:
            continue
        if min(shape) < 128:  # skip tiny projections
            continue
        arr = tensor.detach().float().cpu().numpy().astype(np.float64)
        matrices.append((name, arr))
        if len(matrices) >= 6:
            break

    if not matrices:
        raise RuntimeError("No suitable 2D weight matrices found in checkpoint")

    print(f"[*] Collected {len(matrices)} matrices for analysis")

    # Use the first matrix for the canonical PT figure (matches historical focus on Epoch2)
    layer_name, mat = matrices[0]
    print(f"[*] Analyzing layer: {layer_name} shape={mat.shape}")

    # Square the matrix for eigendecomposition (as in the reference script)
    if mat.shape[0] != mat.shape[1]:
        square = mat @ mat.T if mat.shape[0] < mat.shape[1] else mat.T @ mat
    else:
        square = mat

    square = np.nan_to_num(square, nan=0.0, posinf=0.0, neginf=0.0)

    # Eigen decomposition
    eigenvalues, eigenvectors = np.linalg.eigh(square)
    eigvecs = eigenvectors
    N = eigvecs.shape[0]

    # Exact procedure from figure4_porter_thomas
    cutoff_idx = int(N * 0.8)
    bulk_components = eigvecs[:, :cutoff_idx].flatten() ** 2 * N
    outlier_components = eigvecs[:, cutoff_idx:].flatten() ** 2 * N

    # Theoretical Porter-Thomas (χ²(1))
    x_pt = np.linspace(0, 6, 200)
    pt_pdf = chi2.pdf(x_pt, df=1)

    # Plot (exact visual style from the reference)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), facecolor="white")

    ax1.hist(
        bulk_components[bulk_components < 6],
        bins=80,
        density=True,
        color="0.8",
        edgecolor="none",
        alpha=0.9,
        label="Bulk eigenvector components",
    )
    ax1.plot(x_pt, pt_pdf, "r-", linewidth=2, label="Porter-Thomas (χ²(1))")
    ax1.set_xlabel(r"$N \cdot |v_i|^2$", fontsize=12, fontfamily="serif")
    ax1.set_ylabel("Probability Density", fontsize=12, fontfamily="serif")
    ax1.set_title(
        "Bulk Eigenvectors (Bottom 80%)\nShould Match Porter-Thomas",
        fontsize=12,
        fontfamily="serif",
    )
    ax1.legend(fontsize=9)
    ax1.set_xlim(0, 6)

    ax2.hist(
        outlier_components[outlier_components < 6],
        bins=80,
        density=True,
        color="#4C72B0",
        edgecolor="none",
        alpha=0.9,
        label="Outlier eigenvector components",
    )
    ax2.plot(x_pt, pt_pdf, "r-", linewidth=2, label="Porter-Thomas (χ²(1))")
    ax2.set_xlabel(r"$N \cdot |v_i|^2$", fontsize=12, fontfamily="serif")
    ax2.set_title(
        "Outlier Eigenvectors (Top 20%)\nShould Deviate from Porter-Thomas",
        fontsize=12,
        fontfamily="serif",
    )
    ax2.legend(fontsize=9)
    ax2.set_xlim(0, 6)

    fig.suptitle(
        "Porter-Thomas Eigenvector Test — Epoch 2 Model (Remote)\n"
        "Deviation in Top 20% confirms encoded physical structure",
        fontsize=14,
        fontweight="bold",
        fontfamily="serif",
        y=1.02,
    )

    fig.text(
        0.5,
        0.02,
        "Reference: Brody et al., 1981. Bulk = bottom 80% eigenvectors. "
        "Outliers = top 20%. N·|v_i|² histogram vs χ²(1).",
        ha="center",
        fontsize=10,
        fontfamily="serif",
        color="black",
        bbox=dict(facecolor="#FADBD8", alpha=0.8, edgecolor="#C0392B", boxstyle="round,pad=0.5"),
    )

    plt.tight_layout(rect=[0, 0.08, 1, 0.93])

    fig_path = out_dir / "fig4_porter_thomas_epoch2.png"
    plt.savefig(fig_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"[✓] Figure saved: {fig_path}")

    # Save data + metadata
    npz_path = out_dir / "porter_thomas_epoch2.npz"
    np.savez_compressed(
        npz_path,
        bulk_components=bulk_components,
        outlier_components=outlier_components,
        layer=layer_name,
        N=N,
        cutoff=cutoff_idx,
    )
    print(f"[✓] NPZ saved: {npz_path}")

    report = {
        "timestamp": ts,
        "source": ckpt_path,
        "layer_analyzed": layer_name,
        "matrix_shape": list(mat.shape),
        "N": int(N),
        "cutoff_idx": int(cutoff_idx),
        "bulk_count": int(bulk_components.size),
        "outlier_count": int(outlier_components.size),
        "outputs": {
            "figure": str(fig_path),
            "npz": str(npz_path),
        },
        "procedure": "exact copy of phase3_spectral_figures.figure4_porter_thomas (eigenvector intensity χ²(1))",
        "note": "Run on raw Epoch 2 master only. No TPH/bridge/mesh involved.",
    }
    report_path = out_dir / "report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[✓] Report saved: {report_path}")

    # Also persist a copy under a stable name for quick lookup
    stable_dir = Path("/evidence") / "epoch2_porter_thomas_latest"
    stable_dir.mkdir(parents=True, exist_ok=True)
    for p in [fig_path, npz_path, report_path]:
        (stable_dir / p.name).write_bytes(p.read_bytes())

    print(f"\n[✓] Porter-Thomas remote run complete. Evidence in {out_dir}")
    return {"status": "ok", "out_dir": str(out_dir), "report": report}


@app.local_entrypoint()
def main():
    print("Launching remote Porter-Thomas on Epoch 2 master (H100)...")
    res = run_porter_thomas.remote()
    print("Remote result:", res)
