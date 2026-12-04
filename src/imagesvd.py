"""
Image SVD demo inspired by MATLAB's imagesvd.m.

- Loads a sample image (or path provided), computes SVD-based rank-r approximation.
- Saves reconstructed image to ../outputs.

Usage:
    python -m src.imagesvd --image fern.png --rank 50
    python -m src.imagesvd --rank 50  # uses a sample image
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from skimage import data, io, img_as_float

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs" / "imagesvd"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_image(path: str | None) -> np.ndarray:
    if path is None:
        img = img_as_float(data.astronaut())
    else:
        img = img_as_float(io.imread(path))

    # Normalize shape conventions
    if img.ndim == 3 and img.shape[-1] == 4:
        # Drop alpha channel
        img = img[..., :3]
    return img


def _choose_rank_from_energy(s: np.ndarray, energy: float) -> int:
    if not (0.0 < energy <= 1.0):
        raise ValueError("energy must be in (0, 1]")
    # Energy proportional to squared singular values
    ss = np.square(s)
    cum = np.cumsum(ss) / np.sum(ss)
    return int(np.searchsorted(cum, energy, side="left") + 1)


def svd_image(
    img: np.ndarray,
    rank: int | None = None,
    *,
    energy: float | None = None,
) -> tuple[np.ndarray, dict]:
    """Compute a low-rank SVD approximation.

    Exactly one of `rank` or `energy` must be provided.
    Returns (reconstruction, diagnostics).
    """
    if (rank is None) == (energy is None):
        raise ValueError("Provide exactly one of rank or energy")

    m, n, p = img.shape if img.ndim == 3 else (*img.shape, 1)
    X = img if p == 1 else img.reshape(m, n * p)

    # Compute SVD of X^T for consistency with MATLAB code
    # MATLAB used [V, S, U] = svd(X', 0)
    U, s, Vt = np.linalg.svd(X.T, full_matrices=False)

    r = int(rank) if rank is not None else _choose_rank_from_energy(s, float(energy))
    r = max(1, min(r, len(s)))

    U_r = U[:, :r]
    S_r = np.diag(s[:r])
    V_r = Vt[:r, :].T
    Xr = (U_r @ S_r @ V_r.T).T  # back to shape (m, n*p)
    out = Xr if p == 1 else Xr.reshape(m, n, p)
    out = np.clip(out, 0, 1)

    ss = np.square(s)
    energy_curve = np.cumsum(ss) / np.sum(ss)
    diag = {
        "rank": r,
        "singular_values": s,
        "energy_curve": energy_curve,
        "energy_at_rank": float(energy_curve[r - 1]),
    }
    return out, diag


def _save_spectrum(diag: dict, fname: Path, title: str) -> None:
    s = np.asarray(diag["singular_values"])
    energy_curve = np.asarray(diag["energy_curve"])
    r = int(diag["rank"])

    fig = plt.figure(figsize=(10, 4))

    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(s, lw=1)
    ax1.axvline(r - 1, color="k", ls="--", lw=1)
    ax1.set_title("Singular values")
    ax1.set_xlabel("index")
    ax1.set_ylabel("value")
    ax1.set_yscale("log")

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.plot(energy_curve, lw=1)
    ax2.axvline(r - 1, color="k", ls="--", lw=1)
    ax2.set_title("Cumulative energy")
    ax2.set_xlabel("rank")
    ax2.set_ylabel("fraction")
    ax2.set_ylim(0, 1.01)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(fname, dpi=200)
    plt.close(fig)


def _save_compare(original: np.ndarray, denoised: np.ndarray, fname: Path, title: str) -> None:
    residual = np.clip(original - denoised, -1, 1)

    fig = plt.figure(figsize=(12, 4))
    ax1 = fig.add_subplot(1, 3, 1)
    ax1.imshow(original, cmap=None if original.ndim == 3 else "gray")
    ax1.set_title("Original")
    ax1.axis("off")

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.imshow(denoised, cmap=None if denoised.ndim == 3 else "gray")
    ax2.set_title("Reconstruction")
    ax2.axis("off")

    ax3 = fig.add_subplot(1, 3, 3)
    ax3.imshow(residual, cmap="gray")
    ax3.set_title("Residual (orig - recon)")
    ax3.axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(fname, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, default=None, help="Path to image file (png/jpg). If omitted, uses sample.")
    parser.add_argument("--rank", type=int, default=50, help="Rank for approximation")
    parser.add_argument("--energy", type=float, default=None, help="Choose rank by cumulative energy in (0,1]; overrides --rank")
    parser.add_argument("--no_compare", action="store_true", help="Skip saving side-by-side comparison figure")
    parser.add_argument("--no_spectrum", action="store_true", help="Skip saving singular value/spectrum figure")
    args = parser.parse_args()

    img = load_image(args.image)
    if args.energy is None:
        out, diag = svd_image(img, rank=args.rank)
    else:
        out, diag = svd_image(img, energy=float(args.energy))

    # Save
    base = os.path.basename(args.image) if args.image else "sample_astronaut"
    stem = os.path.splitext(base)[0]
    r = int(diag["rank"])

    recon_path = OUT_DIR / f"imagesvd_recon_rank_{r}_{stem}.png"
    plt.imsave(recon_path, out)
    print(f"Saved: {recon_path}")

    title = f"SVD image approximation (rank={r}, energy={diag['energy_at_rank']:.3f})"
    if not args.no_spectrum:
        spec_path = OUT_DIR / f"imagesvd_spectrum_rank_{r}_{stem}.png"
        _save_spectrum(diag, spec_path, title)
        print(f"Saved: {spec_path}")

    if not args.no_compare:
        cmp_path = OUT_DIR / f"imagesvd_compare_rank_{r}_{stem}.png"
        _save_compare(img, out, cmp_path, title)
        print(f"Saved: {cmp_path}")


if __name__ == "__main__":
    main()
