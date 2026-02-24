"""Microscopy SVD case study (2D baseline).

This script is a reproducible, fluorescence-style example that:
- loads a microscopy-like image (default: a slice from skimage's built-in cells3d),
- optionally adds Poisson-Gaussian noise,
- runs SVD reconstruction over a rank sweep (or energy-based rank selection),
- saves before/after grids and singular value spectra.

It is intended as a stepping stone toward benchmarking on BBBC datasets.

Usage:
    python -m src.microscopy_svd_case_study --ranks 5 10 20 50
    python -m src.microscopy_svd_case_study --energy 0.99
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from skimage import data

from .imagesvd import svd_image

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs" / "microscopy"


def load_cells2d() -> np.ndarray:
    """Return a 2D float image in [0, 1] with microscopy-like content."""
    vol = data.cells3d()  # (z, y, x, channels)
    # Take a middle slice, membrane channel (index 1)
    z = vol.shape[0] // 2
    img = vol[z, :, :, 1].astype(np.float32)
    img = img - img.min()
    if img.max() > 0:
        img = img / img.max()
    return img


def add_poisson_gaussian(img: np.ndarray, *, peak: float, sigma: float, seed: int) -> np.ndarray:
    """Simple microscopy-ish noise model.

    - Poisson: scales image so max ~ peak photons, applies Poisson, rescales back.
    - Gaussian: additive read noise.
    """
    rng = np.random.default_rng(seed)
    peak = float(peak)
    sigma = float(sigma)

    scaled = np.clip(img, 0, 1) * peak
    pois = rng.poisson(scaled).astype(np.float32) / max(peak, 1e-6)
    noisy = pois + rng.normal(0.0, sigma, size=img.shape).astype(np.float32)
    return np.clip(noisy, 0, 1)


def save_grid(original: np.ndarray, noisy: np.ndarray, denoised: np.ndarray, out_path: Path, title: str) -> None:
    fig = plt.figure(figsize=(12, 4))
    ax1 = fig.add_subplot(1, 3, 1)
    ax1.imshow(original, cmap="gray")
    ax1.set_title("Original")
    ax1.axis("off")

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.imshow(noisy, cmap="gray")
    ax2.set_title("Noisy")
    ax2.axis("off")

    ax3 = fig.add_subplot(1, 3, 3)
    ax3.imshow(denoised, cmap="gray")
    ax3.set_title("SVD recon")
    ax3.axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_spectrum(diag: dict, out_path: Path, title: str) -> None:
    s = np.asarray(diag["singular_values"])
    energy_curve = np.asarray(diag["energy_curve"])
    r = int(diag["rank"])

    fig = plt.figure(figsize=(10, 4))
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(s, lw=1)
    ax1.axvline(r - 1, color="k", ls="--", lw=1)
    ax1.set_title("Singular values")
    ax1.set_yscale("log")

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.plot(energy_curve, lw=1)
    ax2.axvline(r - 1, color="k", ls="--", lw=1)
    ax2.set_title("Cumulative energy")
    ax2.set_ylim(0, 1.01)

    fig.suptitle(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no_noise", action="store_true", help="Skip adding synthetic noise")
    parser.add_argument("--peak", type=float, default=30.0, help="Poisson peak photons (higher = less noise)")
    parser.add_argument("--sigma", type=float, default=0.03, help="Additive Gaussian read noise")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")

    parser.add_argument("--ranks", type=int, nargs="*", default=[5, 10, 20, 50], help="Ranks to run")
    parser.add_argument("--energy", type=float, default=None, help="Energy cutoff in (0,1]; if set, run a single recon")

    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    original = load_cells2d()
    noisy = original if args.no_noise else add_poisson_gaussian(original, peak=args.peak, sigma=args.sigma, seed=args.seed)

    if args.energy is not None:
        denoised, diag = svd_image(noisy, energy=float(args.energy))
        r = int(diag["rank"])
        title = f"cells3d slice: SVD recon (energy={args.energy:.3f}, rank={r})"
        save_grid(original, noisy, denoised, OUT_DIR / f"cells3d_energy_{args.energy:.3f}_rank_{r}.png", title)
        save_spectrum(diag, OUT_DIR / f"cells3d_energy_{args.energy:.3f}_rank_{r}_spectrum.png", title)
        print("Saved outputs to:", OUT_DIR)
        return

    for r in args.ranks:
        denoised, diag = svd_image(noisy, rank=int(r))
        title = f"cells3d slice: SVD recon (rank={int(diag['rank'])}, energy={diag['energy_at_rank']:.3f})"
        save_grid(original, noisy, denoised, OUT_DIR / f"cells3d_rank_{int(diag['rank'])}.png", title)
        save_spectrum(diag, OUT_DIR / f"cells3d_rank_{int(diag['rank'])}_spectrum.png", title)

    print("Saved outputs to:", OUT_DIR)


if __name__ == "__main__":
    main()
