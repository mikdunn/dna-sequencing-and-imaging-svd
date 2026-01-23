"""
Dimensional reduction demo (PCA, t-SNE, Laplacian Eigenmaps/Spectral Embedding).
Inspired by MATLAB 'Bioinf547DimReduc.m'.

Generates a dataset (default: swiss roll), applies a chosen dim-reduction
method, and saves 3D and 2D visualizations into ../outputs.

Usage:
    python -m src.dim_reduction_demo --data swiss --method lapEigen --n 1000
    python -m src.dim_reduction_demo --data blobs --method tsne --n 1500
"""
from __future__ import annotations
import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, SpectralEmbedding
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def generate_data(dataname: str, n: int) -> tuple[np.ndarray, np.ndarray]:
    dataname = dataname.lower()
    if dataname in {"swiss", "swiss_roll"}:
        X, t = datasets.make_swiss_roll(n_samples=n, noise=0.05)
        labels = (t // (t.max() / 4)).astype(int)
        return X, labels
    elif dataname in {"s_curve", "s-curve"}:
        X, t = datasets.make_s_curve(n_samples=n, noise=0.05)
        labels = (t // (t.max() / 4)).astype(int)
        return X, labels
    elif dataname in {"blobs", "3d_clusters", "clusters"}:
        centers = [(-5, -5, -5), (0, 0, 0), (5, 5, 5)]
        X, labels = datasets.make_blobs(n_samples=n, centers=centers, cluster_std=1.2, n_features=3, random_state=42)
        return X, labels
    else:
        # Fallback: twinpeaks-like synthetic
        rng = np.random.default_rng(42)
        x = rng.uniform(-1, 1, n)
        y = rng.uniform(-1, 1, n)
        z = np.sin(np.pi * x) + np.cos(np.pi * y) + 0.1 * rng.standard_normal(n)
        X = np.column_stack([x, y, z])
        labels = (x > 0).astype(int) + (y > 0).astype(int)
        return X, labels


def reduce_dim(X: np.ndarray, method: str, n_components: int = 2) -> np.ndarray:
    method = method.lower()
    if method == "pca":
        return PCA(n_components=n_components).fit_transform(X)
    elif method == "tsne":
        return TSNE(n_components=n_components, init="pca", random_state=42, perplexity=30).fit_transform(X)
    elif method in {"lapeigen", "spectral", "spectralembedding"}:
        return SpectralEmbedding(n_components=n_components, random_state=42).fit_transform(X)
    else:
        raise ValueError(f"Unknown method: {method}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="swiss", help="Dataset: swiss|s_curve|blobs|twinpeaks")
    parser.add_argument("--method", type=str, default="lapEigen", help="Dim reduction: pca|tsne|lapEigen")
    parser.add_argument("--n", type=int, default=1000, help="Number of samples")
    args = parser.parse_args()

    X, labels = generate_data(args.data, args.n)

    # 3D plot
    fig = plt.figure(figsize=(6, 4))
    ax = fig.add_subplot(111, projection="3d")
    scatter = ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=labels, cmap="jet", s=5)
    ax.set_title(f"Data: {args.data}, N={args.n}")
    fig.tight_layout()
    out3d = OUT_DIR / f"dim_{args.data}_3d.png"
    fig.savefig(out3d, dpi=200)
    plt.close(fig)

    # 2D embedding
    mappedX = reduce_dim(X, args.method, n_components=2)
    plt.figure(figsize=(6, 4))
    plt.scatter(mappedX[:, 0], mappedX[:, 1], c=labels, cmap="jet", s=8)
    plt.title(f"Dim reduc: {args.method}")
    plt.tight_layout()
    out2d = OUT_DIR / f"dim_{args.data}_{args.method}_2d.png"
    plt.savefig(out2d, dpi=200)
    plt.close()

    print(f"Saved: {out3d}\nSaved: {out2d}")


if __name__ == "__main__":
    main()
