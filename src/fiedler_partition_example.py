"""
Fiedler vector partitioning example.
Recreates MATLAB 'D20190207_FdvExample.m' in Python.

- Build a small weighted graph where one edge has high weight.
- Compute normalized Laplacian and its second smallest eigenvector (Fiedler).
- Partition nodes by sign of Fiedler vector and visualize.

Outputs: saves graph visualization to ../outputs/fiedler_partition.png
"""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_graph() -> nx.Graph:
    # [node1, node2, weight]; edge between 3 and 4 has high weight
    s = np.array([
        [1, 2, 1],
        [1, 3, 1],
        [2, 3, 1],
        [4, 5, 1],
        [4, 6, 1],
        [5, 6, 1],
        [3, 4, 10],
    ])
    G = nx.Graph()
    for u, v, w in s:
        G.add_edge(int(u), int(v), weight=float(w))
    return G


def normalized_laplacian(A: np.ndarray) -> np.ndarray:
    d = A.sum(axis=1)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(d, 1e-12)))
    L = np.diag(d) - A
    Ln = D_inv_sqrt @ L @ D_inv_sqrt
    return Ln


def fiedler_vector(Ln: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh(Ln)
    # eigenvalues are ascending; take the 2nd smallest
    return v[:, 1]


def main():
    G = build_graph()
    A = nx.to_numpy_array(G, weight="weight")
    Ln = normalized_laplacian(A)
    fdv = fiedler_vector(Ln)

    # Visualization
    plt.figure(figsize=(6, 4))
    pos = nx.spring_layout(G, seed=2, weight="weight")
    # Color by sign of fdv
    colors = ["red" if val >= 0 else "black" for val in fdv]
    widths = [G[u][v]["weight"] for u, v in G.edges()]
    nx.draw(G, pos, with_labels=True, node_color=colors, width=widths, node_size=400)
    plt.title("Fiedler vector partitioning (red vs black)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fiedler_partition.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    main()
