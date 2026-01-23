"""
PageRank examples and damping factor demonstration.
Recreates the MATLAB script 'pageRank (1).m' in Python.

- Network 1: simple directed graph, compare power-iteration PR vs eigenvector PR.
- Node with no outgoing edge: show why naive PageRank fails.
- Disconnected components: show failure for naive PageRank.
- Add damping factor (Google matrix) and compare.

Outputs: saves bar charts into ../outputs/page_rank_*.png
"""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from typing import Tuple
from pathlib import Path

# Output directory inside repo
OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

np.set_printoptions(precision=4, suppress=True)


def build_graph_1() -> Tuple[nx.DiGraph, np.ndarray]:
    s = [1, 1, 1, 2, 2, 3, 4, 4]
    t = [2, 3, 4, 3, 4, 1, 1, 3]
    names = ["Page1", "Page2", "Page3", "Page4"]
    G = nx.DiGraph()
    for i, j in zip(s, t):
        G.add_edge(names[i - 1], names[j - 1])
    A = nx.to_numpy_array(G, nodelist=names, dtype=float)
    # Column-stochastic, transitions from j to i
    A = A.T
    col_sums = A.sum(axis=0)
    A[:, col_sums > 0] = A[:, col_sums > 0] / col_sums[col_sums > 0]
    return G, A


def pagerank_power(A: np.ndarray, num_iter: int = 8) -> np.ndarray:
    n = A.shape[0]
    v = np.ones(n) / n
    return np.linalg.matrix_power(A, num_iter) @ v


def pagerank_eigen(A: np.ndarray) -> np.ndarray:
    # Leading right eigenvector for eigenvalue 1 of column-stochastic A
    w, V = np.linalg.eig(A)
    # Pick eigenvector closest to eigenvalue 1
    idx = np.argmin(np.abs(w - 1))
    pr = np.real(V[:, idx])
    pr = pr / pr.sum()
    return pr


def google_matrix(A: np.ndarray, p: float = 0.1) -> np.ndarray:
    n = A.shape[0]
    # Handle dangling nodes: replace zero columns with uniform probability
    col_sums = A.sum(axis=0)
    A2 = A.copy()
    for j in range(n):
        if col_sums[j] == 0:
            A2[:, j] = 1.0 / n
    return (1 - p) * A2 + p * (1.0 / n) * np.ones_like(A2)


def plot_bar(values: np.ndarray, title: str, labels: list[str], fname: str):
    plt.figure(figsize=(6, 4))
    plt.bar(np.arange(len(values)), values)
    plt.xticks(np.arange(len(values)), labels)
    plt.ylabel("PageRank")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(fname, dpi=200)
    plt.close()


def demo_network_1():
    G, A = build_graph_1()
    labels = list(G.nodes())

    pr_power = pagerank_power(A, num_iter=8)
    pr_eig = pagerank_eigen(A)

    plot_bar(pr_power, "PageRank: power iteration (k=8)", labels, str(OUT_DIR / "page_rank_power_iter.png"))
    plot_bar(pr_eig, "PageRank: eigenvector", labels, str(OUT_DIR / "page_rank_eigen.png"))

    # Damping factor comparison
    p = 0.1
    M = google_matrix(A, p=p)
    pr_eig_A = pagerank_eigen(A)
    pr_eig_M = pagerank_eigen(M)

    plt.figure(figsize=(6, 4))
    width = 0.35
    x = np.arange(len(labels))
    plt.bar(x - width / 2, pr_eig_A, width, label=f"p=0")
    plt.bar(x + width / 2, pr_eig_M, width, label=f"p={p:.2f}")
    plt.xticks(x, labels)
    plt.ylabel("PageRank")
    plt.title("PageRank with/without damping")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "page_rank_damping_compare.png", dpi=200)
    plt.close()

    # Vary p values
    p_vals = np.linspace(0, 0.9, 10)
    pr_all = np.zeros((len(labels), len(p_vals)))
    for i, pv in enumerate(p_vals):
        Mv = google_matrix(A, p=pv)
        pr_all[:, i] = pagerank_eigen(Mv)

    plt.figure(figsize=(8, 4))
    x = np.arange(len(p_vals))
    bottom = np.zeros(len(p_vals))
    for k, lab in enumerate(labels):
        plt.bar(x, pr_all[k, :], bottom=bottom, label=lab)
        bottom += pr_all[k, :]
    plt.xticks(x, [f"{pv:.1f}" for pv in p_vals])
    plt.xlabel("p value")
    plt.ylabel("Stacked PageRank")
    plt.legend()
    plt.title("PageRank distribution vs damping")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "page_rank_vary_p.png", dpi=200)
    plt.close()


def demo_dangling_node_failure():
    # Graph with a sink (node with no outgoing edges)
    s = [1, 2]
    t = [3, 3]
    names = ["Page1", "Page2", "Page3"]
    G = nx.DiGraph()
    for i, j in zip(s, t):
        G.add_edge(names[i - 1], names[j - 1])
    A = nx.to_numpy_array(G, nodelist=names, dtype=float).T
    col_sums = A.sum(axis=0)
    A[:, col_sums > 0] = A[:, col_sums > 0] / col_sums[col_sums > 0]

    try:
        pr = pagerank_power(A, num_iter=2)
        plot_bar(pr, "Naive PR with dangling node (fails)", names, str(OUT_DIR / "page_rank_dangling_power.png"))
    except Exception as e:
        print("PageRank fails:", e)


def demo_disconnected_failure():
    s = [1, 2, 3, 3, 4, 4, 5, 5]
    t = [2, 1, 4, 5, 3, 5, 3, 4]
    names = ["Page1", "Page2", "Page3", "Page4", "Page5"]
    G = nx.DiGraph()
    for i, j in zip(s, t):
        G.add_edge(names[i - 1], names[j - 1])
    A = nx.to_numpy_array(G, nodelist=names, dtype=float).T
    col_sums = A.sum(axis=0)
    A[:, col_sums > 0] = A[:, col_sums > 0] / col_sums[col_sums > 0]

    pr = pagerank_power(A, num_iter=2)
    plot_bar(pr, "Disconnected graph: naive PR", names, str(OUT_DIR / "page_rank_disconnected.png"))


if __name__ == "__main__":
    demo_network_1()
    demo_dangling_node_failure()
    demo_disconnected_failure()
