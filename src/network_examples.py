"""
Overview of network types and centrality measures.
Recreates parts of MATLAB 'NetworkExample2.m'.

- Erdos-Renyi random graphs
- Barabasi-Albert scale-free graphs
- Watts-Strogatz small-world graphs
- Centrality measures: betweenness, degree, closeness, eigenvector
- Simple network centrality example

Outputs: figures saved to ../outputs/network_*.png
"""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def random_network(N: int, p_rand: float) -> nx.Graph:
    G = nx.erdos_renyi_graph(N, p_rand)
    return G


def scale_free_network(N: int, m: int) -> nx.Graph:
    G = nx.barabasi_albert_graph(N, m)
    return G


def small_world_network(N: int, k: int, p_rewire: float) -> nx.Graph:
    G = nx.watts_strogatz_graph(N, k, p_rewire)
    return G


def visualize_degree_distribution(G: nx.Graph, title: str, fname: str):
    degrees = [d for _, d in G.degree()]
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    pos = nx.circular_layout(G)
    nx.draw(G, pos, node_size=80, with_labels=False)
    plt.title(title)

    plt.subplot(1, 2, 2)
    plt.hist(degrees, bins=range(0, max(degrees) + 2))
    avg_deg = np.mean(degrees)
    plt.title(f"Degree dist, avg degree: {avg_deg:.2f}")
    plt.tight_layout()
    plt.savefig(OUT_DIR / Path(fname).name, dpi=200)
    plt.close()


def compute_centralities(G: nx.Graph):
    return {
        "betweenness": nx.betweenness_centrality(G),
        "degree": {n: d for n, d in G.degree()},
        "closeness": nx.closeness_centrality(G),
        "eigenvector": nx.eigenvector_centrality_numpy(G),
    }


def visualize_centralities(G: nx.Graph, centralities: dict, fname_prefix: str):
    for name, values in centralities.items():
        plt.figure(figsize=(8, 3))
        vals = np.array(list(values.values()))
        plt.bar(range(len(vals)), vals)
        plt.title(name)
        plt.tight_layout()
        plt.savefig(OUT_DIR / f"{Path(fname_prefix).name}_{name}.png", dpi=200)
        plt.close()


def centrality_simple_example():
    s = [1, 2, 3, 4, 2, 2, 7, 3, 8, 9, 5, 5, 10]
    t = [2, 3, 4, 9, 6, 7, 8, 8, 9, 10, 10, 11, 11]
    # Convert to undirected simple graph
    edges = list(zip(s, t))
    G = nx.Graph()
    G.add_edges_from(edges)

    plt.figure(figsize=(6, 4))
    pos = nx.spring_layout(G, seed=1)
    nx.draw(G, pos, with_labels=True, node_size=300)
    plt.title("Example graph")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "network_example_graph.png", dpi=200)
    plt.close()

    cent_names = ["betweenness", "degree", "closeness", "eigenvector"]
    C = {}
    C["betweenness"] = nx.betweenness_centrality(G)
    C["degree"] = {n: d for n, d in G.degree()}
    C["closeness"] = nx.closeness_centrality(G)
    C["eigenvector"] = nx.eigenvector_centrality_numpy(G)

    visualize_centralities(G, C, "network_example_cent")


if __name__ == "__main__":
    N = 100
    p_rand = 0.2
    num_edge_scale = 2
    p_small = 0.25
    num_edge_small = 2

    G1 = random_network(N, p_rand)
    visualize_degree_distribution(G1, "Erdos-Renyi Random", "network_random.png")
    C1 = compute_centralities(G1)
    visualize_centralities(G1, C1, "network_random_cent")

    G2 = scale_free_network(N, num_edge_scale)
    visualize_degree_distribution(G2, "Barabasi-Albert Scale-Free", "network_scale_free.png")
    C2 = compute_centralities(G2)
    visualize_centralities(G2, C2, "network_scale_cent")

    G3 = small_world_network(N, num_edge_small, p_small)
    visualize_degree_distribution(G3, "Watts-Strogatz Small-World", "network_small_world.png")
    C3 = compute_centralities(G3)
    visualize_centralities(G3, C3, "network_small_cent")

    centrality_simple_example()
