from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import networkx as nx
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, SpectralEmbedding

from .data_10x import download_pbmc3k, load_10x_folder_sparse
from .preprocess import filter_cells_and_genes, log1p_and_zscore_dense, top_variable_genes
from .reporting import save_svd_spectrum, ensure_dir


def _scatter2(xy: np.ndarray, labels: np.ndarray, out_path: Path, title: str) -> None:
    plt.figure(figsize=(6, 4))
    plt.scatter(xy[:, 0], xy[:, 1], c=labels, s=5, cmap="tab20")
    plt.title(title)
    plt.tight_layout()
    ensure_dir(out_path.parent)
    plt.savefig(out_path, dpi=200)
    plt.close()


def _build_gene_network(Z: np.ndarray, *, max_genes: int, corr_thresh: float) -> tuple[nx.Graph, np.ndarray]:
    # Z is cells x genes (dense)
    idx = top_variable_genes(Z, max_genes=max_genes)
    Y = Z[:, idx]
    n = Y.shape[1]
    G = nx.Graph()
    G.add_nodes_from(range(n))
    C = np.corrcoef(Y, rowvar=False)
    for i in range(n):
        for j in range(i + 1, n):
            r = float(C[i, j])
            if abs(r) >= float(corr_thresh):
                G.add_edge(i, j, weight=r)
    return G, idx


def _analyze_network(G: nx.Graph, out_dir: Path) -> None:
    # PageRank
    pr = nx.pagerank(G.to_directed(), alpha=0.9)
    vals = np.array(list(pr.values()), dtype=float)
    plt.figure(figsize=(8, 3))
    plt.bar(range(len(vals)), vals)
    plt.title("PageRank (genes)")
    plt.tight_layout()
    plt.savefig(out_dir / "figures" / "network_pagerank.png", dpi=200)
    plt.close()

    # Fiedler partition
    A = nx.to_numpy_array(G, weight="weight")
    d = A.sum(axis=1)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(d, 1e-12)))
    L = np.diag(d) - A
    Ln = D_inv_sqrt @ L @ D_inv_sqrt
    w, v = np.linalg.eigh(Ln)
    fdv = v[:, 1]
    colors = ["red" if val >= 0 else "black" for val in fdv]
    pos = nx.spring_layout(G, seed=1)
    plt.figure(figsize=(6, 4))
    nx.draw(G, pos, node_color=colors, node_size=40, with_labels=False)
    plt.title("Fiedler partition (genes)")
    plt.tight_layout()
    plt.savefig(out_dir / "figures" / "network_fiedler_partition.png", dpi=200)
    plt.close()


def _parse_args():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run")
    run.add_argument("--source", choices=["pbmc3k"], default="pbmc3k")
    run.add_argument("--data_dir", type=str, default="data")
    run.add_argument("--out_root", type=str, default="outputs/scrna")
    run.add_argument("--dry_run", action="store_true")

    run.add_argument("--max_cells", type=int, default=3000)
    run.add_argument("--max_genes", type=int, default=2000)

    run.add_argument("--min_counts_per_cell", type=int, default=200)
    run.add_argument("--min_cells_per_gene", type=int, default=3)

    run.add_argument("--n_clusters", type=int, default=10)
    run.add_argument("--network_genes", type=int, default=300)
    run.add_argument("--corr_thresh", type=float, default=0.3)

    return p.parse_args()


def main():
    args = _parse_args()
    run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_root) / run_id
    ensure_dir(out_dir / "figures")
    ensure_dir(out_dir / "tables")

    if args.dry_run:
        rng = np.random.default_rng(0)
        n_cells, n_genes = 400, 800
        X1 = rng.poisson(1.0, size=(n_cells // 2, n_genes)).astype(np.float32)
        X2 = rng.poisson(1.0, size=(n_cells - n_cells // 2, n_genes)).astype(np.float32)
        # Add mild shifts to simulate a second population
        X2[:, :50] += 2.0
        from scipy.sparse import csr_matrix

        counts = csr_matrix(np.vstack([X1, X2]))
    else:
        folder = download_pbmc3k(Path(args.data_dir))
        bundle = load_10x_folder_sparse(folder)
        counts = bundle.matrix

    # Downsample cells/genes early (keeps it CPU-friendly)
    max_cells = min(int(args.max_cells), counts.shape[0])
    max_genes = min(int(args.max_genes), counts.shape[1])
    counts = counts[:max_cells, :max_genes].tocsr()

    Xf, _, _ = filter_cells_and_genes(
        counts,
        min_counts_per_cell=int(args.min_counts_per_cell),
        min_cells_per_gene=int(args.min_cells_per_gene),
    )

    Z = log1p_and_zscore_dense(Xf)

    # Low-rank spectrum diagnostic (exact SVD on dense Z; dimensions are capped)
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    save_svd_spectrum(s, out_dir / "figures" / "svd_spectrum.png", title="scRNA (scaled) singular spectrum")

    # Clustering and embeddings
    labels = KMeans(n_clusters=int(args.n_clusters), random_state=42).fit_predict(Z)

    pca2 = PCA(n_components=2).fit_transform(Z)
    _scatter2(pca2, labels, out_dir / "figures" / "embed_pca.png", "PCA (2D)")

    tsne2 = TSNE(n_components=2, init="pca", random_state=42, perplexity=30).fit_transform(Z)
    _scatter2(tsne2, labels, out_dir / "figures" / "embed_tsne.png", "t-SNE (2D)")

    spec2 = SpectralEmbedding(n_components=2, random_state=42).fit_transform(Z)
    _scatter2(spec2, labels, out_dir / "figures" / "embed_spectral.png", "Spectral Embedding (2D)")

    # Gene coexpression network + graph diagnostics
    G, _ = _build_gene_network(Z, max_genes=int(args.network_genes), corr_thresh=float(args.corr_thresh))
    _analyze_network(G, out_dir)

    (out_dir / "tables" / "run_info.txt").write_text(
        f"cells={Z.shape[0]} genes={Z.shape[1]} clusters={int(args.n_clusters)}\n"
    )
    print("Wrote report to:", out_dir)


if __name__ == "__main__":
    main()
