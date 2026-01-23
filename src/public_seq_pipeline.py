"""
General pipeline to download a public sequencing dataset and run analyses.

Sources:
- 10x PBMC 3k (default)
- Generic 10x Matrix Market tar.gz URL
- GEO Series Matrix by GSE accession (bulk expression)

Analyses:
- Preprocess: filter cells/genes, log1p transform, scale
- Dimensional reduction: PCA, t-SNE, SpectralEmbedding
- Clustering: KMeans -> kMat block matrix
- Co-expression network: Pearson correlation threshold
- Centralities + PageRank (NetworkX)
- Fiedler partition (normalized Laplacian)
- Optional: SVD on expression heatmap as an image

Outputs saved to ../outputs/public_seq/*
"""
from __future__ import annotations
import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, SpectralEmbedding
from sklearn.cluster import KMeans
from scipy.stats import pearsonr
import networkx as nx

from .utils_data import (
    download_pbmc3k,
    download_10x_mtx,
    load_matrix_market_bundle,
    download_geo_series_matrix,
    load_geo_series_matrix,
)
from .kmat import kMat

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs" / "public_seq"


def ensure_dir(path: os.PathLike | str):
    Path(path).mkdir(parents=True, exist_ok=True)


def preprocess_counts(df: pd.DataFrame, min_counts_per_cell: int = 200, min_cells_per_gene: int = 3) -> pd.DataFrame:
    # Filter cells
    cell_counts = df.sum(axis=1)
    df = df.loc[cell_counts >= min_counts_per_cell]
    # Filter genes that are expressed in few cells
    gene_detect = (df > 0).sum(axis=0)
    df = df.loc[:, gene_detect >= min_cells_per_gene]
    # Log1p transform
    df = np.log1p(df)
    # Scale per gene
    df = (df - df.mean(axis=0)) / (df.std(axis=0) + 1e-8)
    df = df.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return df


def dim_reduction(X: np.ndarray, labels: np.ndarray, out_prefix: str):
    # PCA
    pca = PCA(n_components=2).fit_transform(X)
    plt.figure(figsize=(6, 4))
    plt.scatter(pca[:, 0], pca[:, 1], c=labels, s=5, cmap="tab20")
    plt.title("PCA (2D)")
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_pca.png", dpi=200)
    plt.close()

    # t-SNE
    tsne = TSNE(n_components=2, init="pca", random_state=42, perplexity=30).fit_transform(X)
    plt.figure(figsize=(6, 4))
    plt.scatter(tsne[:, 0], tsne[:, 1], c=labels, s=5, cmap="tab20")
    plt.title("t-SNE (2D)")
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_tsne.png", dpi=200)
    plt.close()

    # Spectral embedding
    spec = SpectralEmbedding(n_components=2, random_state=42).fit_transform(X)
    plt.figure(figsize=(6, 4))
    plt.scatter(spec[:, 0], spec[:, 1], c=labels, s=5, cmap="tab20")
    plt.title("Spectral Embedding (2D)")
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_spectral.png", dpi=200)
    plt.close()


def cluster_and_kmat(X: np.ndarray, n_clusters: int = 10, out_prefix: str = f"{OUT_DIR}/clusters") -> np.ndarray:
    km = KMeans(n_clusters=n_clusters, random_state=42)
    labels = km.fit_predict(X)
    # Save labels
    np.save(f"{out_prefix}_labels.npy", labels)
    # kMat
    A = kMat(labels)
    plt.figure(figsize=(6, 5))
    plt.imshow(A, cmap="viridis")
    plt.title("Cluster block matrix (kMat)")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_kmat.png", dpi=200)
    plt.close()
    return labels


def build_coexpression_network(df: pd.DataFrame, max_genes: int = 300, corr_thresh: float = 0.3) -> nx.Graph:
    # Use top variable genes
    var = df.var(axis=0)
    genes = var.sort_values(ascending=False).iloc[:max_genes].index
    Z = df.loc[:, genes].values
    n = Z.shape[1]
    G = nx.Graph()
    G.add_nodes_from(range(n))
    # Compute Pearson correlation matrix and threshold
    for i in range(n):
        for j in range(i + 1, n):
            r = np.corrcoef(Z[:, i], Z[:, j])[0, 1]
            if abs(r) >= corr_thresh:
                G.add_edge(i, j, weight=float(r))
    return G, list(genes)


def analyze_network(G: nx.Graph, gene_names: list[str], out_prefix: str = f"{OUT_DIR}/network"):
    # Centralities
    deg = dict(G.degree())
    bet = nx.betweenness_centrality(G)
    clo = nx.closeness_centrality(G)
    try:
        eig = nx.eigenvector_centrality_numpy(G)
    except Exception:
        # Disconnected graphs can raise AmbiguousSolution in NetworkX's numpy method.
        # Fall back to per-component eigenvector centrality (zeros for isolates).
        eig = {n: 0.0 for n in G.nodes()}
        for comp in nx.connected_components(G):
            H = G.subgraph(comp)
            if H.number_of_nodes() <= 1 or H.number_of_edges() == 0:
                continue
            try:
                eig.update(nx.eigenvector_centrality_numpy(H))
            except Exception:
                eig.update(nx.eigenvector_centrality(H, max_iter=1000))

    def _bar(values: dict, name: str):
        vals = np.array(list(values.values()))
        plt.figure(figsize=(8, 3))
        plt.bar(range(len(vals)), vals)
        plt.title(name)
        plt.tight_layout()
        plt.savefig(f"{out_prefix}_{name}.png", dpi=200)
        plt.close()

    _bar(deg, "degree")
    _bar(bet, "betweenness")
    _bar(clo, "closeness")
    _bar(eig, "eigenvector")

    # PageRank (convert to directed by duplicating edges both ways)
    DG = G.to_directed()
    pr = nx.pagerank(DG, alpha=0.9)
    _bar(pr, "pagerank")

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
    nx.draw(G, pos, node_color=colors, node_size=50, with_labels=False)
    plt.title("Fiedler partition (genes)")
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_fiedler_partition.png", dpi=200)
    plt.close()


def svd_on_expression_image(df: pd.DataFrame, out_prefix: str = f"{OUT_DIR}/svd_expr"):
    # Treat expression (cells x genes) as an image; compute low-rank reconstruction
    X = df.values
    # Normalize to [0,1] for visualization
    X = X - X.min()
    if X.max() > 0:
        X = X / X.max()
    # SVD of X
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    for r in [10, 50, 100]:
        Ur = U[:, :r]
        Sr = np.diag(s[:r])
        Vr = Vt[:r, :]
        Xr = Ur @ Sr @ Vr
        plt.figure(figsize=(6, 5))
        plt.imshow(Xr, cmap="gray", aspect="auto")
        plt.title(f"Expression image, rank={r}")
        plt.colorbar()
        plt.tight_layout()
        plt.savefig(f"{out_prefix}_rank_{r}.png", dpi=200)
        plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default="pbmc3k", choices=["pbmc3k", "10x_url", "geo_gse"], help="Data source")
    parser.add_argument("--mm_url", type=str, default=None, help="Matrix Market tar.gz URL for 10x_url source")
    parser.add_argument("--gse", type=str, default=None, help="GEO Series accession (e.g., GSE65472) for geo_gse source")
    parser.add_argument("--n_clusters", type=int, default=10, help="Number of clusters for KMeans")
    parser.add_argument("--max_genes", type=int, default=300, help="Max genes for network building (top variable)")
    parser.add_argument("--corr_thresh", type=float, default=0.3, help="Absolute Pearson correlation threshold for edges")
    parser.add_argument("--min_counts_per_cell", type=int, default=200, help="Filter cells with fewer counts")
    parser.add_argument("--min_cells_per_gene", type=int, default=3, help="Filter genes expressed in fewer cells")
    parser.add_argument("--svd_image", action="store_true", help="Run SVD visualization on expression heatmap")
    parser.add_argument("--dry_run", action="store_true", help="Use a small synthetic dataset instead of downloading")
    args = parser.parse_args()

    ensure_dir(OUT_DIR)

    # Load dataset according to source
    if args.dry_run:
        # Small synthetic dataset (cells x genes)
        rng = np.random.default_rng(0)
        n_cells, n_genes = 200, 500
        # Two clusters with slightly different expression rates (nonnegative counts)
        lam1 = 1.0
        lam2 = 2.0
        X1 = rng.poisson(lam1, size=(n_cells // 2, n_genes))
        X2 = rng.poisson(lam2, size=(n_cells - n_cells // 2, n_genes))
        df = pd.DataFrame(np.vstack([X1, X2]), index=[f"cell{i}" for i in range(n_cells)], columns=[f"gene{j}" for j in range(n_genes)])
    elif args.source == "pbmc3k":
        data_dir = download_pbmc3k("../data")
        df = load_matrix_market_bundle(data_dir)
    elif args.source == "10x_url":
        if not args.mm_url:
            raise SystemExit("--mm_url is required for source=10x_url")
        data_dir = download_10x_mtx(args.mm_url, "../data", name="tenx_url")
        df = load_matrix_market_bundle(data_dir)
    elif args.source == "geo_gse":
        if not args.gse:
            raise SystemExit("--gse is required for source=geo_gse")
        gse_path = download_geo_series_matrix(args.gse, "../data")
        df = load_geo_series_matrix(gse_path)
    else:
        raise SystemExit(f"Unknown source: {args.source}")

    print("Loaded data:", df.shape)

    # If GEO bulk, the preprocess thresholds for cells/genes may be less relevant.
    dfp = preprocess_counts(
        df,
        min_counts_per_cell=args.min_counts_per_cell,
        min_cells_per_gene=args.min_cells_per_gene,
    )
    print("Preprocessed:", dfp.shape)

    # Reduce dimension and cluster
    X = dfp.values
    labels = cluster_and_kmat(X, n_clusters=args.n_clusters, out_prefix=str(OUT_DIR / "clusters"))
    dim_reduction(X, labels, out_prefix=str(OUT_DIR / "embed"))

    # Co-expression network and analyses
    G, genes = build_coexpression_network(dfp, max_genes=args.max_genes, corr_thresh=args.corr_thresh)
    analyze_network(G, genes, out_prefix=str(OUT_DIR / "network"))

    # SVD on expression heatmap (subsample for speed)
    if args.svd_image:
        r_cells = min(500, dfp.shape[0])
        r_genes = min(500, dfp.shape[1])
        svd_on_expression_image(dfp.iloc[:r_cells, :r_genes], out_prefix=str(OUT_DIR / "svd_expr"))

    print("Saved outputs to:", OUT_DIR)


if __name__ == "__main__":
    main()



