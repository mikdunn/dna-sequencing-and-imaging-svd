from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix


def filter_cells_and_genes(
    X: csr_matrix,
    *,
    min_counts_per_cell: int = 200,
    min_cells_per_gene: int = 3,
) -> tuple[csr_matrix, np.ndarray, np.ndarray]:
    """Filter sparse count matrix.

    Returns filtered (X, keep_cells_mask, keep_genes_mask).
    """
    if not isinstance(X, csr_matrix):
        X = X.tocsr()

    cell_counts = np.asarray(X.sum(axis=1)).ravel()
    keep_cells = cell_counts >= int(min_counts_per_cell)
    Xc = X[keep_cells, :]

    gene_detect = np.asarray((Xc > 0).sum(axis=0)).ravel()
    keep_genes = gene_detect >= int(min_cells_per_gene)
    Xcg = Xc[:, keep_genes].tocsr()

    return Xcg, keep_cells, keep_genes


def log1p_and_zscore_dense(X: csr_matrix) -> np.ndarray:
    """Convert to dense float32, apply log1p and per-gene z-score."""
    dense = X.toarray().astype(np.float32, copy=False)
    dense = np.log1p(dense)
    mu = dense.mean(axis=0, keepdims=True)
    sd = dense.std(axis=0, keepdims=True) + 1e-8
    Z = (dense - mu) / sd
    Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
    return Z.astype(np.float32)


def top_variable_genes(Z: np.ndarray, *, max_genes: int) -> np.ndarray:
    """Return indices of top variable genes from a dense (cells x genes) matrix."""
    var = Z.var(axis=0)
    k = min(int(max_genes), Z.shape[1])
    return np.argsort(var)[::-1][:k]
