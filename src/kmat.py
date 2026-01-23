"""
kMat utility: create a matrix from k-means cluster labels.

If labels[i] == labels[j], A[i,j] = labels[i]; else A[i,j] = 0.
Recreates MATLAB function kMat.m.
"""
from __future__ import annotations
import numpy as np


def kMat(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels)
    if labels.ndim != 1:
        raise ValueError("labels must be a 1-D array")
    n = labels.shape[0]
    A = np.zeros((n, n), dtype=int)
    # Vectorized approach: for each unique cluster, set block entries
    for k in np.unique(labels):
        idx = np.where(labels == k)[0]
        A[np.ix_(idx, idx)] = int(k)
    return A


if __name__ == "__main__":
    # Quick self-test
    labels = np.array([1, 1, 2, 3, 2])
    A = kMat(labels)
    print(A)
