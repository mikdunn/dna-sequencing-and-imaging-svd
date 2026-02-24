"""Repo 3: CNN + SVD tools (analysis-only).

Torch-based feature extraction is optional and available behind the extra:
`cnn-svd-tools[torch]`.
"""

from .svd import low_rank_approx, svd_spectrum

__all__ = [
	"low_rank_approx",
	"svd_spectrum",
]
