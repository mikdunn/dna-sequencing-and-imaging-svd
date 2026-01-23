# dna-sequencing-and-imaging-svd

This repository contains Python recreations of several MATLAB demos for graph analysis,
image SVD, dimensionality reduction, time-series (ARIMA), and tensor decompositions.

## Setup

1) Create a virtual environment (optional) and install dependencies:

```
pip install -r requirements.txt
```

2) Ensure you run commands from the repository root.

Outputs (figures and images) are saved to `outputs/`.

## Scripts

- `src/page_rank_examples.py` — PageRank demos with damping factor comparisons.
- `src/imagesvd.py` — SVD-based image compression; save reconstructed image.
- `src/kmat.py` — Utility to create a matrix from k-means cluster labels.
- `src/network_examples.py` — Random/scale-free/small-world graphs and centralities.
- `src/fiedler_partition_example.py` — Fiedler vector partitioning demonstration.
- `src/dim_reduction_demo.py` — PCA, t-SNE, Laplacian Eigenmaps on synthetic data.
- `src/arima_overview.py` — Seasonal ARIMA forecast on AirPassengers dataset.
- `src/tensor_examples.py` — Basic tensor operations, CP and Tucker decompositions.
 - `src/utils_data.py` — Download & parse public single-cell dataset (PBMC 3k).
 - `src/public_seq_pipeline.py` — General pipeline to run dimensional reduction, clustering, networks, PageRank, Fiedler, and SVD on PBMC 3k.

## How to run

Examples (Windows, from repo root):

```
# PageRank figures
python -m src.page_rank_examples

# Image SVD (uses a sample image if omitted)
python -m src.imagesvd --rank 50
python -m src.imagesvd --image path/to/image.png --rank 100

# Network types and centralities
python -m src.network_examples

# Fiedler vector partition
python -m src.fiedler_partition_example

# Dimensional reduction (Swiss roll + Laplacian Eigenmaps)
python -m src.dim_reduction_demo --data swiss --method lapEigen --n 1000

# ARIMA overview (AirPassengers)
python -m src.arima_overview --dataset airline --transform log --d 1

# Tensor demos
python -m src.tensor_examples

# Public single-cell pipeline (PBMC 3k)
python -m src.public_seq_pipeline
# Smoke test (quick run of all modules, uses dry-run for public pipeline)
python -m src.smoke_test

### Pipeline CLI options

Select source and tune thresholds:

```
# Default PBMC 3k
python -m src.public_seq_pipeline --source pbmc3k --n_clusters 10 --max_genes 300 --corr_thresh 0.3 --svd_image

# Generic 10x Matrix Market tar.gz (matrix.mtx.gz + features.tsv.gz + barcodes.tsv.gz inside)
python -m src.public_seq_pipeline --source 10x_url --mm_url https://example.com/path/to/filtered_feature_bc_matrix.tar.gz --n_clusters 12

# GEO Series Matrix (bulk expression)
python -m src.public_seq_pipeline --source geo_gse --gse GSE65472 --n_clusters 8 --max_genes 500 --corr_thresh 0.4
```

Flags:
- `--n_clusters` KMeans clusters
- `--max_genes` top variable genes used to build co-expression network
- `--corr_thresh` absolute Pearson correlation threshold for edge creation
- `--svd_image` also generate SVD visualization of expression heatmap (subsampled)
```

## Notes

- Some scripts optionally require internet access for dataset download (e.g., AirPassengers via RDatasets). If offline, a synthetic series is used.
- If figures are not appearing, check that `outputs/` exists and that you are running from the repository root.
