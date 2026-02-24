# dna-sequencing-and-imaging-svd

This repository demonstrates **how to use SVD and spectral methods on biological data**.

It includes two concrete case studies:

1) **Computational imaging:** low-rank structure for denoising / feature-preserving reconstruction
2) **Sequencing (scRNA-seq):** low-rank structure + spectral methods for exploratory analysis

The rest of the scripts are supporting linear algebra demos (PageRank, Fiedler vectors, tensors, ARIMA).

## Project layout (3-repo plan, monorepo-style)

This repo now contains **three clearly separated subprojects** (matching the earlier plan):

- **Repo 1 (kernels):** `repo1-denoise-kernels/` — installable library of classical denoising kernels
- **Repo 2 (benchmarks):** `repo2-imaging-benchmarks/` — installable benchmark harness (datasets + reports)
- **Repo 3 (CNN/SVD tools):** `repo3-cnn-svd-tools/` — scaffold for analysis-only CNN+SVD tooling
- **Repo 4 (scRNA-seq spectral):** `repo4-scrna-spectral-pipeline/` — installable PBMC3k scRNA-seq spectral pipeline

Editable install from the monorepo root:

```bash
pip install -e repo1-denoise-kernels
pip install -e repo2-imaging-benchmarks
pip install -e repo3-cnn-svd-tools
pip install -e repo4-scrna-spectral-pipeline
```

## Biological questions

- **Microscopy:** Can low-rank structure (SVD) separate signal from noise in fluorescence-style images while preserving biologically relevant structure?
- **scRNA-seq:** Can low-rank structure + spectral embeddings reveal cell-state structure and gene–gene modules in PBMC 3k?

## Workflow diagrams

### Microscopy (2D image baseline)

```mermaid
flowchart TD
	A[Input image] --> B[Optional: add synthetic noise]
	B --> C[Build matrix representation]
	C --> D[SVD]
	D --> E[Rank selection: fixed rank or energy cutoff]
	E --> F[Reconstruction]
	F --> G[Outputs: before/after, residual, singular spectrum]
```

### Sequencing (PBMC 3k pipeline)

```mermaid
flowchart TD
	A[Download/load counts] --> B[QC + log1p + scale]
	B --> C[Embeddings: PCA / t-SNE / Spectral]
	C --> D[KMeans clusters + kMat]
	B --> E[Co-expression network]
	E --> F[Centralities + PageRank + Fiedler]
	B --> G[Optional: SVD "expression image"]
	D --> H[Saved figures + tables]
	F --> H
	G --> H
```

## Setup

1) Create a virtual environment (optional) and install dependencies:

```
pip install -r requirements.txt
```

2) Ensure you run commands from the repository root.

Outputs (figures and images) are saved to `outputs/`.

Downloaded datasets are cached under `data/` by default (see `data/README.md`).

## Scripts

- `src/page_rank_examples.py` — PageRank demos with damping factor comparisons.
- `src/imagesvd.py` — SVD-based image reconstruction; saves reconstruction + singular value spectrum + comparison figure.
- `src/microscopy_svd_case_study.py` — Fluorescence-style 2D case study (cells3d slice + synthetic noise + rank sweep).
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
# Choose rank by energy (e.g. keep 99% of squared singular value energy)
python -m src.imagesvd --image path/to/image.png --energy 0.99

# Microscopy case study (fluorescence-style example)
python -m src.microscopy_svd_case_study --ranks 5 10 20 50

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
# Explicit data cache directory (default is ./data)
python -m src.public_seq_pipeline --data_dir data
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

## Reproducibility quick checks

```bash
# Runs all demos quickly and validates the sequencing pipeline via --dry_run
python -m src.smoke_test
```

## Benchmarks (seed of future Repo 2)

This repo now includes a small benchmark harness under `src/benchmarks/`.

Smoke benchmark (no downloads; uses a built-in microscopy-like slice):

```bash
python -m src.benchmarks.cli run --dataset cells3d_smoke --method svd_global --rank 20
```

Common BBBC anchors (downloads + caches under `./data/bbbc/`):

```bash
# BBBC039: 200 Hoechst/DNA fields of view (~78MB zip)
python -m src.benchmarks.cli run --dataset BBBC039 --max_samples 5 --method svd_global --energy 0.99

# BBBC026: 864 nuclear PNGs (~402MB zip)
python -m src.benchmarks.cli run --dataset BBBC026 --max_samples 5 --method svd_global --rank 20

# M1 preset grid (runs both BBBC039 + BBBC026 and writes tables/results.csv + tables/summary.csv)
python -m src.benchmarks.cli m1 --max_samples 5
```

BBBC benchmark (manifest-driven; fill in URLs/IDs):

```bash
python -m src.benchmarks.cli run \
	--dataset bbbc_manifest \
	--manifest src/benchmarks/datasets/manifests/BBBC_ANCHOR_2D_TEMPLATE.json \
	--method svd_global --energy 0.99
```
