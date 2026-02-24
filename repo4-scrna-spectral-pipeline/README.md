# Repo 4 — scRNA-seq Spectral Pipeline (PBMC 3k)

This subproject is the **sequencing/scRNA-seq** side of the original plan: a reproducible, CPU-first pipeline that uses **low-rank structure + spectral embeddings** on a public dataset.

## Dataset

- Default: **10x Genomics PBMC 3k** filtered feature-barcode matrix
- Download URL is embedded in the pipeline and cached under `./data/`

## What it runs

- Load 10x Matrix Market bundle (sparse)
- Preprocess: filtering, log1p, per-gene z-score scaling
- Embeddings: PCA, t-SNE, SpectralEmbedding
- Clustering: KMeans
- Gene–gene coexpression network: thresholded correlations on top variable genes
- Graph analytics: PageRank + Fiedler partition visualization
- Low-rank diagnostics: singular value spectrum + cumulative energy

## Install (editable)

From the monorepo root:

```bash
pip install -e repo4-scrna-spectral-pipeline
```

## Run

```bash
# Dry run (synthetic)
python -m scrna_spectral.cli run --dry_run

# PBMC 3k (downloads, caches, runs)
python -m scrna_spectral.cli run --source pbmc3k --max_cells 3000 --max_genes 2000 --n_clusters 10
```

Outputs are written under `outputs/scrna/<run_id>/` with `figures/` and `tables/`.
