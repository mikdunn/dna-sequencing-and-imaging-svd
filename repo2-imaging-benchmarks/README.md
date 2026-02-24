# Repo 2 — Imaging Benchmarks

This subproject is the **benchmark harness**. It runs corruption + denoise method grids on a dataset and writes a report folder:

- `figures/` (qualitative grids)
- `tables/results.csv` (per-sample metrics)
- `tables/summary.csv` (aggregated metrics)
- `configs/run.json`

## Install (editable)

From the monorepo root:

```bash
pip install -e repo1-denoise-kernels
pip install -e repo2-imaging-benchmarks
```

## Run

```bash
# Smoke dataset (no downloads)
python -m imaging_benchmarks.cli run --dataset cells3d_smoke --method svd_global --rank 20

# BBBC anchors (downloads zips; cached under ./data/bbbc/)
python -m imaging_benchmarks.cli run --dataset BBBC039 --max_samples 5 --method svd_global --energy 0.99
python -m imaging_benchmarks.cli run --dataset BBBC026 --max_samples 5 --method patch_pod --energy 0.95

# M1 preset grid (both BBBC039 + BBBC026)
python -m imaging_benchmarks.cli m1 --max_samples 5
```
