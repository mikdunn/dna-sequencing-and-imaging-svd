# Data policy

This repo is designed to be **reproducible without committing raw biological datasets**.

## Where data goes

- Default cache directory: `./data/`
- Scripts that download data accept `--data_dir` (see `python -m src.public_seq_pipeline --help`).

## What to put in git

- Do **not** commit raw datasets (microscopy stacks, 10x bundles, etc.).
- Do commit:
  - small, curated example figures (if you choose to add an `assets/` folder later)
  - scripts/notebooks that download and process public data

## Public datasets (anchors)

- **scRNA-seq (10x PBMC 3k)**: downloaded by `src/utils_data.py` via the official 10x URL.
- **Microscopy (BBBC)**: planned benchmark anchor(s). Add the chosen BBBC ID(s) + citation here once selected.

## Expected size

- PBMC 3k 10x filtered matrix: on the order of hundreds of MB after extraction.
