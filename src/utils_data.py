"""
Utilities to download and load public sequencing data.

Supported loaders:
- PBMC 3k (10x Genomics): Matrix Market bundle -> DataFrame (cells x genes)
- Generic 10x Matrix Market URL: tar.gz -> DataFrame (cells x genes)
- GEO Series Matrix by accession (GSE): text.gz -> DataFrame (samples x probes/genes)
"""
from __future__ import annotations
import os
import tarfile
import gzip
import io
import requests
import numpy as np
import pandas as pd
from scipy.io import mmread

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

PBMC3K_URL = "https://cf.10xgenomics.com/samples/cell-exp/3.0.0/pbmc_3k/pbmc_3k_filtered_feature_bc_matrix.tar.gz"


def ensure_dir(path: os.PathLike | str) -> None:
    os.makedirs(path, exist_ok=True)


def _extract_tar_gz(tar_path: str, extract_dir: str) -> None:
    extract_root = Path(extract_dir).resolve()
    extract_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tar:
        members = tar.getmembers()
        for m in members:
            member_path = (extract_root / m.name).resolve()
            if not str(member_path).startswith(str(extract_root)):
                raise RuntimeError(f"Unsafe tar member path: {m.name}")
        tar.extractall(path=str(extract_root))


def download_pbmc3k(out_dir: str) -> str:
    """
    Download PBMC 3k filtered feature bc matrix tar.gz into out_dir.
    Returns path to extracted folder containing matrix.mtx.gz, barcodes.tsv.gz, features.tsv.gz
    """
    ensure_dir(out_dir)
    tar_path = os.path.join(out_dir, "pbmc_3k_filtered_feature_bc_matrix.tar.gz")
    extract_dir = os.path.join(out_dir, "pbmc3k")

    if not os.path.exists(extract_dir):
        print("Downloading PBMC3K...")
        with requests.get(PBMC3K_URL, timeout=600, stream=True) as r:
            r.raise_for_status()
            with open(tar_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        print("Extracting...")
        _extract_tar_gz(tar_path, extract_dir)
    else:
        print("PBMC3K already extracted.")

    # In 10x bundle, files are in a subfolder. Find them.
    flist = os.listdir(extract_dir)
    sub = None
    for name in flist:
        p = os.path.join(extract_dir, name)
        if os.path.isdir(p):
            sub = p
            break
    return sub or extract_dir


def download_10x_mtx(url: str, out_dir: str, name: str = "tenx") -> str:
    """
    Download a generic 10x Matrix Market tar.gz (containing matrix.mtx.gz, barcodes.tsv.gz, features.tsv.gz).
    Returns path to extracted folder.
    """
    ensure_dir(out_dir)
    tar_path = os.path.join(out_dir, f"{name}.tar.gz")
    extract_dir = os.path.join(out_dir, name)
    if not os.path.exists(extract_dir):
        print(f"Downloading 10x bundle from {url}...")
        with requests.get(url, timeout=600, stream=True) as r:
            r.raise_for_status()
            with open(tar_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        print("Extracting...")
        _extract_tar_gz(tar_path, extract_dir)
    else:
        print("10x bundle already extracted.")
    # Return subfolder if present
    flist = os.listdir(extract_dir)
    for name in flist:
        p = os.path.join(extract_dir, name)
        if os.path.isdir(p):
            return p
    return extract_dir


def _read_gzip_text(path: str) -> list[str]:
    with gzip.open(path, "rt") as f:
        return [line.strip() for line in f]


def load_matrix_market_bundle(folder: str) -> pd.DataFrame:
    """
    Given folder containing matrix.mtx.gz, barcodes.tsv.gz, features.tsv.gz, return DataFrame.
    DataFrame shape: cells x genes, filled with counts.
    """
    mtx_path = os.path.join(folder, "matrix.mtx.gz")
    barcodes_path = os.path.join(folder, "barcodes.tsv.gz")
    features_path = os.path.join(folder, "features.tsv.gz")

    # read matrix
    with gzip.open(mtx_path, "rb") as f:
        buf = io.BytesIO(f.read())
    sparse = mmread(buf).tocsr()

    cells = _read_gzip_text(barcodes_path)
    features = _read_gzip_text(features_path)
    # features.tsv has columns: gene_id\tgene_name\tfeature_type
    gene_names = [line.split("\t")[1] if "\t" in line else line for line in features]

    df = pd.DataFrame(sparse.toarray(), index=cells, columns=gene_names)
    return df


def _geo_series_matrix_url(gse: str) -> str:
    # Compute series grouping directory, e.g., GSE65472 -> GSE65nnn
    try:
        n = int(gse.replace("GSE", ""))
    except Exception:
        raise ValueError(f"Invalid GSE accession: {gse}")
    group = n // 1000
    return f"https://ftp.ncbi.nlm.nih.gov/geo/series/GSE{group}nnn/{gse}/matrix/{gse}_series_matrix.txt.gz"


def download_geo_series_matrix(gse: str, out_dir: str) -> str:
    """
    Download GEO Series Matrix file (.txt.gz) for a given GSE accession.
    Returns path to the downloaded gzip file.
    """
    ensure_dir(out_dir)
    url = _geo_series_matrix_url(gse)
    out_path = os.path.join(out_dir, f"{gse}_series_matrix.txt.gz")
    if not os.path.exists(out_path):
        print(f"Downloading GEO Series Matrix: {gse}...")
        r = requests.get(url, timeout=300)
        r.raise_for_status()
        with open(out_path, "wb") as f:
            f.write(r.content)
    else:
        print("GEO Series Matrix already downloaded.")
    return out_path


def load_geo_series_matrix(path: str) -> pd.DataFrame:
    """
    Load GEO Series Matrix (.txt.gz) into DataFrame.
    Returns samples x probes/genes. This is typically bulk expression.
    """
    # Many header lines start with '!'. Use comment='!' to skip them.
    df = pd.read_csv(path, sep="\t", compression="gzip", comment="!", header=0)
    # Expect first column to be ID_REF or gene identifier.
    id_col = df.columns[0]
    df = df.set_index(id_col)
    # Transpose to samples x features if needed; series matrix often has genes as rows.
    df = df.T
    # Convert to numeric where possible
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.fillna(0.0)
    return df


if __name__ == "__main__":
    # Test PBMC 3k
    out = download_pbmc3k(str(DATA_DIR))
    df = load_matrix_market_bundle(out)
    print("PBMC3k:", df.shape)
    # Test GEO (small GSE may be required)
    # gse_path = download_geo_series_matrix("GSE1000", "../data")
    # geo_df = load_geo_series_matrix(gse_path)
    # print("GEO:", geo_df.shape)
