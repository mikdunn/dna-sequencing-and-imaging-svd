from __future__ import annotations

import gzip
import io
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import requests
from scipy.io import mmread
from scipy.sparse import csr_matrix


PBMC3K_URL = "https://cf.10xgenomics.com/samples/cell-exp/3.0.0/pbmc_3k/pbmc_3k_filtered_feature_bc_matrix.tar.gz"


@dataclass(frozen=True)
class TenXBundle:
    matrix: csr_matrix  # cells x genes
    barcodes: list[str]
    gene_names: list[str]
    gene_ids: list[str]


def _safe_extract_tar_gz(tar_path: Path, extract_dir: Path) -> None:
    extract_root = extract_dir.resolve()
    extract_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(str(tar_path), "r:gz") as tar:
        members = tar.getmembers()
        for m in members:
            member_path = (extract_root / m.name).resolve()
            if not str(member_path).startswith(str(extract_root)):
                raise RuntimeError(f"Unsafe tar member path: {m.name}")
        tar.extractall(path=str(extract_root))


def download_pbmc3k(data_dir: Path) -> Path:
    """Download PBMC 3k tarball and extract it. Returns folder containing matrix.mtx.gz, barcodes.tsv.gz, features.tsv.gz."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    tar_path = data_dir / "pbmc_3k_filtered_feature_bc_matrix.tar.gz"
    extract_dir = data_dir / "pbmc3k"

    if not extract_dir.exists():
        with requests.get(PBMC3K_URL, timeout=600, stream=True) as r:
            r.raise_for_status()
            with tar_path.open("wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        _safe_extract_tar_gz(tar_path, extract_dir)

    # Find inner folder (10x bundles often have a single subdir)
    subdirs = [p for p in extract_dir.iterdir() if p.is_dir()]
    return subdirs[0] if subdirs else extract_dir


def _read_gzip_text(path: Path) -> list[str]:
    with gzip.open(str(path), "rt") as f:
        return [line.strip() for line in f]


def load_10x_folder_sparse(folder: Path) -> TenXBundle:
    folder = Path(folder)
    mtx_path = folder / "matrix.mtx.gz"
    barcodes_path = folder / "barcodes.tsv.gz"
    features_path = folder / "features.tsv.gz"

    with gzip.open(str(mtx_path), "rb") as f:
        buf = io.BytesIO(f.read())
    mat = mmread(buf).tocsr()

    barcodes = _read_gzip_text(barcodes_path)
    features = _read_gzip_text(features_path)

    gene_ids = []
    gene_names = []
    for line in features:
        parts = line.split("\t")
        if len(parts) >= 2:
            gene_ids.append(parts[0])
            gene_names.append(parts[1])
        else:
            gene_ids.append(line)
            gene_names.append(line)

    # 10x is genes x cells in many bundles; PBMC3k filtered is typically genes x cells.
    # Ensure cells x genes.
    if mat.shape[0] == len(gene_names) and mat.shape[1] == len(barcodes):
        mat = mat.T.tocsr()

    return TenXBundle(matrix=mat.astype(np.float32), barcodes=barcodes, gene_names=gene_names, gene_ids=gene_ids)
