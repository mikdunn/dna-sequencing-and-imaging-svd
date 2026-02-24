from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import requests
from skimage import io
from skimage.util import img_as_float32

from .base import Dataset
from ..types import Sample


@dataclass(frozen=True)
class BBBCZipSpec:
    dataset_id: str
    zip_url: str
    citation: str


def _safe_extract_zip(zip_path: Path, extract_dir: Path) -> None:
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            name = member.filename
            # Skip directories
            if name.endswith("/"):
                continue
            # Prevent path traversal
            out_path = (extract_dir / name).resolve()
            if not str(out_path).startswith(str(extract_dir.resolve())):
                raise RuntimeError(f"Unsafe zip member path: {name}")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, out_path.open("wb") as dst:
                dst.write(src.read())


class BBBCZipImageSet(Dataset):
    """Download a BBBC image set provided as a single zip and expose individual images.

    This is a practical adapter for sets like:
    - BBBC039: images.zip (200 fields of view, Hoechst channel)
    - BBBC026: BBBC026_v1_images.zip (864 PNG, nuclear channel)

    The zip is cached under data_dir/bbbc/<dataset_id>/.
    Extracted images are stored under data_dir/bbbc/<dataset_id>/extracted/.
    """

    def __init__(self, spec: BBBCZipSpec, *, data_dir: Path):
        self.spec = spec
        self.dataset_id = spec.dataset_id
        self.data_dir = data_dir
        self.cache_dir = self.data_dir / "bbbc" / self.dataset_id
        self.zip_path = self.cache_dir / Path(spec.zip_url).name
        self.extract_dir = self.cache_dir / "extracted"

    def _ensure_downloaded_and_extracted(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if not self.zip_path.exists():
            with requests.get(self.spec.zip_url, timeout=600, stream=True) as r:
                r.raise_for_status()
                with self.zip_path.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)

        # Extract once
        marker = self.extract_dir / ".extracted"
        if not marker.exists():
            _safe_extract_zip(self.zip_path, self.extract_dir)
            marker.write_text("ok")

    def index(self) -> Iterable[str]:
        self._ensure_downloaded_and_extracted()
        # Any common image file extensions
        exts = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
        paths = []
        for p in self.extract_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in exts:
                paths.append(p)
        # Stable ordering
        paths.sort(key=lambda x: str(x).lower())
        # Use relative path from extract_dir as sample id
        return [str(p.relative_to(self.extract_dir)).replace("\\", "/") for p in paths]

    def load(self, sample_id: str) -> Sample:
        self._ensure_downloaded_and_extracted()
        p = (self.extract_dir / sample_id).resolve()
        if not p.exists():
            raise KeyError(sample_id)

        img = io.imread(str(p))
        img = img_as_float32(img)
        if img.ndim == 3:
            img = img[..., 0]
        img = np.clip(img, 0, 1)

        return Sample(
            sample_id=sample_id,
            image=img,
            meta={
                "source": "BBBC",
                "dataset_id": self.dataset_id,
                "zip_url": self.spec.zip_url,
                "citation": self.spec.citation,
                "path": str(p),
            },
        )
