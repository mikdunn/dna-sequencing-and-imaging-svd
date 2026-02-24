from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import requests
from skimage import io
from skimage.util import img_as_float32

from .base import Dataset
from ..types import Sample


@dataclass(frozen=True)
class BBBCManifest:
    dataset_id: str
    citation: str
    samples: list[dict[str, Any]]


class BBBCManifestDataset(Dataset):
    """BBBC adapter driven by a manifest JSON.

    This avoids hard-coding BBBC IDs/URLs in code. Once you pick the BBBC anchor,
    you add a manifest file listing a small subset of representative 2D images.

    Manifest schema:
      {
        "dataset_id": "BBBC0XX",
        "citation": "...",
        "samples": [
          {"id": "img1", "url": "https://.../image.tif"},
          ...
        ]
      }

    Downloads are cached under data_dir/bbbc/<dataset_id>/.
    """

    def __init__(self, manifest_path: Path, *, data_dir: Path):
        self.manifest_path = manifest_path
        self.data_dir = data_dir
        self._manifest = self._load_manifest(manifest_path)
        self.dataset_id = self._manifest.dataset_id

    def _load_manifest(self, path: Path) -> BBBCManifest:
        obj = json.loads(path.read_text())
        return BBBCManifest(
            dataset_id=str(obj["dataset_id"]),
            citation=str(obj.get("citation", "")),
            samples=list(obj["samples"]),
        )

    def index(self):
        return [str(s["id"]) for s in self._manifest.samples]

    def load(self, sample_id: str) -> Sample:
        sample = None
        for s in self._manifest.samples:
            if str(s["id"]) == sample_id:
                sample = s
                break
        if sample is None:
            raise KeyError(sample_id)

        url = str(sample["url"])
        ext = Path(url).suffix or ".tif"
        cache_dir = self.data_dir / "bbbc" / self.dataset_id
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{sample_id}{ext}"

        if not cache_path.exists():
            r = requests.get(url, timeout=300)
            r.raise_for_status()
            cache_path.write_bytes(r.content)

        img = io.imread(str(cache_path))
        img = img_as_float32(img)
        if img.ndim == 3:
            # Best-effort: convert to first channel if multi-channel
            img = img[..., 0]
        img = np.clip(img, 0, 1)

        return Sample(
            sample_id=sample_id,
            image=img,
            meta={
                "source": "BBBC",
                "dataset_id": self.dataset_id,
                "url": url,
                "citation": self._manifest.citation,
            },
        )
