from __future__ import annotations

import numpy as np
from skimage import data

from .base import Dataset
from ..types import Sample


class Cells3DSmokeDataset(Dataset):
    """Tiny built-in dataset for smoke tests.

    Uses a single 2D slice from skimage.data.cells3d.
    """

    dataset_id = "cells3d_smoke"

    def index(self):
        return ["cells3d_zmid_membrane"]

    def load(self, sample_id: str) -> Sample:
        if sample_id != "cells3d_zmid_membrane":
            raise KeyError(sample_id)

        vol = data.cells3d()  # (z, y, x, channels)
        z = vol.shape[0] // 2
        img = vol[z, :, :, 1].astype(np.float32)
        img = img - img.min()
        if img.max() > 0:
            img = img / img.max()

        return Sample(
            sample_id=sample_id,
            image=img,
            meta={
                "source": "skimage.data.cells3d",
                "channel": "membrane",
                "z": int(z),
            },
        )
