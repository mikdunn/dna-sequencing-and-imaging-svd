from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Sample:
    sample_id: str
    image: np.ndarray  # float32 in [0,1], shape (H,W)
    meta: dict[str, Any]


@dataclass(frozen=True)
class DenoiseResult:
    denoised: np.ndarray  # float32 in [0,1], shape (H,W)
    diagnostics: dict[str, Any]
