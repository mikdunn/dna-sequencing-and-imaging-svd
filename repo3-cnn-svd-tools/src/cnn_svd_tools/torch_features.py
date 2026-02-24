from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class FeatureMaps:
    """Container for CNN feature maps."""

    name: str
    maps: np.ndarray  # (C, H, W)


def _require_torch() -> None:
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
    except Exception as e:
        raise RuntimeError(
            "Torch/Torchvision are required for CNN feature extraction. "
            "Install with: pip install -e \"repo3-cnn-svd-tools[torch]\""
        ) from e


def extract_resnet18_feature_maps(
    image_rgb: np.ndarray,
    *,
    layer: Literal["layer1", "layer2", "layer3", "layer4"] = "layer2",
    device: str = "cpu",
) -> FeatureMaps:
    """Extract feature maps from a pretrained ResNet-18.

    Parameters
    - image_rgb: (H,W,3) float in [0,1]
    - layer: which ResNet stage to read out

    Returns
    - FeatureMaps(name=f"resnet18:{layer}", maps=(C,H',W'))
    """
    _require_torch()

    import torch
    from torchvision.models import resnet18
    from torchvision.models.feature_extraction import create_feature_extractor
    from torchvision.models.resnet import ResNet18_Weights

    img = np.asarray(image_rgb)
    if img.ndim != 3 or img.shape[-1] != 3:
        raise ValueError("image_rgb must be (H,W,3)")

    img = np.clip(img.astype(np.float32, copy=False), 0.0, 1.0)

    weights = ResNet18_Weights.DEFAULT
    mean = np.asarray(weights.transforms().mean, dtype=np.float32)
    std = np.asarray(weights.transforms().std, dtype=np.float32)

    x = (img - mean) / std
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0)  # (1,3,H,W)

    model = resnet18(weights=weights).to(device)
    model.eval()

    extractor = create_feature_extractor(model, return_nodes={layer: layer})

    with torch.no_grad():
        out = extractor(x.to(device))
        fmap = out[layer].detach().cpu().float().squeeze(0)  # (C,H,W)

    return FeatureMaps(name=f"resnet18:{layer}", maps=fmap.numpy())


def feature_matrix_from_maps(maps: np.ndarray) -> np.ndarray:
    """Convert feature maps (C,H,W) to a 2D matrix (C, H*W)."""
    M = np.asarray(maps)
    if M.ndim != 3:
        raise ValueError("Expected maps with shape (C,H,W)")
    C, H, W = M.shape
    return M.reshape(C, H * W)
