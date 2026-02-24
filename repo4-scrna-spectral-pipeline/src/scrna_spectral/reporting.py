from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def save_svd_spectrum(s: np.ndarray, out_path: Path, *, title: str) -> None:
    s = np.asarray(s, dtype=np.float64)
    ss = np.square(s)
    energy = np.cumsum(ss) / max(np.sum(ss), 1e-12)

    fig = plt.figure(figsize=(10, 4))
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(s, lw=1)
    ax1.set_yscale("log")
    ax1.set_title("Singular values")
    ax1.set_xlabel("index")

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.plot(energy, lw=1)
    ax2.set_title("Cumulative energy")
    ax2.set_xlabel("rank")
    ax2.set_ylim(0, 1.01)

    fig.suptitle(title)
    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
