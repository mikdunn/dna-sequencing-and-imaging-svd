from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from .metrics import psnr, ssim
from .types import Sample, DenoiseResult
from .utils_io import ensure_dir, write_json


def write_results_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    if not rows:
        return
    # Union of keys across all rows (grid runs may add per-method fields)
    fieldnames: list[str] = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                fieldnames.append(k)
                seen.add(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_summary_csv(path: Path, rows: list[dict[str, Any]], *, group_keys: list[str]) -> None:
    """Aggregate a results table into grouped summary metrics."""
    ensure_dir(path.parent)
    if not rows:
        return

    def _get_float(r: dict[str, Any], key: str) -> float:
        try:
            return float(r.get(key, float("nan")))
        except Exception:
            return float("nan")

    groups: dict[tuple, list[dict[str, Any]]] = {}
    for r in rows:
        g = tuple(r.get(k, "") for k in group_keys)
        groups.setdefault(g, []).append(r)

    out_rows: list[dict[str, Any]] = []
    for g, items in groups.items():
        ps = np.asarray([_get_float(it, "psnr") for it in items], dtype=np.float64)
        ss = np.asarray([_get_float(it, "ssim") for it in items], dtype=np.float64)
        rt = np.asarray([_get_float(it, "runtime_s") for it in items], dtype=np.float64)

        row: dict[str, Any] = {k: v for k, v in zip(group_keys, g)}
        row.update(
            {
                "n": int(len(items)),
                "psnr_mean": float(np.nanmean(ps)),
                "psnr_median": float(np.nanmedian(ps)),
                "ssim_mean": float(np.nanmean(ss)),
                "ssim_median": float(np.nanmedian(ss)),
                "runtime_s_mean": float(np.nanmean(rt)),
                "runtime_s_median": float(np.nanmedian(rt)),
            }
        )
        out_rows.append(row)

    # Stable sorting
    out_rows.sort(key=lambda r: tuple(str(r.get(k, "")) for k in group_keys))
    write_results_csv(path, out_rows)


def save_grid(true_img: np.ndarray, noisy: np.ndarray, denoised: np.ndarray, out_path: Path, title: str) -> None:
    fig = plt.figure(figsize=(12, 4))
    ax1 = fig.add_subplot(1, 3, 1)
    ax1.imshow(true_img, cmap="gray")
    ax1.set_title("True")
    ax1.axis("off")

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.imshow(noisy, cmap="gray")
    ax2.set_title("Noisy")
    ax2.axis("off")

    ax3 = fig.add_subplot(1, 3, 3)
    ax3.imshow(denoised, cmap="gray")
    ax3.set_title("Denoised")
    ax3.axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def evaluate_one(sample: Sample, noisy: np.ndarray, result: DenoiseResult) -> dict[str, Any]:
    return {
        "sample_id": sample.sample_id,
        "psnr": psnr(sample.image, result.denoised),
        "ssim": ssim(sample.image, result.denoised),
        "method": str(result.diagnostics.get("method", "")),
    }


def timed_call(fn, *args, **kwargs):
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    t1 = time.perf_counter()
    return out, (t1 - t0)


def write_run_config(out_dir: Path, run_config: dict[str, Any]) -> None:
    write_json(out_dir / "configs" / "run.json", run_config)
