"""
Lightweight smoke tests for modules to verify they execute and write outputs.
Uses minimal settings and a dry-run for the public pipeline to avoid downloads.
"""
from __future__ import annotations
import os
from pathlib import Path
import importlib

# Ensure we're running from repo root
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)


def run_module(mod_name: str, main_func: str | None = None):
    """Run a module in-process by calling a function (default: main) if present."""
    print(f"[SMOKE] {mod_name}")
    mod = importlib.import_module(mod_name)
    func_name = main_func or ("main" if hasattr(mod, "main") else None)
    if func_name is None:
        raise AttributeError(f"{mod_name} has no callable entrypoint")
    getattr(mod, func_name)()


def run_cli_module(mod_name: str, *args: str) -> None:
    """Run a module via `python -m ...` so __main__ blocks execute."""
    import subprocess, sys
    cmd = [sys.executable, "-m", mod_name, *args]
    print("[SMOKE]", " ".join(cmd))
    res = subprocess.run(cmd, cwd=str(ROOT))
    if res.returncode != 0:
        raise SystemExit(f"{mod_name} failed")


def main():
    # Set non-interactive backend
    import matplotlib
    matplotlib.use("Agg")

    # Simple modules that produce figures
    run_cli_module("src.page_rank_examples")
    run_module("src.imagesvd")
    run_cli_module("src.network_examples")
    run_module("src.fiedler_partition_example")
    run_module("src.dim_reduction_demo")
    run_module("src.arima_overview")
    run_cli_module("src.tensor_examples")

    # Public pipeline in dry-run mode via CLI
    run_cli_module(
        "src.public_seq_pipeline",
        "--dry_run",
        "--svd_image",
        "--n_clusters",
        "4",
        "--max_genes",
        "100",
    )

    print("[SMOKE] All tests completed. Outputs in:", OUT)


if __name__ == "__main__":
    main()
