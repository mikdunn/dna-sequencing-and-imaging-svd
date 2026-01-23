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


def run_module(mod_name: str, main_func=None):
    print(f"[SMOKE] {mod_name}")
    mod = importlib.import_module(mod_name)
    if main_func:
        getattr(mod, main_func)()


def main():
    # Set non-interactive backend
    import matplotlib
    matplotlib.use("Agg")

    # Simple modules that produce figures
    run_module("src.page_rank_examples")
    run_module("src.imagesvd", "main")
    run_module("src.network_examples")
    run_module("src.fiedler_partition_example")
    run_module("src.dim_reduction_demo", "main")
    run_module("src.arima_overview", "main")
    run_module("src.tensor_examples")

    # Public pipeline in dry-run mode via CLI
    import subprocess, sys
    cmd = [sys.executable, "-m", "src.public_seq_pipeline", "--dry_run", "--svd_image", "--n_clusters", "4", "--max_genes", "100"]
    print("[SMOKE] public_seq_pipeline dry-run:", " ".join(cmd))
    res = subprocess.run(cmd, cwd=str(ROOT))
    if res.returncode != 0:
        raise SystemExit("public_seq_pipeline dry-run failed")

    print("[SMOKE] All tests completed. Outputs in:", OUT)


if __name__ == "__main__":
    main()
