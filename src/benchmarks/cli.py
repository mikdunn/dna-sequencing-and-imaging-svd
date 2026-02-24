from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from .config import CorruptionConfig, MethodConfig, RunConfig
from .corruption import gaussian_noise, poisson_gaussian_noise
from .datasets import Cells3DSmokeDataset, BBBCManifestDataset, BBBCZipImageSet, BBBCZipSpec
from .methods import get_method
from .reporting import (
    evaluate_one,
    save_grid,
    timed_call,
    write_results_csv,
    write_summary_csv,
    write_run_config,
)


ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_OUT_ROOT = ROOT / "outputs" / "benchmarks"
DEFAULT_DATA_DIR = ROOT / "data"


BBBC039 = BBBCZipSpec(
    dataset_id="BBBC039",
    zip_url="https://data.broadinstitute.org/bbbc/BBBC039/images.zip",
    citation="BBBC039v1 (Caicedo et al. 2018) via BBBC; see https://bbbc.broadinstitute.org/BBBC039",
)

BBBC026 = BBBCZipSpec(
    dataset_id="BBBC026",
    zip_url="https://data.broadinstitute.org/bbbc/BBBC026/BBBC026_v1_images.zip",
    citation="BBBC026v1 (Logan et al. 2015) via BBBC; see https://bbbc.broadinstitute.org/BBBC026",
)


def _parse_args():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run")
    run.add_argument(
        "--dataset",
        type=str,
        default="cells3d_smoke",
        choices=["cells3d_smoke", "BBBC039", "BBBC026", "bbbc_manifest"],
        help="Dataset choice",
    )
    run.add_argument("--manifest", type=str, default=None, help="Path to BBBC manifest JSON (required for bbbc_manifest)")
    run.add_argument("--out", type=str, default=str(DEFAULT_OUT_ROOT), help="Output root (default: outputs/benchmarks)")
    run.add_argument("--data_dir", type=str, default=str(DEFAULT_DATA_DIR), help="Data cache dir (default: ./data)")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--max_samples", type=int, default=5, help="Limit number of samples (for quick runs)")

    # Corruption options (M0: a single corruption choice)
    run.add_argument("--corruption", choices=["gaussian", "poisson_gaussian"], default="poisson_gaussian")
    run.add_argument("--sigma", type=float, default=0.03)
    run.add_argument("--peak", type=float, default=30.0)

    # Method options (M0: run one method)
    run.add_argument(
        "--method",
        choices=["identity", "svd_global", "patch_pod", "hankel_scanline_svd", "nonlocal_lowrank_svd"],
        default="svd_global",
    )
    run.add_argument("--rank", type=int, default=20, help="Rank for methods that support it")
    run.add_argument("--energy", type=float, default=None, help="Energy for methods that support it")
    run.add_argument("--patch_size", type=int, default=8)
    run.add_argument("--stride", type=int, default=4)
    run.add_argument("--window", type=int, default=40)
    run.add_argument("--blend", type=float, default=0.5)
    run.add_argument("--group_size", type=int, default=16)
    run.add_argument("--search_radius", type=int, default=3)
    run.add_argument("--nl_rank", type=int, default=4, help="Rank for nonlocal_lowrank_svd")

    m1 = sub.add_parser("m1", help="Run M1 preset grid on BBBC039 + BBBC026")
    m1.add_argument("--out", type=str, default=str(DEFAULT_OUT_ROOT), help="Output root (default: outputs/benchmarks)")
    m1.add_argument("--data_dir", type=str, default=str(DEFAULT_DATA_DIR), help="Data cache dir (default: ./data)")
    m1.add_argument("--seed", type=int, default=0)
    m1.add_argument("--max_samples", type=int, default=5, help="Limit number of samples per dataset")
    m1.add_argument("--corruption", choices=["gaussian", "poisson_gaussian"], default="poisson_gaussian")
    m1.add_argument("--sigma", type=float, default=0.03)
    m1.add_argument("--peak", type=float, default=30.0)

    return p.parse_args()


def _build_method_params(args) -> dict:
    if args.method == "identity":
        return {}
    if args.method == "svd_global":
        return {"rank": args.rank, "energy": args.energy}
    if args.method == "patch_pod":
        return {
            "patch_size": args.patch_size,
            "stride": args.stride,
            "rank": args.rank,
            "energy": args.energy,
        }
    if args.method == "hankel_scanline_svd":
        return {
            "window": args.window,
            "rank": args.rank,
            "energy": args.energy,
            "blend": args.blend,
        }
    if args.method == "nonlocal_lowrank_svd":
        return {
            "patch_size": args.patch_size,
            "stride": args.stride,
            "group_size": args.group_size,
            "search_radius": args.search_radius,
            "rank": args.nl_rank,
        }
    raise SystemExit(f"Unknown method: {args.method}")


def main():
    args = _parse_args()

    out_root = Path(args.out)
    data_dir = Path(args.data_dir)
    run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    out_dir = out_root / run_id

    if args.cmd == "m1":
        out_dir = out_root / f"{run_id}_m1"
        corruption = (
            CorruptionConfig("gaussian", {"sigma": args.sigma})
            if args.corruption == "gaussian"
            else CorruptionConfig("poisson_gaussian", {"peak": args.peak, "sigma": args.sigma})
        )

        datasets = [
            BBBCZipImageSet(BBBC039, data_dir=data_dir),
            BBBCZipImageSet(BBBC026, data_dir=data_dir),
        ]

        methods = [
            MethodConfig("identity", {}),
            MethodConfig("svd_global", {"energy": 0.95}),
            MethodConfig("patch_pod", {"patch_size": 8, "stride": 4, "energy": 0.95}),
            MethodConfig("hankel_scanline_svd", {"window": 40, "energy": 0.95, "blend": 0.5}),
            # Keep stride coarse; this baseline can be expensive on full-size BBBC fields
            MethodConfig(
                "nonlocal_lowrank_svd",
                {"patch_size": 8, "stride": 16, "group_size": 16, "search_radius": 3, "rank": 4},
            ),
        ]

        write_run_config(
            out_dir,
            {
                "preset": "m1",
                "datasets": [d.dataset_id for d in datasets],
                "seed": int(args.seed),
                "max_samples": int(args.max_samples),
                "corruptions": [corruption.__dict__],
                "methods": [m.__dict__ for m in methods],
            },
        )

        rows = []
        for ds in datasets:
            for i, sample_id in enumerate(ds.index()):
                if i >= int(args.max_samples):
                    break
                sample = ds.load(sample_id)

                if corruption.kind == "gaussian":
                    noisy = gaussian_noise(sample.image, sigma=float(corruption.params["sigma"]), seed=args.seed)
                else:
                    noisy = poisson_gaussian_noise(
                        sample.image,
                        peak=float(corruption.params["peak"]),
                        sigma=float(corruption.params["sigma"]),
                        seed=args.seed,
                    )

                for method in methods:
                    method_fn = get_method(method.method_id)
                    result, runtime_s = timed_call(method_fn, noisy, **method.params)
                    result.diagnostics["runtime_s"] = float(runtime_s)

                    row = evaluate_one(sample, noisy, result)
                    row.update(
                        {
                            "dataset": ds.dataset_id,
                            "corruption": corruption.kind,
                            "seed": int(args.seed),
                            "runtime_s": float(runtime_s),
                            "method_id": method.method_id,
                            "method_params": str(method.params),
                            "rank": int(result.diagnostics.get("rank", -1))
                            if result.diagnostics.get("rank") is not None
                            else -1,
                            "energy_at_rank": float(result.diagnostics.get("energy_at_rank", float("nan"))),
                        }
                    )
                    rows.append(row)

                    # Save a grid only for the first sample of each dataset (keeps output compact)
                    if i == 0:
                        fig_name = f"{ds.dataset_id}_{sample.sample_id}_{corruption.kind}_{method.method_id}.png"
                        safe_id = fig_name.replace("/", "_")
                        save_grid(
                            sample.image,
                            noisy,
                            result.denoised,
                            out_dir / "figures" / safe_id,
                            title=safe_id,
                        )

        write_results_csv(out_dir / "tables" / "results.csv", rows)
        write_summary_csv(out_dir / "tables" / "summary.csv", rows, group_keys=["dataset", "corruption", "method_id"])
        print("Wrote report to:", out_dir)
        return

    if args.dataset == "cells3d_smoke":
        ds = Cells3DSmokeDataset()
    elif args.dataset == "BBBC039":
        ds = BBBCZipImageSet(BBBC039, data_dir=data_dir)
    elif args.dataset == "BBBC026":
        ds = BBBCZipImageSet(BBBC026, data_dir=data_dir)
    elif args.dataset == "bbbc_manifest":
        if not args.manifest:
            raise SystemExit("--manifest is required for dataset=bbbc_manifest")
        ds = BBBCManifestDataset(Path(args.manifest), data_dir=data_dir)
    else:
        raise SystemExit(f"Unknown dataset: {args.dataset}")

    if args.corruption == "gaussian":
        corruption = CorruptionConfig("gaussian", {"sigma": args.sigma})
    else:
        corruption = CorruptionConfig("poisson_gaussian", {"peak": args.peak, "sigma": args.sigma})

    method_params = _build_method_params(args)
    method = MethodConfig(args.method, method_params)

    run_cfg = RunConfig(
        dataset_id=getattr(ds, "dataset_id", args.dataset),
        seed=int(args.seed),
        corruptions=[corruption],
        methods=[method],
    )
    write_run_config(out_dir, run_cfg.to_dict())

    method_fn = get_method(method.method_id)

    rows = []
    for i, sample_id in enumerate(ds.index()):
        if i >= int(args.max_samples):
            break
        sample = ds.load(sample_id)
        # Corrupt
        if corruption.kind == "gaussian":
            noisy = gaussian_noise(sample.image, sigma=float(corruption.params["sigma"]), seed=args.seed)
        else:
            noisy = poisson_gaussian_noise(
                sample.image,
                peak=float(corruption.params["peak"]),
                sigma=float(corruption.params["sigma"]),
                seed=args.seed,
            )

        result, runtime_s = timed_call(method_fn, noisy, **method.params)
        result.diagnostics["runtime_s"] = float(runtime_s)

        row = evaluate_one(sample, noisy, result)
        row.update(
            {
                "dataset": run_cfg.dataset_id,
                "corruption": corruption.kind,
                "seed": run_cfg.seed,
                "runtime_s": float(runtime_s),
                "method_id": method.method_id,
                "method_params": str(method.params),
                "rank": int(result.diagnostics.get("rank", -1)) if result.diagnostics.get("rank") is not None else -1,
                "energy_at_rank": float(result.diagnostics.get("energy_at_rank", float("nan"))),
            }
        )
        rows.append(row)

        # Save a single grid per sample (M0)
        fig_name = f"{sample.sample_id}_{corruption.kind}_{method.method_id}.png"
        save_grid(sample.image, noisy, result.denoised, out_dir / "figures" / fig_name, title=fig_name)

    write_results_csv(out_dir / "tables" / "results.csv", rows)
    print("Wrote report to:", out_dir)


if __name__ == "__main__":
    main()
