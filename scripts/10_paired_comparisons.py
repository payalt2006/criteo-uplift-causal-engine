"""Run paired Poisson(1) bootstrap Qini comparisons vs propensity on saved OOF predictions."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from uplift.config import apply_thread_limits, load_config, resolve_path
from uplift.data import OUTCOMES
from uplift.evaluation import paired_bootstrap_diff

MODEL_ORDER: tuple[str, ...] = (
    "random",
    "propensity",
    "s_learner",
    "t_learner",
    "x_learner",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample-frac",
        type=float,
        default=1.0,
        help="Optional row sampling fraction in (0, 1] for fast smoke testing.",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=None,
        help="Shared Poisson(1) bootstrap replicates (defaults to evaluation.n_bootstrap).",
    )
    parser.add_argument(
        "--reference",
        type=str,
        default="propensity",
        choices=list(MODEL_ORDER),
        help="Reference model to compare against (default 'propensity').",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output JSON path (defaults to results/paired_comparisons.json).",
    )
    return parser.parse_args()


def main() -> None:
    t_start = time.perf_counter()
    args = parse_args()
    if not (0.0 < args.sample_frac <= 1.0):
        raise ValueError(f"--sample-frac must lie in (0, 1], got {args.sample_frac}")

    cfg = load_config(args.config)
    max_threads = min(int(cfg["compute"]["max_threads"]), 8)
    apply_thread_limits(max_threads)

    seed = int(cfg["project"]["seed"])
    eval_cfg = cfg["evaluation"]
    train_cfg = cfg["training"]
    data_cfg = cfg["data"]

    oof_dir = resolve_path(train_cfg["oof_dir"])
    results_dir = resolve_path(train_cfg["results_dir"])
    output_path = (
        resolve_path(args.output)
        if args.output is not None
        else results_dir / "paired_comparisons.json"
    )

    n_points = int(eval_cfg["n_curve_points"])
    n_boot = int(args.n_boot) if args.n_boot is not None else int(eval_cfg["n_bootstrap"])
    ci_level = float(eval_cfg["ci_level"])
    treatment_col = str(data_cfg["treatment"])
    reference = str(args.reference)

    by_outcome: dict[str, Any] = {}
    evaluated_outcomes: list[str] = []

    for outcome in OUTCOMES:
        oof_path = oof_dir / f"oof_{outcome}.parquet"
        if not oof_path.exists():
            print(f"[warn] Missing {oof_path}; skipping outcome {outcome}.")
            continue
        evaluated_outcomes.append(outcome)

        t0 = time.perf_counter()
        df = pl.read_parquet(oof_path)
        if args.sample_frac < 1.0:
            df = df.sample(fraction=args.sample_frac, seed=seed, with_replacement=False)

        n_rows = df.height
        y_arr = df[outcome].to_numpy().astype(np.int8, copy=False)
        t_arr = df[treatment_col].to_numpy().astype(np.int8, copy=False)
        scores_by_model = {
            name: df[f"score_{name}"].to_numpy().astype(np.float64, copy=False)
            for name in MODEL_ORDER
        }
        del df
        gc.collect()

        paired_res = paired_bootstrap_diff(
            y_arr,
            t_arr,
            scores_by_model,
            reference=reference,
            n_points=n_points,
            n_boot=n_boot,
            ci_level=ci_level,
            seed=seed,
        )
        elapsed = time.perf_counter() - t0
        del y_arr, t_arr, scores_by_model
        gc.collect()

        by_outcome[outcome] = {
            "oof_parquet_path": oof_path.relative_to(resolve_path(".")).as_posix(),
            "row_count": int(n_rows),
            "runtime_s": round(elapsed, 3),
            **paired_res,
        }

        print(
            f"\n[outcome={outcome}] N={n_rows:,}, ref={reference} "
            f"(Qini={paired_res['reference_qini']:.6f}) | {elapsed:.2f}s"
        )
        for model_name, stats in paired_res["comparisons"].items():
            print(
                f"  {model_name:10s} - {reference}: "
                f"diff={stats['estimate']:+.6f} "
                f"(mean={stats['mean']:+.6f}, "
                f"95% CI [{stats['ci_low']:+.6f}, {stats['ci_high']:+.6f}], "
                f"share>0={stats['share_gt_zero']:.3f})"
            )

    if not evaluated_outcomes:
        raise FileNotFoundError(
            f"No OOF prediction files found in {oof_dir}. Run scripts/03_train_evaluate.py first."
        )

    total_runtime = time.perf_counter() - t_start
    payload: dict[str, Any] = {
        "run_metadata": {
            "outcomes_evaluated": evaluated_outcomes,
            "reference_model": reference,
            "sample_frac": float(args.sample_frac),
            "n_bootstrap": n_boot,
            "ci_level": ci_level,
            "n_curve_points": n_points,
            "seed": seed,
            "max_threads": max_threads,
            "total_runtime_s": round(total_runtime, 3),
        },
        "variance_note": (
            "Paired Poisson(1) bootstrap CIs use shared per-row weights across models and capture "
            "evaluation-sample variance only, holding out-of-fold model predictions fixed (not "
            "model-training variance across refits)."
        ),
        "by_outcome": by_outcome,
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    part_path = output_path.with_name(output_path.name + ".part")
    with part_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    part_path.replace(output_path)

    print(f"\nSaved paired comparisons -> {output_path} (total {total_runtime:.2f}s)")


if __name__ == "__main__":
    main()
