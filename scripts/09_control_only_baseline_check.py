"""Reproducible control-only LightGBM baseline check for pre-treatment arm imbalance."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from uplift.config import apply_thread_limits, load_config, resolve_path
from uplift.data import PRIMARY_OUTCOME, SECONDARY_OUTCOME, validate_feature_columns
from uplift.models import resolve_lightgbm_params


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--outcome",
        type=str,
        choices=[PRIMARY_OUTCOME, SECONDARY_OUTCOME],
        default=PRIMARY_OUTCOME,
        help="Target outcome column (defaults to 'visit').",
    )
    parser.add_argument(
        "--sample-frac",
        type=float,
        default=1.0,
        help="Optional row sampling fraction in (0, 1] for fast smoke testing.",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=200,
        help="Poisson(1) bootstrap replicates for confidence intervals (default 200).",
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
        help="Optional output JSON path (defaults to results/control_only_baseline.json).",
    )
    return parser.parse_args()


def _bootstrap_summary(samples: np.ndarray, ci_level: float) -> dict[str, float]:
    alpha = 1.0 - ci_level
    lo, hi = np.quantile(samples, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "mean": float(np.mean(samples)),
        "std": float(np.std(samples, ddof=1)) if len(samples) > 1 else 0.0,
        "ci_low": float(lo),
        "ci_high": float(hi),
    }


def main() -> None:
    t_start = time.perf_counter()
    args = parse_args()
    if not (0.0 < args.sample_frac <= 1.0):
        raise ValueError(f"--sample-frac must lie in (0, 1], got {args.sample_frac}")
    if args.n_boot < 2:
        raise ValueError(f"--n-boot must be >= 2, got {args.n_boot}")

    cfg = load_config(args.config)
    max_threads = min(int(cfg["compute"]["max_threads"]), 8)
    apply_thread_limits(max_threads)

    seed = int(cfg["project"]["seed"])
    data_cfg = cfg["data"]
    eval_cfg = cfg["evaluation"]
    ci_level = float(eval_cfg["ci_level"])

    features = validate_feature_columns(data_cfg["features"])
    treatment_col = str(data_cfg["treatment"])
    outcome_col = str(args.outcome)

    lgb_params = resolve_lightgbm_params(
        cfg["models"]["lightgbm"], seed=seed, max_threads=max_threads
    )

    parquet_path = resolve_path(data_cfg["processed_path"])
    results_dir = resolve_path(cfg["training"]["results_dir"])
    output_path = (
        resolve_path(args.output)
        if args.output is not None
        else results_dir / "control_only_baseline.json"
    )

    print(
        f"[09_control_only_baseline_check] outcome={outcome_col}, sample_frac={args.sample_frac}, "
        f"n_boot={args.n_boot}, max_threads={max_threads}, seed={seed}"
    )

    t0 = time.perf_counter()
    df = pl.read_parquet(parquet_path, columns=[*features, treatment_col, outcome_col])
    if args.sample_frac < 1.0:
        df = df.sample(fraction=args.sample_frac, seed=seed, with_replacement=False)

    total_rows = df.height
    t_arr = df[treatment_col].to_numpy().astype(np.int8, copy=False)
    y_arr = df[outcome_col].to_numpy().astype(np.int8, copy=False)
    x_mat = df.select(features).to_numpy().astype(np.float32, copy=False)
    del df
    gc.collect()

    ctrl_idx = np.flatnonzero(t_arr == 0)
    treat_idx = np.flatnonzero(t_arr == 1)
    rng = np.random.default_rng(seed)
    ctrl_perm = rng.permutation(ctrl_idx)
    n_ctrl_train = len(ctrl_perm) // 2
    ctrl_train_idx = ctrl_perm[:n_ctrl_train]
    ctrl_eval_idx = ctrl_perm[n_ctrl_train:]

    print(
        f"[split] Loaded {total_rows:,} rows in {time.perf_counter() - t0:.2f}s | "
        f"ctrl_train={len(ctrl_train_idx):,}, ctrl_eval={len(ctrl_eval_idx):,}, "
        f"treat_eval={len(treat_idx):,}"
    )

    fit_t0 = time.perf_counter()
    clf = lgb.LGBMClassifier(**lgb_params)
    clf.fit(x_mat[ctrl_train_idx], y_arr[ctrl_train_idx])
    fit_dt = time.perf_counter() - fit_t0

    pred_t0 = time.perf_counter()
    p_ctrl = clf.predict_proba(x_mat[ctrl_eval_idx])[:, 1].astype(np.float64, copy=False)
    p_treat = clf.predict_proba(x_mat[treat_idx])[:, 1].astype(np.float64, copy=False)
    pred_dt = time.perf_counter() - pred_t0

    y_ctrl = y_arr[ctrl_eval_idx].astype(np.float64, copy=False)
    y_treat = y_arr[treat_idx].astype(np.float64, copy=False)
    del x_mat, t_arr, y_arr, clf
    gc.collect()

    mean_pred_treat = float(np.mean(p_treat))
    mean_pred_ctrl = float(np.mean(p_ctrl))
    pred_diff = mean_pred_treat - mean_pred_ctrl

    mean_y_treat = float(np.mean(y_treat))
    mean_y_ctrl = float(np.mean(y_ctrl))
    raw_diff = mean_y_treat - mean_y_ctrl

    resid_treat = y_treat - p_treat
    resid_ctrl = y_ctrl - p_ctrl
    resid_diff = float(np.mean(resid_treat) - np.mean(resid_ctrl))

    # Poisson(1) bootstrap for evaluation-sample CIs (holding fitted baseline model fixed).
    boot_t0 = time.perf_counter()
    n_boot = int(args.n_boot)
    n_t = len(p_treat)
    n_c = len(p_ctrl)
    boot_pred_diffs = np.empty(n_boot, dtype=np.float64)
    boot_raw_diffs = np.empty(n_boot, dtype=np.float64)
    boot_resid_diffs = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        wt = rng.poisson(1.0, size=n_t).astype(np.float64, copy=False)
        wc = rng.poisson(1.0, size=n_c).astype(np.float64, copy=False)
        sum_wt = float(wt.sum())
        sum_wc = float(wc.sum())

        pt_b = float(np.dot(wt, p_treat) / sum_wt)
        pc_b = float(np.dot(wc, p_ctrl) / sum_wc)
        yt_b = float(np.dot(wt, y_treat) / sum_wt)
        yc_b = float(np.dot(wc, y_ctrl) / sum_wc)

        boot_pred_diffs[b] = pt_b - pc_b
        boot_raw_diffs[b] = yt_b - yc_b
        boot_resid_diffs[b] = (yt_b - pt_b) - (yc_b - pc_b)

    boot_dt = time.perf_counter() - boot_t0
    total_runtime = time.perf_counter() - t_start

    pred_ci = _bootstrap_summary(boot_pred_diffs, ci_level)
    raw_ci = _bootstrap_summary(boot_raw_diffs, ci_level)
    resid_ci = _bootstrap_summary(boot_resid_diffs, ci_level)

    payload: dict[str, Any] = {
        "run_metadata": {
            "outcome": outcome_col,
            "sample_frac": float(args.sample_frac),
            "total_rows": int(total_rows),
            "control_train_rows": int(len(ctrl_train_idx)),
            "control_eval_rows": int(n_c),
            "treated_eval_rows": int(n_t),
            "eval_total_rows": int(n_c + n_t),
            "seed": seed,
            "max_threads": max_threads,
            "n_bootstrap": n_boot,
            "ci_level": ci_level,
            "fit_time_s": round(fit_dt, 3),
            "predict_time_s": round(pred_dt, 3),
            "bootstrap_time_s": round(boot_dt, 3),
            "total_runtime_s": round(total_runtime, 3),
        },
        "lgb_params": lgb_params,
        "design_notes": (
            "LightGBMClassifier fit exclusively on a random 50% of control rows and evaluated on "
            "all remaining rows (held-out 50% control + 100% treated). Bootstrap CIs reflect "
            "evaluation-sample variance only, holding the fitted control baseline model fixed."
        ),
        "results": {
            "mean_pred_treated": mean_pred_treat,
            "mean_pred_control": mean_pred_ctrl,
            "pred_diff": {
                "estimate": pred_diff,
                **pred_ci,
            },
            "mean_outcome_treated_eval": mean_y_treat,
            "mean_outcome_control_eval": mean_y_ctrl,
            "raw_diff": {
                "estimate": raw_diff,
                **raw_ci,
            },
            "residualized_diff": {
                "estimate": resid_diff,
                **resid_ci,
            },
        },
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    part_path = output_path.with_name(output_path.name + ".part")
    with part_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    part_path.replace(output_path)

    print(f"\nSaved control-only baseline check -> {output_path}")
    print(
        f"  pred_treated={mean_pred_treat:.5f}, pred_control={mean_pred_ctrl:.5f}, "
        f"pred_diff={pred_diff:+.5f} [{pred_ci['ci_low']:+.5f}, {pred_ci['ci_high']:+.5f}]"
    )
    print(
        f"  raw_diff={raw_diff:+.5f} [{raw_ci['ci_low']:+.5f}, {raw_ci['ci_high']:+.5f}] | "
        f"residualized_diff={resid_diff:+.5f} "
        f"[{resid_ci['ci_low']:+.5f}, {resid_ci['ci_high']:+.5f}]"
    )
    print(f"Total runtime: {total_runtime:.2f}s")


if __name__ == "__main__":
    main()
