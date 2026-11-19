"""Run CUPED / Lin (2013) / GBDT-CUPED Monte Carlo A/A and A/B variance-reduction study."""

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
from sklearn.model_selection import StratifiedShuffleSplit

from uplift.config import apply_thread_limits, load_config, resolve_path
from uplift.cuped import run_cuped_simulation_study
from uplift.data import PRIMARY_OUTCOME, validate_feature_columns
from uplift.models import resolve_lightgbm_params


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample-frac",
        type=float,
        default=1.0,
        help="Optional row sampling fraction in (0, 1] for fast smoke testing.",
    )
    parser.add_argument(
        "--n-reps",
        type=int,
        default=None,
        help="Number of Monte Carlo experiment repetitions (defaults to cuped.n_reps).",
    )
    parser.add_argument(
        "--outcome",
        type=str,
        default=PRIMARY_OUTCOME,
        help="Target outcome column (defaults to 'visit').",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML configuration file.",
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
    data_cfg = cfg["data"]
    cuped_cfg = cfg["cuped"]

    features = validate_feature_columns(data_cfg["features"])
    treatment_col = str(data_cfg["treatment"])
    outcome_col = str(args.outcome)
    holdout_frac = float(cuped_cfg["holdout_frac"])
    n_reps = int(args.n_reps) if args.n_reps is not None else int(cuped_cfg["n_reps"])
    alpha = float(cuped_cfg["alpha"])
    base_sizes = [int(s) for s in cuped_cfg["sample_sizes"]]
    sample_sizes = [max(200, int(round(s * args.sample_frac))) for s in base_sizes]

    gbdt_params = resolve_lightgbm_params(
        cuped_cfg["gbdt_params"], seed=seed, max_threads=max_threads
    )
    gbdt_params["objective"] = "regression"

    parquet_path = resolve_path(data_cfg["processed_path"])
    results_dir = resolve_path(cfg["training"]["results_dir"])
    output_path = results_dir / "cuped_study.json"

    print(
        f"[05_cuped_study] outcome={outcome_col}, sample_frac={args.sample_frac}, "
        f"n_reps={n_reps}, sample_sizes={sample_sizes}, holdout_frac={holdout_frac}"
    )

    t0 = time.perf_counter()
    df = pl.read_parquet(parquet_path, columns=[*features, treatment_col, outcome_col])
    if args.sample_frac < 1.0:
        df = df.sample(fraction=args.sample_frac, seed=seed, with_replacement=False)

    total_rows = df.height
    t_all = df[treatment_col].to_numpy().astype(np.int8, copy=False)
    y_all = df[outcome_col].to_numpy().astype(np.float64, copy=False)
    x_all = df.select(features).to_numpy().astype(np.float32, copy=False)
    del df
    gc.collect()

    full_data_ate = float(np.mean(y_all[t_all == 1]) - np.mean(y_all[t_all == 0]))

    # Disjoint stratified split: holdout slice fits GBDT covariate predictor; pool runs simulations
    strat_key = (2 * t_all + y_all.astype(np.int8)).astype(np.int8, copy=False)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=1.0 - holdout_frac, random_state=seed)
    prefit_idx, pool_idx = next(splitter.split(x_all, strat_key))

    x_prefit, y_prefit = x_all[prefit_idx], y_all[prefit_idx]
    x_pool, t_pool, y_pool = x_all[pool_idx], t_all[pool_idx], y_all[pool_idx]
    del x_all, t_all, y_all, strat_key, prefit_idx, pool_idx
    gc.collect()

    print(
        f"[split] Loaded {total_rows:,} rows in {time.perf_counter() - t0:.2f}s | "
        f"prefit_slice={len(y_prefit):,}, sim_pool={len(y_pool):,} | full_ate={full_data_ate:.6f}"
    )

    fit_t0 = time.perf_counter()
    gbdt = lgb.LGBMRegressor(**gbdt_params)
    gbdt.fit(x_prefit, y_prefit)
    gbdt_fit_dt = time.perf_counter() - fit_t0

    pred_t0 = time.perf_counter()
    mu_hat_pool = gbdt.predict(x_pool).astype(np.float64, copy=False)
    gbdt_pred_dt = time.perf_counter() - pred_t0

    corr_with_y = float(np.corrcoef(mu_hat_pool, y_pool)[0, 1])
    del x_prefit, y_prefit, gbdt
    gc.collect()

    print(
        f"[gbdt_prefit] fit={gbdt_fit_dt:.2f}s pred={gbdt_pred_dt:.2f}s | "
        f"corr(mu_hat, y)={corr_with_y:.4f} (R^2={corr_with_y**2:.4f})"
    )

    sim_t0 = time.perf_counter()
    sim_res = run_cuped_simulation_study(
        x_pool,
        t_pool,
        y_pool,
        mu_hat_pool,
        sample_sizes=sample_sizes,
        n_reps=n_reps,
        alpha=alpha,
        true_ate=full_data_ate,
        seed=seed,
    )
    sim_dt = time.perf_counter() - sim_t0
    total_runtime = time.perf_counter() - t_start

    payload: dict[str, Any] = {
        "run_metadata": {
            "outcome": outcome_col,
            "sample_frac": float(args.sample_frac),
            "total_rows": int(total_rows),
            "prefit_holdout_rows": int(total_rows - sim_res["pool_rows"]),
            "simulation_pool_rows": int(sim_res["pool_rows"]),
            "full_data_ate": full_data_ate,
            "n_reps": n_reps,
            "sample_sizes": sample_sizes,
            "alpha": alpha,
            "seed": seed,
            "max_threads": max_threads,
            "gbdt_prefit_time_s": round(gbdt_fit_dt, 3),
            "gbdt_predict_pool_time_s": round(gbdt_pred_dt, 3),
            "simulation_time_s": round(sim_dt, 3),
            "total_runtime_s": round(total_runtime, 3),
        },
        "design_notes": {
            "no_pre_period_rationale": (
                "Criteo Uplift v2.1 provides no pre-experiment outcome history. Instead, the 12 "
                "pre-treatment covariates f0..f11 are used as CUPED/CUPAC adjustment variables "
                "(SMD < 0.1 on all features; propensity AUC 0.5097 indicates a small imbalance; "
                "a constant e(x) is used as the design propensity). Post-treatment `exposure` is "
                "strictly excluded."
            ),
            "leakage_free_gbdt_cuped": (
                "To avoid per-replication cross-fitting overhead across 200 experiments while "
                "maintaining strict zero-leakage guarantees, the LightGBM covariate predictor "
                "E[y | X] was pre-fitted once on a disjoint stratified 20% slice of the dataset "
                "that the Monte Carlo simulation never draws from."
            ),
            "gbdt_covariate_corr_with_y": corr_with_y,
            "gbdt_covariate_r2": corr_with_y**2,
        },
        "gbdt_params": gbdt_params,
        "simulation": sim_res,
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    part_path = output_path.with_name(output_path.name + ".part")
    with part_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    part_path.replace(output_path)

    print(f"\nSaved CUPED variance-reduction study -> {output_path}")
    for n_key, block in sim_res["by_sample_size"].items():
        print(f"\n--- Sample size n={int(n_key):,} ---")
        for est in ("diff_in_means", "linear_cuped", "lin_regression", "gbdt_cuped"):
            aa = block["aa_test"][est]
            ab = block["ab_test"][est]
            print(
                f"  {est:15s} | A/B SD={ab['empirical_sd']:.6f} "
                f"var_red={ab['variance_reduction_pct']:+5.2f}% "
                f"cov={ab['ci_coverage']:.3f} | A/A FPR={aa['aa_false_positive_rate']:.3f}"
            )
    print(f"\nTotal runtime: {total_runtime:.2f}s")


if __name__ == "__main__":
    main()
