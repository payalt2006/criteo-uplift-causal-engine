"""Train and evaluate CausalForestDML vs S/T/X-learners on stratified 2M/2M splits."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sklearn.model_selection import StratifiedShuffleSplit

from uplift.config import apply_thread_limits, load_config, resolve_path
from uplift.cuped import diff_in_means
from uplift.data import PRIMARY_OUTCOME, SECONDARY_OUTCOME, validate_feature_columns
from uplift.evaluation import evaluate_model_with_ci
from uplift.models import (
    BaseUpliftModel,
    CausalForestModel,
    PropensityScorer,
    RandomScorer,
    SLearner,
    TLearner,
    XLearner,
    resolve_lightgbm_params,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--outcome",
        type=str,
        choices=[PRIMARY_OUTCOME, SECONDARY_OUTCOME],
        default=PRIMARY_OUTCOME,
        help="Target outcome column ('visit' or 'conversion').",
    )
    parser.add_argument(
        "--train-rows",
        type=int,
        default=None,
        help="Stratified training sample size (defaults to causal_forest.train_rows in config).",
    )
    parser.add_argument(
        "--holdout-rows",
        type=int,
        default=None,
        help="Disjoint stratified holdout size (defaults to causal_forest.holdout_rows in config).",
    )
    parser.add_argument(
        "--sample-frac",
        type=float,
        default=1.0,
        help=(
            "Optional scale factor in (0, 1] applied to train_rows and holdout_rows "
            "for smoke tests."
        ),
    )
    parser.add_argument(
        "--propensity-mode",
        type=str,
        choices=["lightgbm", "constant"],
        default=None,
        help="Propensity nuisance mode for CausalForestDML ('lightgbm' or 'constant').",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=None,
        help="Poisson bootstrap replicates (defaults to evaluation.n_bootstrap in config).",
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
    eval_cfg = cfg["evaluation"]
    cf_cfg = cfg["causal_forest"]

    features = validate_feature_columns(data_cfg["features"])
    treatment_col = str(data_cfg["treatment"])
    outcome_col = str(args.outcome)

    base_train = int(args.train_rows) if args.train_rows is not None else int(cf_cfg["train_rows"])
    base_hold = (
        int(args.holdout_rows) if args.holdout_rows is not None else int(cf_cfg["holdout_rows"])
    )
    train_rows = max(1000, int(round(base_train * args.sample_frac)))
    holdout_rows = max(1000, int(round(base_hold * args.sample_frac)))

    n_points = int(eval_cfg["n_curve_points"])
    k_values = tuple(float(k) for k in eval_cfg["top_k_fractions"])
    n_boot = int(args.n_boot) if args.n_boot is not None else int(eval_cfg["n_bootstrap"])
    ci_level = float(eval_cfg["ci_level"])

    lgb_params = resolve_lightgbm_params(
        cfg["models"]["lightgbm"], seed=seed, max_threads=max_threads
    )
    cf_nuisance_params = resolve_lightgbm_params(
        cf_cfg.get("nuisance_lgb_params", cfg["models"]["lightgbm"]),
        seed=seed,
        max_threads=max_threads,
    )
    propensity_mode = (
        str(args.propensity_mode)
        if args.propensity_mode is not None
        else str(cf_cfg.get("propensity_mode", "lightgbm"))
    )

    parquet_path = resolve_path(data_cfg["processed_path"])
    results_dir = resolve_path(cfg["training"]["results_dir"])
    output_path = results_dir / f"causal_forest_{outcome_col}.json"

    print(
        f"[04_causal_forest] outcome={outcome_col}, train_rows={train_rows:,}, "
        f"holdout_rows={holdout_rows:,}, propensity_mode={propensity_mode}, "
        f"max_threads={max_threads}"
    )

    t0 = time.perf_counter()
    df = pl.read_parquet(parquet_path, columns=[*features, treatment_col, outcome_col])
    total_rows = df.height
    if train_rows + holdout_rows > total_rows:
        raise ValueError(
            f"Requested train ({train_rows:,}) + holdout ({holdout_rows:,}) exceeds "
            f"dataset size ({total_rows:,})."
        )

    t_all = df[treatment_col].to_numpy().astype(np.int8, copy=False)
    y_all = df[outcome_col].to_numpy().astype(np.int8, copy=False)
    x_all = df.select(features).to_numpy().astype(np.float32, copy=False)
    del df
    gc.collect()

    strat_key = (2 * t_all + y_all).astype(np.int8, copy=False)
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        train_size=train_rows,
        test_size=holdout_rows,
        random_state=seed,
    )
    train_idx, hold_idx = next(splitter.split(x_all, strat_key))

    x_train, t_train, y_train = x_all[train_idx], t_all[train_idx], y_all[train_idx]
    x_hold, t_hold, y_hold = x_all[hold_idx], t_all[hold_idx], y_all[hold_idx]
    del x_all, t_all, y_all, strat_key, train_idx, hold_idx
    gc.collect()

    print(
        f"[split] Loaded & split in {time.perf_counter() - t0:.2f}s | "
        f"train={len(y_train):,} (rate={float(np.mean(y_train)):.6f}) | "
        f"holdout={len(y_hold):,} (rate={float(np.mean(y_hold)):.6f})"
    )

    # Scale min_samples_leaf gracefully on tiny smoke runs while preserving 500 on 2M
    min_leaf_cfg = int(cf_cfg["min_samples_leaf"])
    min_leaf_eff = min(min_leaf_cfg, max(20, len(y_train) // 400))

    cf_model = CausalForestModel(
        cf_nuisance_params,
        n_estimators=int(cf_cfg["n_estimators"]),
        min_samples_leaf=min_leaf_eff,
        max_samples=float(cf_cfg["max_samples"]),
        cv=int(cf_cfg["cv"]),
        subforest_size=int(cf_cfg["subforest_size"]),
        discrete_outcome=bool(cf_cfg["discrete_outcome"]),
        propensity_mode=propensity_mode,
        seed=seed,
        max_threads=max_threads,
    )

    models: dict[str, BaseUpliftModel] = {
        "random": RandomScorer(seed=seed),
        "propensity": PropensityScorer(lgb_params, seed=seed, max_threads=max_threads),
        "s_learner": SLearner(lgb_params, seed=seed, max_threads=max_threads),
        "t_learner": TLearner(lgb_params, seed=seed, max_threads=max_threads),
        "x_learner": XLearner(lgb_params, seed=seed, max_threads=max_threads),
        "causal_forest": cf_model,
    }

    models_out: dict[str, Any] = {}
    cf_ate_inf: dict[str, float] | None = None

    for name, model in models.items():
        ft0 = time.perf_counter()
        model.fit(x_train, t_train, y_train)
        fit_dt = time.perf_counter() - ft0

        pt0 = time.perf_counter()
        scores = model.predict_uplift(x_hold)
        pred_dt = time.perf_counter() - pt0

        et0 = time.perf_counter()
        eval_res = evaluate_model_with_ci(
            y_hold,
            t_hold,
            scores,
            n_points=n_points,
            k_values=k_values,
            n_boot=n_boot,
            ci_level=ci_level,
            seed=seed,
        )
        eval_dt = time.perf_counter() - et0

        inf_dt = 0.0
        if name == "causal_forest":
            it0 = time.perf_counter()
            cf_ate_inf = cf_model.ate_inference(x_hold, alpha=1.0 - ci_level)
            inf_dt = time.perf_counter() - it0

        models_out[name] = {
            "metrics": eval_res["metrics"],
            "curves": eval_res["curves"],
            "timing": {
                "fit_time_s": round(fit_dt, 4),
                "predict_time_s": round(pred_dt, 4),
                "eval_time_s": round(eval_dt, 4),
                **({"ate_inference_time_s": round(inf_dt, 4)} if name == "causal_forest" else {}),
            },
        }
        qm = eval_res["metrics"]["qini_coefficient"]
        u10 = eval_res["metrics"]["uplift_at_10"]
        print(
            f"  {name:14s} | fit={fit_dt:6.2f}s pred={pred_dt:5.2f}s | "
            f"Qini={qm['estimate']:+.5f} [{qm['ci_low']:+.5f}, {qm['ci_high']:+.5f}] | "
            f"u@10={u10['estimate']:+.5f}"
        )

    holdout_diff_ate = diff_in_means(t_hold, y_hold, alpha=1.0 - ci_level)
    total_runtime = time.perf_counter() - t_start

    payload: dict[str, Any] = {
        "run_metadata": {
            "outcome": outcome_col,
            "total_dataset_rows": int(total_rows),
            "train_rows": int(len(y_train)),
            "holdout_rows": int(len(y_hold)),
            "sample_frac": float(args.sample_frac),
            "seed": seed,
            "max_threads": max_threads,
            "n_bootstrap": n_boot,
            "ci_level": ci_level,
            "total_runtime_s": round(total_runtime, 3),
        },
        "causal_forest_config": {
            "n_estimators": int(cf_cfg["n_estimators"]),
            "min_samples_leaf": min_leaf_eff,
            "max_samples": float(cf_cfg["max_samples"]),
            "cv": int(cf_cfg["cv"]),
            "subforest_size": int(cf_cfg["subforest_size"]),
            "discrete_outcome": bool(cf_cfg["discrete_outcome"]),
            "propensity_mode": propensity_mode,
            "nuisance_lgb_params": cf_nuisance_params,
        },
        "ate_comparison": {
            "causal_forest_ate_inference": cf_ate_inf,
            "holdout_diff_in_means": holdout_diff_ate,
            "abs_ate_diff": abs(
                float(cf_ate_inf["ate"]) - float(holdout_diff_ate["ate"])  # type: ignore[index]
            ),
        },
        "models": models_out,
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    part_path = output_path.with_name(output_path.name + ".part")
    with part_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    part_path.replace(output_path)

    print(f"\nSaved Causal Forest comparison -> {output_path}")
    print(
        f"ATE comparison: CausalForest={cf_ate_inf['ate']:.6f} "  # type: ignore[index]
        f"[{cf_ate_inf['ci_low']:.6f}, {cf_ate_inf['ci_high']:.6f}] vs "  # type: ignore[index]
        f"Holdout Diff-in-Means={holdout_diff_ate['ate']:.6f} "
        f"[{holdout_diff_ate['ci_low']:.6f}, {holdout_diff_ate['ci_high']:.6f}]"
    )
    print(f"Total runtime: {total_runtime:.2f}s ({total_runtime / 60.0:.2f} min)")


if __name__ == "__main__":
    main()
