"""Train and evaluate uplift models using Stratified K-Fold cross-validation."""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sklearn.model_selection import StratifiedKFold

from uplift.config import apply_thread_limits, load_config, resolve_path
from uplift.data import PRIMARY_OUTCOME, SECONDARY_OUTCOME, validate_feature_columns
from uplift.evaluation import (
    auuc,
    evaluate_model_with_ci,
    qini_coefficient,
    uplift_at_k,
)
from uplift.models import (
    BaseUpliftModel,
    PropensityScorer,
    RandomScorer,
    SLearner,
    TLearner,
    XLearner,
    resolve_lightgbm_params,
)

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
        "--outcome",
        type=str,
        choices=[PRIMARY_OUTCOME, SECONDARY_OUTCOME],
        default=PRIMARY_OUTCOME,
        help="Target outcome column ('visit' or 'conversion').",
    )
    parser.add_argument(
        "--sample-frac",
        type=float,
        default=1.0,
        help="Row sampling fraction in (0, 1]. Default 1.0 uses the full dataset.",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=3,
        help="Number of stratified cross-validation folds (stratified on treatment x outcome).",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=None,
        help="Bootstrap replicates for Poisson CIs (defaults to evaluation.n_bootstrap in config).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML configuration file.",
    )
    return parser.parse_args()


def _build_model_factories(
    lgb_params: dict[str, Any],
    *,
    seed: int,
    max_threads: int,
) -> dict[str, Callable[[int], BaseUpliftModel]]:
    """Return constructors keyed by model name; fold index offsets random seeds."""
    return {
        "random": lambda fold_idx: RandomScorer(seed=seed + fold_idx),
        "propensity": lambda fold_idx: PropensityScorer(
            lgb_params, seed=seed + fold_idx, max_threads=max_threads
        ),
        "s_learner": lambda fold_idx: SLearner(
            lgb_params, seed=seed + fold_idx, max_threads=max_threads
        ),
        "t_learner": lambda fold_idx: TLearner(
            lgb_params, seed=seed + fold_idx, max_threads=max_threads
        ),
        "x_learner": lambda fold_idx: XLearner(
            lgb_params, seed=seed + fold_idx, max_threads=max_threads
        ),
    }


def _compute_fold_point_metrics(
    y_val: np.ndarray,
    t_val: np.ndarray,
    preds: np.ndarray,
    *,
    n_points: int,
    k_values: tuple[float, ...],
    seed: int,
) -> dict[str, float]:
    """Compute point evaluation metrics on a single validation fold."""
    metrics: dict[str, float] = {
        "qini_coefficient": qini_coefficient(y_val, t_val, preds, n_points=n_points, seed=seed),
        "auuc": auuc(y_val, t_val, preds, n_points=n_points, seed=seed),
    }
    for k in k_values:
        pct = int(round(k * 100))
        metrics[f"uplift_at_{pct}"] = uplift_at_k(y_val, t_val, preds, k=k, seed=seed)
    return metrics


def main() -> None:
    t_start = time.perf_counter()
    args = parse_args()

    if not (0.0 < args.sample_frac <= 1.0):
        raise ValueError(f"--sample-frac must lie in (0, 1], got {args.sample_frac}")
    if args.folds < 2:
        raise ValueError(f"--folds must be >= 2, got {args.folds}")

    cfg = load_config(args.config)
    max_threads = min(int(cfg["compute"]["max_threads"]), 8)
    apply_thread_limits(max_threads)

    seed = int(cfg["project"]["seed"])
    data_cfg = cfg["data"]
    eval_cfg = cfg["evaluation"]
    train_cfg = cfg["training"]

    features = validate_feature_columns(data_cfg["features"])
    treatment_col = str(data_cfg["treatment"])
    outcome_col = str(args.outcome)
    other_outcome = SECONDARY_OUTCOME if outcome_col == PRIMARY_OUTCOME else PRIMARY_OUTCOME

    n_points = int(eval_cfg["n_curve_points"])
    k_values = tuple(float(k) for k in eval_cfg["top_k_fractions"])
    n_boot = int(args.n_boot) if args.n_boot is not None else int(eval_cfg["n_bootstrap"])
    ci_level = float(eval_cfg["ci_level"])

    lgb_params = resolve_lightgbm_params(
        cfg["models"]["lightgbm"], seed=seed, max_threads=max_threads
    )

    parquet_path = resolve_path(data_cfg["processed_path"])
    results_dir = resolve_path(train_cfg["results_dir"])
    oof_dir = resolve_path(train_cfg["oof_dir"])
    results_path = results_dir / f"model_comparison_{outcome_col}.json"
    oof_path = oof_dir / f"oof_{outcome_col}.parquet"

    print(
        f"[03_train_evaluate] outcome={outcome_col}, sample_frac={args.sample_frac}, "
        f"folds={args.folds}, n_boot={n_boot}, max_threads={max_threads}"
    )

    t0 = time.perf_counter()
    needed_cols = [*features, treatment_col, outcome_col, other_outcome]
    df = pl.read_parquet(parquet_path, columns=needed_cols).with_row_index("row_id")
    if args.sample_frac < 1.0:
        df = df.sample(fraction=args.sample_frac, seed=seed, with_replacement=False)

    row_count = df.height
    row_id_arr = df["row_id"].to_numpy().astype(np.int64, copy=False)
    t_arr = df[treatment_col].to_numpy().astype(np.int8, copy=False)
    y_arr = df[outcome_col].to_numpy().astype(np.int8, copy=False)
    other_y_arr = df[other_outcome].to_numpy().astype(np.int8, copy=False)
    x_mat = df.select(features).to_numpy().astype(np.float32, copy=False)
    del df
    gc.collect()

    print(
        f"[load] {row_count:,} rows x {len(features)} features loaded in "
        f"{time.perf_counter() - t0:.2f}s "
        f"(treat_share={float(np.mean(t_arr)):.4f}, {outcome_col}_rate={float(np.mean(y_arr)):.6f})"
    )

    # Stratify on joint (treatment x outcome) class 0..3
    strat_key = (2 * t_arr + y_arr).astype(np.int8, copy=False)
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=seed)

    oof_scores: dict[str, np.ndarray] = {
        name: np.empty(row_count, dtype=np.float32) for name in MODEL_ORDER
    }
    fold_assignments = np.empty(row_count, dtype=np.int8)
    per_fold_records: dict[str, list[dict[str, Any]]] = {name: [] for name in MODEL_ORDER}
    fit_totals: dict[str, float] = dict.fromkeys(MODEL_ORDER, 0.0)
    pred_totals: dict[str, float] = dict.fromkeys(MODEL_ORDER, 0.0)

    factories = _build_model_factories(lgb_params, seed=seed, max_threads=max_threads)

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(x_mat, strat_key)):
        fold_t0 = time.perf_counter()
        fold_assignments[val_idx] = fold_idx

        x_train = x_mat[train_idx]
        t_train = t_arr[train_idx]
        y_train = y_arr[train_idx]
        x_val = x_mat[val_idx]
        t_val = t_arr[val_idx]
        y_val = y_arr[val_idx]

        print(
            f"\n[fold {fold_idx + 1}/{args.folds}] train={len(train_idx):,}, val={len(val_idx):,}"
        )
        for name in MODEL_ORDER:
            model = factories[name](fold_idx)
            m_t0 = time.perf_counter()
            model.fit(x_train, t_train, y_train)
            fit_dt = time.perf_counter() - m_t0

            p_t0 = time.perf_counter()
            preds = model.predict_uplift(x_val)
            pred_dt = time.perf_counter() - p_t0

            oof_scores[name][val_idx] = preds.astype(np.float32, copy=False)
            fit_totals[name] += fit_dt
            pred_totals[name] += pred_dt

            fold_metrics = _compute_fold_point_metrics(
                y_val, t_val, preds, n_points=n_points, k_values=k_values, seed=seed + fold_idx
            )
            per_fold_records[name].append(
                {
                    "fold": fold_idx,
                    "n_val": int(len(val_idx)),
                    "fit_time_s": round(fit_dt, 4),
                    "predict_time_s": round(pred_dt, 4),
                    **fold_metrics,
                }
            )
            print(
                f"  {name:10s} | fit={fit_dt:6.2f}s pred={pred_dt:5.2f}s | "
                f"Qini={fold_metrics['qini_coefficient']:+.5f} "
                f"AUUC={fold_metrics['auuc']:+.5f} "
                f"u@10={fold_metrics['uplift_at_10']:+.5f}"
            )
            del model, preds
            gc.collect()

        del x_train, t_train, y_train, x_val, t_val, y_val
        gc.collect()
        elapsed_fold = time.perf_counter() - fold_t0
        print(f"[fold {fold_idx + 1}/{args.folds}] completed in {elapsed_fold:.2f}s")

    # Release feature matrix before full-OOF evaluation and Parquet serialization.
    del x_mat, strat_key
    gc.collect()

    print("\n[oof_save] Writing OOF predictions to Parquet ...")
    oof_t0 = time.perf_counter()
    oof_dict: dict[str, np.ndarray] = {
        "row_id": row_id_arr,
        treatment_col: t_arr,
        outcome_col: y_arr,
        other_outcome: other_y_arr,
        "fold": fold_assignments,
    }
    for name in MODEL_ORDER:
        oof_dict[f"score_{name}"] = oof_scores[name]

    oof_dir.mkdir(parents=True, exist_ok=True)
    part_oof = oof_path.with_name(oof_path.name + ".part")
    pl.DataFrame(oof_dict).write_parquet(
        part_oof, compression=str(data_cfg.get("compression", "zstd"))
    )
    part_oof.replace(oof_path)
    print(f"[oof_save] Saved {oof_path} in {time.perf_counter() - oof_t0:.2f}s")
    del oof_dict, row_id_arr, other_y_arr, fold_assignments
    gc.collect()

    print("\n[eval] Computing full-OOF metrics and Poisson-bootstrap CIs ...")
    models_out: dict[str, Any] = {}
    metric_keys = [
        "qini_coefficient",
        "auuc",
        *(f"uplift_at_{int(round(k * 100))}" for k in k_values),
    ]

    for name in MODEL_ORDER:
        e_t0 = time.perf_counter()
        eval_res = evaluate_model_with_ci(
            y_arr,
            t_arr,
            oof_scores[name],
            n_points=n_points,
            k_values=k_values,
            n_boot=n_boot,
            ci_level=ci_level,
            seed=seed,
        )
        eval_dt = time.perf_counter() - e_t0

        fold_summary: dict[str, dict[str, float]] = {}
        for mkey in metric_keys:
            vals = [float(rec[mkey]) for rec in per_fold_records[name]]
            fold_summary[mkey] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            }

        models_out[name] = {
            "oof_metrics": eval_res["metrics"],
            "fold_metrics": {
                "per_fold": per_fold_records[name],
                "summary": fold_summary,
            },
            "curves": eval_res["curves"],
            "timing": {
                "total_fit_time_s": round(fit_totals[name], 4),
                "total_predict_time_s": round(pred_totals[name], 4),
                "eval_time_s": round(eval_dt, 4),
            },
        }
        qm = eval_res["metrics"]["qini_coefficient"]
        am = eval_res["metrics"]["auuc"]
        u10 = eval_res["metrics"]["uplift_at_10"]
        print(
            f"  {name:10s} | eval={eval_dt:5.2f}s | "
            f"Qini={qm['estimate']:+.5f} [{qm['ci_low']:+.5f}, {qm['ci_high']:+.5f}] | "
            f"AUUC={am['estimate']:+.5f} [{am['ci_low']:+.5f}, {am['ci_high']:+.5f}] | "
            f"u@10={u10['estimate']:+.5f} [{u10['ci_low']:+.5f}, {u10['ci_high']:+.5f}]"
        )

    treated_mask = t_arr == 1
    n_treat = int(np.count_nonzero(treated_mask))
    n_ctrl = row_count - n_treat
    rate_treat = float(np.mean(y_arr[treated_mask]))
    rate_ctrl = float(np.mean(y_arr[~treated_mask]))
    total_runtime = time.perf_counter() - t_start

    output_payload: dict[str, Any] = {
        "run_metadata": {
            "outcome": outcome_col,
            "sample_frac": float(args.sample_frac),
            "row_count": int(row_count),
            "treated_count": n_treat,
            "control_count": n_ctrl,
            "outcome_count": int(np.sum(y_arr)),
            "outcome_rate_overall": float(np.mean(y_arr)),
            "outcome_rate_treated": rate_treat,
            "outcome_rate_control": rate_ctrl,
            "ate": rate_treat - rate_ctrl,
            "n_folds": int(args.folds),
            "seed": seed,
            "max_threads": max_threads,
            "n_bootstrap": n_boot,
            "ci_level": ci_level,
            "n_curve_points": n_points,
            "top_k_fractions": list(k_values),
            "total_runtime_s": round(total_runtime, 3),
            "oof_parquet_path": oof_path.relative_to(resolve_path(".")).as_posix(),
        },
        "lgb_params": lgb_params,
        "metric_definitions": {
            "uplift_curve": (
                "(Y_t/N_t - Y_c/N_c) * (N_t + N_c) on quantile grid of n_curve_points+1 points."
            ),
            "qini_curve": "Y_t - Y_c * (N_t / N_c) on quantile grid (Radcliffe 2007).",
            "qini_coefficient": (
                "Area between model Qini curve and random baseline, normalized by area between "
                "perfect Qini curve (negative effects allowed) and random baseline."
            ),
            "auuc": (
                "Area between model uplift curve and random baseline, normalized by area between "
                "perfect uplift curve (negative effects allowed) and random baseline."
            ),
            "uplift_at_k": (
                "Treated minus control outcome rate in the top-k fraction sorted descending "
                "by predicted score."
            ),
            "bootstrap_ci": (
                "Poisson(1) bootstrap percentile confidence interval computed via exact "
                "bin-count additivity on pre-sorted quantile bins."
            ),
        },
        "models": models_out,
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    part_json = results_path.with_name(results_path.name + ".part")
    with part_json.open("w", encoding="utf-8") as fh:
        json.dump(output_payload, fh, indent=2)
    part_json.replace(results_path)

    print(f"\nSaved model comparison -> {results_path}")
    print(f"Total runtime: {total_runtime:.2f}s ({total_runtime / 60.0:.2f} min)")


if __name__ == "__main__":
    main()
