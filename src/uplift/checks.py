"""Experiment validity, covariate balance, and data-quality checks."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from uplift.data import (
    FEATURES,
    PRIMARY_OUTCOME,
    SECONDARY_OUTCOME,
    TREATMENT,
    validate_feature_columns,
)

if TYPE_CHECKING:
    import pandas as pd

DataFrameLike = pl.DataFrame | pl.LazyFrame


def _ensure_polars_df(df: pl.DataFrame | pl.LazyFrame | pd.DataFrame) -> pl.DataFrame:
    """Convert a Polars LazyFrame or pandas DataFrame to an eager Polars DataFrame."""
    if isinstance(df, pl.DataFrame):
        return df
    if isinstance(df, pl.LazyFrame):
        return df.collect()
    return pl.from_pandas(df)


def _ensure_polars_lazy(df: pl.DataFrame | pl.LazyFrame | pd.DataFrame) -> pl.LazyFrame:
    """Convert a Polars or pandas DataFrame into a Polars LazyFrame."""
    if isinstance(df, pl.LazyFrame):
        return df
    if isinstance(df, pl.DataFrame):
        return df.lazy()
    return pl.from_pandas(df).lazy()


def srm_test(
    n_treat: int,
    n_ctrl: int,
    expected_treat_share: float = 0.85,
    *,
    alpha: float = 0.001,
) -> dict[str, Any]:
    """Run a two-arm chi-square goodness-of-fit Sample Ratio Mismatch (SRM) test.

    Criteo Uplift v2.1 does not publish the exact target randomization ratio; the dataset
    exhibits an approximately 85% treatment share. Accordingly, this check tests the
    observed arm split against the configured design share (default ``0.85``) and reports
    both the configured expectation and the observed share.

    Parameters
    ----------
    n_treat:
        Number of observations assigned to the treatment arm.
    n_ctrl:
        Number of observations assigned to the control arm.
    expected_treat_share:
        Configured expected fraction of observations in the treatment arm, in ``(0, 1)``.
    alpha:
        Significance threshold for flagging SRM (industry convention is ``0.001``).
    """
    if n_treat < 0 or n_ctrl < 0:
        raise ValueError(f"Arm counts must be non-negative, got {n_treat=}, {n_ctrl=}.")
    n_total = int(n_treat) + int(n_ctrl)
    if n_total == 0:
        raise ValueError("Total observation count (n_treat + n_ctrl) must be positive.")
    if not (0.0 < expected_treat_share < 1.0):
        raise ValueError(
            f"expected_treat_share must lie strictly in (0, 1), got {expected_treat_share}."
        )
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}.")

    expected_treat = n_total * float(expected_treat_share)
    expected_ctrl = n_total * (1.0 - float(expected_treat_share))
    chi2_stat, p_value = stats.chisquare(
        f_obs=[int(n_treat), int(n_ctrl)],
        f_exp=[expected_treat, expected_ctrl],
    )
    observed_share = int(n_treat) / n_total

    return {
        "n_treat": int(n_treat),
        "n_ctrl": int(n_ctrl),
        "n_total": n_total,
        "expected_treat_share": float(expected_treat_share),
        "observed_treat_share": float(observed_share),
        "share_diff": float(observed_share - float(expected_treat_share)),
        "chi2_statistic": float(chi2_stat),
        "p_value": float(p_value),
        "alpha": float(alpha),
        "srm_detected": bool(p_value < alpha),
        "note": (
            "Criteo Uplift v2.1's true design ratio is unpublished (~0.85); "
            "tested against configured expected_treat_share and reported observed_treat_share."
        ),
    }


def standardized_mean_differences(
    df: pl.DataFrame | pl.LazyFrame | pd.DataFrame,
    features: Sequence[str] = FEATURES,
    treatment: str = TREATMENT,
    *,
    threshold: float = 0.1,
) -> dict[str, Any]:
    """Compute per-feature Standardized Mean Differences (pooled SD) across arms.

    Uses the standard causal-balance pooled standard deviation
    ``sqrt((s_treat^2 + s_ctrl^2) / 2)`` so that unequal arm sizes (e.g. 85/15) do not
    allow the larger arm to dominate the denominator. Features with ``|SMD| > threshold``
    (default ``0.1``) are flagged.
    """
    feature_list = validate_feature_columns(features)
    if not feature_list:
        raise ValueError("features must be non-empty.")
    if threshold <= 0.0:
        raise ValueError(f"threshold must be positive, got {threshold}.")

    lf = _ensure_polars_lazy(df)
    available = set(lf.collect_schema().names())
    missing = [col for col in [*feature_list, treatment] if col not in available]
    if missing:
        raise ValueError(f"Missing required column(s) for SMD check: {missing}")

    agg_exprs: list[pl.Expr] = [pl.len().alias("__n")]
    for col in feature_list:
        agg_exprs.append(pl.col(col).cast(pl.Float64).mean().alias(f"{col}__mean"))
        agg_exprs.append(pl.col(col).cast(pl.Float64).std(ddof=1).alias(f"{col}__std"))

    arm_stats = lf.group_by(treatment).agg(agg_exprs).collect()
    rows_by_arm = {int(row[treatment]): row for row in arm_stats.to_dicts()}
    if 1 not in rows_by_arm or 0 not in rows_by_arm:
        raise ValueError(
            f"Both treatment=1 and treatment=0 arms must be present; found {sorted(rows_by_arm)}."
        )

    treat_row = rows_by_arm[1]
    ctrl_row = rows_by_arm[0]
    n_treat = int(treat_row["__n"])
    n_ctrl = int(ctrl_row["__n"])

    per_feature: dict[str, dict[str, Any]] = {}
    flagged_features: list[str] = []
    max_abs_smd = 0.0

    for col in feature_list:
        mean_t = float(treat_row[f"{col}__mean"])
        mean_c = float(ctrl_row[f"{col}__mean"])
        std_t_raw = treat_row[f"{col}__std"]
        std_c_raw = ctrl_row[f"{col}__std"]
        std_t = float(std_t_raw) if std_t_raw is not None else 0.0
        std_c = float(std_c_raw) if std_c_raw is not None else 0.0

        pooled_sd = math.sqrt(0.5 * (std_t * std_t + std_c * std_c))
        if pooled_sd == 0.0:
            if mean_t == mean_c:
                smd = 0.0
            else:
                smd = math.copysign(float("inf"), mean_t - mean_c)
        else:
            smd = (mean_t - mean_c) / pooled_sd

        abs_smd = abs(smd)
        flagged = bool(abs_smd > threshold)
        if flagged:
            flagged_features.append(col)
        if abs_smd > max_abs_smd:
            max_abs_smd = abs_smd

        per_feature[col] = {
            "mean_treat": mean_t,
            "mean_ctrl": mean_c,
            "std_treat": std_t,
            "std_ctrl": std_c,
            "pooled_sd": pooled_sd,
            "smd": smd,
            "abs_smd": abs_smd,
            "flagged": flagged,
        }

    return {
        "threshold": float(threshold),
        "n_treat": n_treat,
        "n_ctrl": n_ctrl,
        "max_abs_smd": float(max_abs_smd),
        "flagged_features": flagged_features,
        "any_flagged": len(flagged_features) > 0,
        "per_feature": per_feature,
    }


def _weighted_roc_auc_presorted(
    y_sorted: np.ndarray,
    group_starts: np.ndarray,
    weights: np.ndarray,
) -> float | None:
    """Compute exact weighted ROC-AUC on scores pre-sorted ascending with tie groups."""
    w_pos = weights * y_sorted
    w_neg = weights * (1.0 - y_sorted)
    g_pos = np.add.reduceat(w_pos, group_starts)
    g_neg = np.add.reduceat(w_neg, group_starts)

    total_pos = float(g_pos.sum())
    total_neg = float(g_neg.sum())
    if total_pos <= 0.0 or total_neg <= 0.0:
        return None

    cum_neg = np.cumsum(g_neg)
    cum_neg_before = cum_neg - g_neg
    concordant = float(np.sum(g_pos * (cum_neg_before + 0.5 * g_neg)))
    return concordant / (total_pos * total_neg)


def _bootstrap_auc_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    n_bootstrap: int = 500,
    ci_level: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute a non-parametric bootstrap confidence interval for ROC-AUC."""
    if n_bootstrap < 1:
        raise ValueError(f"n_bootstrap must be >= 1, got {n_bootstrap}.")
    if not (0.0 < ci_level < 1.0):
        raise ValueError(f"ci_level must lie in (0, 1), got {ci_level}.")

    n = len(y_true)
    order = np.argsort(y_score, kind="mergesort")
    y_sorted = y_true[order].astype(np.float64, copy=False)
    s_sorted = y_score[order]

    is_new = np.empty(n, dtype=bool)
    is_new[0] = True
    is_new[1:] = s_sorted[1:] != s_sorted[:-1]
    group_starts = np.flatnonzero(is_new)

    rng = np.random.default_rng(seed)
    boot_aucs: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        weights = np.bincount(idx, minlength=n).astype(np.float64, copy=False)
        auc = _weighted_roc_auc_presorted(y_sorted, group_starts, weights)
        if auc is not None:
            boot_aucs.append(auc)

    if not boot_aucs:
        raise RuntimeError("All bootstrap resamples had a single class; cannot compute AUC CI.")

    alpha = 1.0 - ci_level
    low, high = np.quantile(boot_aucs, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(low), float(high)


def propensity_auc_check(
    df: pl.DataFrame | pl.LazyFrame | pd.DataFrame,
    features: Sequence[str] = FEATURES,
    treatment: str = TREATMENT,
    *,
    max_rows: int = 2_000_000,
    n_splits: int = 5,
    n_bootstrap: int = 500,
    ci_level: float = 0.95,
    max_threads: int = 8,
    seed: int = 42,
    lgb_params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate covariate balance via cross-validated LightGBM propensity ROC-AUC.

    Fits a stratified ``n_splits``-fold LightGBM classifier predicting ``treatment`` from
    ``features`` on at most ``max_rows`` rows (capped at 8 threads). An out-of-fold ROC-AUC
    near ``0.50`` indicates balanced randomization; Criteo Uplift v2.1 is known to have a
    small covariate imbalance, so any deviation above ``0.50`` is reported directly with a
    bootstrap confidence interval.
    """
    feature_list = validate_feature_columns(features)
    if not feature_list:
        raise ValueError("features must be non-empty.")
    if max_rows < 10:
        raise ValueError(f"max_rows must be >= 10, got {max_rows}.")
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}.")

    threads = max(1, min(int(max_threads), 8))
    needed_cols = [*feature_list, treatment]
    lf = _ensure_polars_lazy(df)
    available = set(lf.collect_schema().names())
    missing = [col for col in needed_cols if col not in available]
    if missing:
        raise ValueError(f"Missing required column(s) for propensity check: {missing}")

    selected = lf.select(needed_cols).collect()
    total_rows = selected.height
    if total_rows == 0:
        raise ValueError("Input DataFrame is empty.")

    sampled = total_rows > max_rows
    if sampled:
        selected = selected.sample(n=max_rows, with_replacement=False, seed=seed)

    x_mat = selected.select(feature_list).to_numpy().astype(np.float32, copy=False)
    y_vec = selected[treatment].to_numpy().astype(np.int32, copy=False)
    unique_classes = np.unique(y_vec)
    if len(unique_classes) != 2:
        raise ValueError(f"Expected binary treatment, found classes {unique_classes.tolist()}.")

    params: dict[str, Any] = {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 100,
        "subsample": 0.8,
        # Added so subsample=0.8 is active; committed validity_checks.json predates this line.
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "n_jobs": threads,
        "random_state": seed,
        "verbose": -1,
    }
    if lgb_params is not None:
        params.update(dict(lgb_params))
        params.pop("num_threads", None)
        params["n_jobs"] = min(int(params.get("n_jobs", threads)), threads, 8)
        params["random_state"] = seed
        params["verbose"] = -1

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_probs = np.empty(len(y_vec), dtype=np.float64)
    fold_aucs: list[float] = []

    for train_idx, val_idx in cv.split(x_mat, y_vec):
        clf = lgb.LGBMClassifier(**params)
        clf.fit(x_mat[train_idx], y_vec[train_idx])
        probs = clf.predict_proba(x_mat[val_idx])[:, 1]
        oof_probs[val_idx] = probs
        fold_aucs.append(float(roc_auc_score(y_vec[val_idx], probs)))

    oof_auc = float(roc_auc_score(y_vec, oof_probs))
    ci_low, ci_high = _bootstrap_auc_ci(
        y_vec,
        oof_probs,
        n_bootstrap=n_bootstrap,
        ci_level=ci_level,
        seed=seed,
    )

    return {
        "sample_rows": int(len(y_vec)),
        "total_rows": int(total_rows),
        "sampled": sampled,
        "n_splits": int(n_splits),
        "n_bootstrap": int(n_bootstrap),
        "ci_level": float(ci_level),
        "oof_auc": oof_auc,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "fold_aucs": fold_aucs,
        "fold_auc_mean": float(np.mean(fold_aucs)),
        "fold_auc_std": float(np.std(fold_aucs, ddof=1)) if len(fold_aucs) > 1 else 0.0,
        "features": list(feature_list),
        "lgb_params": params,
    }


def data_quality_report(
    df: pl.DataFrame | pl.LazyFrame | pd.DataFrame,
    *,
    treatment: str = TREATMENT,
    primary_outcome: str = PRIMARY_OUTCOME,
    secondary_outcome: str = SECONDARY_OUTCOME,
    exposure: str = "exposure",
    max_duplicate_rows: int = 1_000_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate a comprehensive data-quality report for an uplift dataset.

    Checks null counts, duplicate rows (using a deterministic sample when row count exceeds
    ``max_duplicate_rows``), constant columns, per-column value ranges, outcome rates by
    treatment arm, and structural consistency that ``visit == 0`` implies ``conversion == 0``.
    """
    if max_duplicate_rows < 1:
        raise ValueError(f"max_duplicate_rows must be >= 1, got {max_duplicate_rows}.")

    eager_df = _ensure_polars_df(df)
    row_count = eager_df.height
    if row_count == 0:
        raise ValueError("Input DataFrame is empty.")

    columns = eager_df.columns
    for req in (treatment, primary_outcome, secondary_outcome):
        if req not in columns:
            raise ValueError(f"Missing required column {req!r} in DataFrame.")

    # Null counts, non-null unique counts, and numeric ranges in one pass.
    stat_exprs: list[pl.Expr] = []
    for col in columns:
        stat_exprs.append(pl.col(col).null_count().alias(f"{col}__nulls"))
        stat_exprs.append(pl.col(col).drop_nulls().n_unique().alias(f"{col}__nunique"))
        if eager_df.schema[col].is_numeric():
            stat_exprs.append(pl.col(col).cast(pl.Float64).min().alias(f"{col}__min"))
            stat_exprs.append(pl.col(col).cast(pl.Float64).max().alias(f"{col}__max"))
            stat_exprs.append(pl.col(col).cast(pl.Float64).mean().alias(f"{col}__mean"))
            stat_exprs.append(pl.col(col).cast(pl.Float64).std(ddof=1).alias(f"{col}__std"))

    stats_row = eager_df.select(stat_exprs).to_dicts()[0]

    null_counts: dict[str, int] = {}
    constant_columns: list[str] = []
    value_ranges: dict[str, dict[str, float | int | None]] = {}

    for col in columns:
        n_null = int(stats_row[f"{col}__nulls"])
        n_uniq = int(stats_row[f"{col}__nunique"])
        null_counts[col] = n_null
        if n_uniq <= 1:
            constant_columns.append(col)

        if eager_df.schema[col].is_numeric():
            col_min = stats_row[f"{col}__min"]
            col_max = stats_row[f"{col}__max"]
            col_mean = stats_row[f"{col}__mean"]
            col_std = stats_row[f"{col}__std"]
            value_ranges[col] = {
                "min": float(col_min) if col_min is not None else None,
                "max": float(col_max) if col_max is not None else None,
                "mean": float(col_mean) if col_mean is not None else None,
                "std": float(col_std) if col_std is not None else None,
                "n_unique": n_uniq,
            }

    # Duplicate row check (sampled when dataset exceeds max_duplicate_rows).
    is_full_dup_check = row_count <= max_duplicate_rows
    if is_full_dup_check:
        dup_target = eager_df
    else:
        dup_target = eager_df.sample(n=max_duplicate_rows, with_replacement=False, seed=seed)

    dup_sample_rows = dup_target.height
    unique_rows = dup_target.n_unique()
    duplicate_rows = dup_sample_rows - unique_rows

    # Outcome rates by treatment arm.
    has_exposure = exposure in columns
    arm_exprs: list[pl.Expr] = [
        pl.len().alias("n"),
        pl.col(primary_outcome).cast(pl.Float64).mean().alias("visit_rate"),
        pl.col(secondary_outcome).cast(pl.Float64).mean().alias("conversion_rate"),
    ]
    if has_exposure:
        arm_exprs.append(pl.col(exposure).cast(pl.Float64).mean().alias("exposure_rate"))

    by_arm_df = eager_df.group_by(treatment).agg(arm_exprs).sort(treatment)
    outcome_rates_by_arm: dict[str, dict[str, float | int]] = {}
    for row in by_arm_df.to_dicts():
        arm_val = int(row[treatment])
        arm_key = "treatment" if arm_val == 1 else ("control" if arm_val == 0 else str(arm_val))
        arm_info: dict[str, float | int] = {
            "n": int(row["n"]),
            "share": float(int(row["n"]) / row_count),
            f"{primary_outcome}_rate": float(row["visit_rate"]),
            f"{secondary_outcome}_rate": float(row["conversion_rate"]),
        }
        if has_exposure:
            arm_info[f"{exposure}_rate"] = float(row["exposure_rate"])
        outcome_rates_by_arm[arm_key] = arm_info

    # Consistency invariant: visit == 0 must imply conversion == 0.
    violations = int(
        eager_df.filter((pl.col(primary_outcome) == 0) & (pl.col(secondary_outcome) != 0)).height
    )

    return {
        "row_count": row_count,
        "column_count": len(columns),
        "null_counts": null_counts,
        "total_nulls": sum(null_counts.values()),
        "duplicates": {
            "is_full_check": is_full_dup_check,
            "checked_rows": dup_sample_rows,
            "duplicate_rows": duplicate_rows,
            "duplicate_rate": float(duplicate_rows / dup_sample_rows),
        },
        "constant_columns": constant_columns,
        "value_ranges": value_ranges,
        "outcome_rates_by_arm": outcome_rates_by_arm,
        "visit_zero_implies_conversion_zero": {
            "violations": violations,
            "passed": violations == 0,
        },
    }
