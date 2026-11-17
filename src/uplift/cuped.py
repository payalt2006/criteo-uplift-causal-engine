"""CUPED, Lin (2013) regression adjustment, and cross-fitted GBDT-CUPED/CUPAC estimators.

Criteo Uplift v2.1 has no pre-period outcome history; instead, the 12 pre-treatment
covariates ``f0``..``f11`` are valid pre-treatment covariates for variance reduction.
Post-treatment ``exposure`` must NEVER enter any covariate matrix (enforced via
``validate_feature_columns``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import lightgbm as lgb
import numpy as np
from scipy import stats
from sklearn.model_selection import KFold

from uplift.data import validate_feature_columns
from uplift.models import resolve_lightgbm_params

if TYPE_CHECKING:
    import pandas as pd
    import polars as pl


def _coerce_matrix(X: np.ndarray | pd.DataFrame | pl.DataFrame) -> np.ndarray:
    """Coerce 2D feature matrix to ``float64`` after enforcing the leakage guard."""
    if hasattr(X, "columns"):
        validate_feature_columns(list(X.columns))  # type: ignore[union-attr]
        arr = X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)  # type: ignore[union-attr]
    else:
        arr = np.asarray(X)

    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D feature matrix X, got shape {arr.shape}.")
    return np.asarray(arr, dtype=np.float64)


def _coerce_vector_pair(
    t: np.ndarray | Sequence[int],
    y: np.ndarray | Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and coerce treatment (0/1) and outcome vectors of equal length."""
    t_arr = np.asarray(t)
    y_arr = np.asarray(y, dtype=np.float64)
    if t_arr.ndim != 1 or y_arr.ndim != 1 or t_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(
            f"t and y must be 1D arrays of equal length; got {t_arr.shape} and {y_arr.shape}."
        )
    if t_arr.shape[0] < 4:
        raise ValueError(f"At least 4 observations are required, got {t_arr.shape[0]}.")
    if not np.all((t_arr == 0) | (t_arr == 1)):
        raise ValueError("t must contain only binary values 0 and 1.")
    if not np.all(np.isfinite(y_arr)):
        raise ValueError("y contains NaN or Inf values.")
    t_i8 = t_arr.astype(np.int8, copy=False)
    n_treat = int(np.count_nonzero(t_i8))
    if n_treat < 2 or len(t_i8) - n_treat < 2:
        raise ValueError("Both treatment and control arms must have at least 2 observations.")
    return t_i8, y_arr


def _welch_inference(
    y1: np.ndarray,
    y0: np.ndarray,
    *,
    estimator: str,
    alpha: float = 0.05,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute Welch two-sample difference-in-means, SE, t-CI, and p-value."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}.")
    n1 = float(len(y1))
    n0 = float(len(y0))
    m1 = float(np.mean(y1))
    m0 = float(np.mean(y0))
    ate = m1 - m0

    v1 = float(np.var(y1, ddof=1))
    v0 = float(np.var(y0, ddof=1))
    se_sq = v1 / n1 + v0 / n0
    se = float(np.sqrt(max(se_sq, 0.0)))

    if se <= 0.0:
        p_val = 0.0 if ate != 0.0 else 1.0
        ci_low, ci_high = ate, ate
    else:
        num = se_sq**2
        den = ((v1 / n1) ** 2) / (n1 - 1.0) + ((v0 / n0) ** 2) / (n0 - 1.0)
        df = float(num / den) if den > 0.0 else float(n1 + n0 - 2.0)
        t_stat = ate / se
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=df))
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))
        ci_low = ate - t_crit * se
        ci_high = ate + t_crit * se

    out: dict[str, Any] = {
        "estimator": estimator,
        "ate": float(ate),
        "se": float(se),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": float(p_val),
        "significant": bool(p_val < alpha),
        "alpha": float(alpha),
    }
    if extra:
        out.update(extra)
    return out


def diff_in_means(
    t: np.ndarray | Sequence[int],
    y: np.ndarray | Sequence[float],
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Unadjusted difference-in-means ATE estimator with Welch inference."""
    t_arr, y_arr = _coerce_vector_pair(t, y)
    mask = t_arr == 1
    return _welch_inference(y_arr[mask], y_arr[~mask], estimator="diff_in_means", alpha=alpha)


def _cuped_theta(y: np.ndarray, covariate: np.ndarray) -> float:
    """Compute optimal scalar CUPED coefficient ``Cov(y, x) / Var(x)``."""
    x_c = covariate - float(np.mean(covariate))
    var_x = float(np.dot(x_c, x_c))
    if var_x <= 1e-18:
        return 0.0
    y_c = y - float(np.mean(y))
    return float(np.dot(x_c, y_c) / var_x)


def linear_cuped(
    X: np.ndarray | pd.DataFrame | pl.DataFrame,
    t: np.ndarray | Sequence[int],
    y: np.ndarray | Sequence[float],
    *,
    feature_index: int | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Single-covariate linear CUPED using the feature most correlated with ``y``."""
    x_mat = _coerce_matrix(X)
    t_arr, y_arr = _coerce_vector_pair(t, y)
    if x_mat.shape[0] != len(y_arr):
        raise ValueError(f"Row mismatch: X has {x_mat.shape[0]}, y has {len(y_arr)}.")

    if feature_index is None:
        y_c = y_arr - float(np.mean(y_arr))
        y_ss = float(np.dot(y_c, y_c))
        x_c = x_mat - np.mean(x_mat, axis=0, keepdims=True)
        x_ss = np.sum(x_c * x_c, axis=0)
        denom = np.sqrt(np.maximum(x_ss * y_ss, 0.0))
        safe_denom = np.where(denom > 1e-18, denom, 1.0)
        corrs = np.where(denom > 1e-18, np.abs(x_c.T @ y_c) / safe_denom, 0.0)
        best_idx = int(np.argmax(corrs))
        best_corr = float(corrs[best_idx])
    else:
        best_idx = int(feature_index)
        if not (0 <= best_idx < x_mat.shape[1]):
            raise ValueError(f"feature_index {best_idx} out of range [0, {x_mat.shape[1]}).")
        x_col = x_mat[:, best_idx]
        best_corr = float(abs(np.corrcoef(x_col, y_arr)[0, 1])) if np.std(x_col) > 0 else 0.0

    cov_col = x_mat[:, best_idx]
    theta = _cuped_theta(y_arr, cov_col)
    y_adj = y_arr - theta * (cov_col - float(np.mean(cov_col)))
    mask = t_arr == 1
    return _welch_inference(
        y_adj[mask],
        y_adj[~mask],
        estimator="linear_cuped",
        alpha=alpha,
        extra={
            "selected_feature_index": best_idx,
            "abs_corr": best_corr,
            "theta": theta,
        },
    )


def lin_regression(
    X: np.ndarray | pd.DataFrame | pl.DataFrame,
    t: np.ndarray | Sequence[int],
    y: np.ndarray | Sequence[float],
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Lin (2013) fully interacted regression adjustment ``y ~ 1 + t + X_c + t * X_c``.

    Uses Eicker-Huber-White HC1 heteroskedasticity-consistent standard errors.
    """
    x_mat = _coerce_matrix(X)
    t_arr, y_arr = _coerce_vector_pair(t, y)
    if x_mat.shape[0] != len(y_arr):
        raise ValueError(f"Row mismatch: X has {x_mat.shape[0]}, y has {len(y_arr)}.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}.")

    n = len(y_arr)
    x_centered = x_mat - np.mean(x_mat, axis=0, keepdims=True)
    # Drop near-constant columns to keep normal equations well-conditioned
    non_const = np.std(x_centered, axis=0) > 1e-12
    x_use = x_centered[:, non_const]

    t_f = t_arr.astype(np.float64, copy=False)
    if x_use.shape[1] > 0:
        tx = t_f[:, None] * x_use
        design = np.column_stack((np.ones(n, dtype=np.float64), t_f, x_use, tx))
    else:
        design = np.column_stack((np.ones(n, dtype=np.float64), t_f))

    k = design.shape[1]
    xtx = design.T @ design
    xtx_inv = np.linalg.pinv(xtx)
    beta = xtx_inv @ (design.T @ y_arr)
    ate = float(beta[1])

    resid = y_arr - design @ beta
    weighted = design * resid[:, None]
    meat = weighted.T @ weighted
    dof_scale = n / max(n - k, 1)
    cov_hc1 = dof_scale * (xtx_inv @ meat @ xtx_inv)
    se = float(np.sqrt(max(float(cov_hc1[1, 1]), 0.0)))

    if se <= 0.0:
        p_val = 0.0 if ate != 0.0 else 1.0
        ci_low, ci_high = ate, ate
    else:
        df = max(n - k, 1)
        t_stat = ate / se
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=df))
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))
        ci_low = ate - t_crit * se
        ci_high = ate + t_crit * se

    return {
        "estimator": "lin_regression",
        "ate": ate,
        "se": se,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": float(p_val),
        "significant": bool(p_val < alpha),
        "alpha": float(alpha),
        "n_covariates_used": int(x_use.shape[1]),
    }


def cross_fit_gbdt_predictions(
    X: np.ndarray | pd.DataFrame | pl.DataFrame,
    y: np.ndarray | Sequence[float],
    *,
    n_folds: int = 2,
    lgb_params: Mapping[str, Any] | None = None,
    seed: int = 42,
    max_threads: int = 8,
) -> np.ndarray:
    """Compute leak-free out-of-fold LightGBM outcome predictions ``E[y | X]``.

    Never uses treatment ``t`` or post-treatment columns (enforced via leakage check).
    """
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}.")
    x_mat = _coerce_matrix(X)
    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.ndim != 1 or len(y_arr) != x_mat.shape[0]:
        raise ValueError("y must be 1D with length matching X.")

    params = resolve_lightgbm_params(lgb_params, seed=seed, max_threads=max_threads)
    params["objective"] = "regression"

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    oof_pred = np.empty(len(y_arr), dtype=np.float64)
    x_f32 = x_mat.astype(np.float32, copy=False)

    for fold_idx, (tr_idx, va_idx) in enumerate(kf.split(x_f32)):
        fold_params = dict(params)
        fold_params["random_state"] = int(seed) + fold_idx
        reg = lgb.LGBMRegressor(**fold_params)
        reg.fit(x_f32[tr_idx], y_arr[tr_idx])
        oof_pred[va_idx] = reg.predict(x_f32[va_idx])

    return oof_pred


def gbdt_cuped(
    X: np.ndarray | pd.DataFrame | pl.DataFrame,
    t: np.ndarray | Sequence[int],
    y: np.ndarray | Sequence[float],
    *,
    mu_hat: np.ndarray | Sequence[float] | None = None,
    n_folds: int = 2,
    lgb_params: Mapping[str, Any] | None = None,
    seed: int = 42,
    max_threads: int = 8,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """GBDT-CUPED / CUPAC estimator using out-of-sample ``E[y | X]`` as covariate.

    If ``mu_hat`` is omitted, performs 2-fold cross-fitting of LightGBM on ``(X, y)``
    so each row's prediction comes from a model that never saw that row.
    """
    x_mat = _coerce_matrix(X)
    t_arr, y_arr = _coerce_vector_pair(t, y)
    if x_mat.shape[0] != len(y_arr):
        raise ValueError(f"Row mismatch: X has {x_mat.shape[0]}, y has {len(y_arr)}.")

    if mu_hat is None:
        pred = cross_fit_gbdt_predictions(
            x_mat,
            y_arr,
            n_folds=n_folds,
            lgb_params=lgb_params,
            seed=seed,
            max_threads=max_threads,
        )
    else:
        pred = np.asarray(mu_hat, dtype=np.float64)
        if pred.shape != (len(y_arr),):
            raise ValueError(f"mu_hat must have shape ({len(y_arr)},), got {pred.shape}.")
        if not np.all(np.isfinite(pred)):
            raise ValueError("mu_hat contains NaN or Inf values.")

    theta = _cuped_theta(y_arr, pred)
    y_adj = y_arr - theta * (pred - float(np.mean(pred)))
    mask = t_arr == 1
    return _welch_inference(
        y_adj[mask],
        y_adj[~mask],
        estimator="gbdt_cuped",
        alpha=alpha,
        extra={"theta": theta},
    )


def _summarize_mc_arm(
    records: list[dict[str, Any]],
    *,
    base_var: float,
    true_ate: float | None = None,
) -> dict[str, float]:
    """Summarize Monte Carlo estimates across repetitions for one estimator."""
    ates = np.array([r["ate"] for r in records], dtype=np.float64)
    ses = np.array([r["se"] for r in records], dtype=np.float64)
    sigs = np.array([1.0 if r["significant"] else 0.0 for r in records], dtype=np.float64)

    emp_sd = float(np.std(ates, ddof=1)) if len(ates) > 1 else 0.0
    emp_var = float(np.var(ates, ddof=1)) if len(ates) > 1 else 0.0
    var_ratio = float(emp_var / base_var) if base_var > 0.0 else 1.0
    var_red_pct = float(100.0 * (1.0 - var_ratio))
    n_red = float(1.0 - var_ratio)

    summary: dict[str, float] = {
        "n_reps": int(len(records)),
        "mean_estimate": float(np.mean(ates)),
        "empirical_sd": emp_sd,
        "variance": emp_var,
        "mean_estimated_se": float(np.mean(ses)),
        "variance_ratio_vs_diff": var_ratio,
        "variance_reduction_pct": var_red_pct,
        "implied_sample_size_reduction": n_red,
        "implied_sample_size_reduction_pct": float(100.0 * n_red),
        "rejection_rate": float(np.mean(sigs)),
    }
    if true_ate is not None:
        covered = np.array(
            [1.0 if (r["ci_low"] <= true_ate <= r["ci_high"]) else 0.0 for r in records],
            dtype=np.float64,
        )
        summary["ci_coverage"] = float(np.mean(covered))
    return summary


def run_cuped_simulation_study(
    X_pool: np.ndarray,
    t_pool: np.ndarray,
    y_pool: np.ndarray,
    mu_hat_pool: np.ndarray,
    *,
    sample_sizes: Sequence[int] = (50_000, 200_000),
    n_reps: int = 200,
    alpha: float = 0.05,
    true_ate: float | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Monte Carlo A/A (control-only 50/50 relabel) and A/B (50/50 balanced) studies."""
    x_arr = _coerce_matrix(X_pool)
    t_arr, y_arr = _coerce_vector_pair(t_pool, y_pool)
    mu_arr = np.asarray(mu_hat_pool, dtype=np.float64)
    if mu_arr.shape != (len(y_arr),) or x_arr.shape[0] != len(y_arr):
        raise ValueError("X_pool, t_pool, y_pool, and mu_hat_pool must share row count.")

    ctrl_idx = np.flatnonzero(t_arr == 0)
    treat_idx = np.flatnonzero(t_arr == 1)

    if true_ate is None:
        true_ate = float(np.mean(y_arr[treat_idx]) - np.mean(y_arr[ctrl_idx]))

    rng = np.random.default_rng(seed)
    estimators = ("diff_in_means", "linear_cuped", "lin_regression", "gbdt_cuped")
    results_by_n: dict[str, Any] = {}

    for n in sample_sizes:
        n_int = int(n)
        n_half = n_int // 2
        if n_int > len(ctrl_idx):
            raise ValueError(f"A/A sample size {n_int} exceeds control pool size {len(ctrl_idx)}.")
        if n_half > len(ctrl_idx) or (n_int - n_half) > len(treat_idx):
            raise ValueError(
                f"A/B sample size {n_int} exceeds arm pool sizes "
                f"(ctrl={len(ctrl_idx)}, treat={len(treat_idx)})."
            )

        aa_records: dict[str, list[dict[str, Any]]] = {e: [] for e in estimators}
        ab_records: dict[str, list[dict[str, Any]]] = {e: [] for e in estimators}

        for _ in range(n_reps):
            # A/A: control-only rows with random 50/50 treatment relabel
            idx_aa = rng.choice(ctrl_idx, size=n_int, replace=False)
            t_aa = np.zeros(n_int, dtype=np.int8)
            t_aa[:n_half] = 1
            rng.shuffle(t_aa)
            x_aa = x_arr[idx_aa]
            y_aa = y_arr[idx_aa]
            mu_aa = mu_arr[idx_aa]

            aa_records["diff_in_means"].append(diff_in_means(t_aa, y_aa, alpha=alpha))
            aa_records["linear_cuped"].append(linear_cuped(x_aa, t_aa, y_aa, alpha=alpha))
            aa_records["lin_regression"].append(lin_regression(x_aa, t_aa, y_aa, alpha=alpha))
            aa_records["gbdt_cuped"].append(gbdt_cuped(x_aa, t_aa, y_aa, mu_hat=mu_aa, alpha=alpha))

            # A/B: real arms with 50/50 balanced subsample
            c_sub = rng.choice(ctrl_idx, size=n_half, replace=False)
            t_sub = rng.choice(treat_idx, size=n_int - n_half, replace=False)
            idx_ab = np.concatenate((t_sub, c_sub))
            t_ab = np.concatenate(
                (np.ones(len(t_sub), dtype=np.int8), np.zeros(len(c_sub), dtype=np.int8))
            )
            x_ab = x_arr[idx_ab]
            y_ab = y_arr[idx_ab]
            mu_ab = mu_arr[idx_ab]

            ab_records["diff_in_means"].append(diff_in_means(t_ab, y_ab, alpha=alpha))
            ab_records["linear_cuped"].append(linear_cuped(x_ab, t_ab, y_ab, alpha=alpha))
            ab_records["lin_regression"].append(lin_regression(x_ab, t_ab, y_ab, alpha=alpha))
            ab_records["gbdt_cuped"].append(gbdt_cuped(x_ab, t_ab, y_ab, mu_hat=mu_ab, alpha=alpha))

        aa_base_var = float(np.var([r["ate"] for r in aa_records["diff_in_means"]], ddof=1))
        ab_base_var = float(np.var([r["ate"] for r in ab_records["diff_in_means"]], ddof=1))

        aa_summary: dict[str, Any] = {}
        ab_summary: dict[str, Any] = {}
        for est in estimators:
            s_aa = _summarize_mc_arm(aa_records[est], base_var=aa_base_var, true_ate=0.0)
            s_aa["aa_false_positive_rate"] = s_aa.pop("rejection_rate")
            aa_summary[est] = s_aa

            s_ab = _summarize_mc_arm(ab_records[est], base_var=ab_base_var, true_ate=true_ate)
            s_ab["ab_power"] = s_ab.pop("rejection_rate")
            ab_summary[est] = s_ab

        results_by_n[str(n_int)] = {
            "sample_size": n_int,
            "aa_test": aa_summary,
            "ab_test": ab_summary,
        }

    return {
        "pool_rows": int(len(y_arr)),
        "pool_control_rows": int(len(ctrl_idx)),
        "pool_treated_rows": int(len(treat_idx)),
        "true_ate_target": float(true_ate),
        "n_reps": int(n_reps),
        "alpha": float(alpha),
        "by_sample_size": results_by_n,
    }
