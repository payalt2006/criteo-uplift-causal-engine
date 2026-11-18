"""Fast unit tests on synthetic data for CUPED, Lin (2013), and GBDT-CUPED estimators."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from uplift.cuped import (
    cross_fit_gbdt_predictions,
    diff_in_means,
    gbdt_cuped,
    lin_regression,
    linear_cuped,
    run_cuped_simulation_study,
)

FAST_CUPED_LGB = {
    "n_estimators": 50,
    "learning_rate": 0.08,
    "num_leaves": 15,
    "min_child_samples": 30,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
}


def _make_nonlinear_cuped_data(
    n: int = 4_000,
    ate: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate randomized experiment where outcome depends nonlinearly on covariates."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n, 4))
    t = rng.binomial(1, 0.5, size=n).astype(np.int8)
    # Nonlinear signal in x[:, 0] and x[:, 1] so GBDT-CUPED beats linear adjustment
    signal = 1.5 * np.sin(2.0 * x[:, 0]) + 0.8 * (x[:, 1] ** 2 - 1.0) + 0.4 * x[:, 2]
    y = signal + ate * t + rng.normal(0.0, 0.5, size=n)
    return x, t, y


def test_gbdt_cuped_unbiased_and_lower_variance_than_diff_in_means() -> None:
    true_ate = 0.15
    n_reps = 40
    diffs = []
    lins = []
    gbdts = []
    ses_diff = []
    ses_gbdt = []

    for rep in range(n_reps):
        x, t, y = _make_nonlinear_cuped_data(n=1_200, ate=true_ate, seed=100 + rep)
        res_d = diff_in_means(t, y)
        res_l = lin_regression(x, t, y)
        res_g = gbdt_cuped(x, t, y, n_folds=2, lgb_params=FAST_CUPED_LGB, seed=100 + rep)
        diffs.append(res_d["ate"])
        lins.append(res_l["ate"])
        gbdts.append(res_g["ate"])
        ses_diff.append(res_d["se"])
        ses_gbdt.append(res_g["se"])

    mean_gbdt = float(np.mean(gbdts))
    var_diff = float(np.var(diffs, ddof=1))
    var_gbdt = float(np.var(gbdts, ddof=1))

    # GBDT-CUPED must be unbiased for true_ate and substantially lower variance than diff-in-means
    assert abs(mean_gbdt - true_ate) < 0.03
    assert abs(float(np.mean(lins)) - true_ate) < 0.03
    assert var_gbdt < 0.45 * var_diff
    assert float(np.mean(ses_gbdt)) < 0.70 * float(np.mean(ses_diff))


def test_aa_false_positive_rate_calibrated_and_leakage_guard() -> None:
    rng = np.random.default_rng(7)
    n_pool = 12_000
    x_pool = rng.normal(0.0, 1.0, size=(n_pool, 4))
    t_pool = rng.binomial(1, 0.5, size=n_pool).astype(np.int8)
    signal = 0.8 * x_pool[:, 0] + 0.6 * np.cos(x_pool[:, 1])
    y_pool = signal + 0.25 * t_pool + rng.normal(0.0, 0.5, size=n_pool)
    mu_hat_pool = cross_fit_gbdt_predictions(
        x_pool, y_pool, n_folds=2, lgb_params=FAST_CUPED_LGB, seed=7
    )

    sim = run_cuped_simulation_study(
        x_pool,
        t_pool,
        y_pool,
        mu_hat_pool,
        sample_sizes=(800,),
        n_reps=120,
        alpha=0.05,
        true_ate=0.25,
        seed=42,
    )
    block = sim["by_sample_size"]["800"]
    for est in ("diff_in_means", "linear_cuped", "lin_regression", "gbdt_cuped"):
        fpr = block["aa_test"][est]["aa_false_positive_rate"]
        cov = block["ab_test"][est]["ci_coverage"]
        assert 0.0 <= fpr <= 0.12, f"{est} A/A FPR={fpr:.3f} out of calibrated range"
        assert cov >= 0.88, f"{est} A/B coverage={cov:.3f} too low"

    # GBDT-CUPED must reduce A/B empirical variance vs diff_in_means
    assert block["ab_test"]["gbdt_cuped"]["variance_reduction_pct"] > 30.0

    # Leakage guard: exposure column must be rejected
    bad_df = pd.DataFrame({"f0": x_pool[:20, 0], "exposure": np.zeros(20)})
    with pytest.raises(ValueError, match="exposure"):
        linear_cuped(bad_df, t_pool[:20], y_pool[:20])
    with pytest.raises(ValueError, match="exposure"):
        gbdt_cuped(bad_df, t_pool[:20], y_pool[:20])
