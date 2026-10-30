"""Unit tests for SRM, covariate balance, propensity AUC, and data-quality checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.metrics import roc_auc_score

from uplift.checks import (
    _weighted_roc_auc_presorted,
    data_quality_report,
    propensity_auc_check,
    srm_test,
    standardized_mean_differences,
)
from uplift.data import FEATURES, PRIMARY_OUTCOME, SECONDARY_OUTCOME, TREATMENT


def test_srm_test_passes_and_flags() -> None:
    # Correct 0.85 split at n=1,000,000 passes
    ok = srm_test(n_treat=850_000, n_ctrl=150_000, expected_treat_share=0.85)
    assert ok["n_total"] == 1_000_000
    assert ok["observed_treat_share"] == pytest.approx(0.85)
    assert ok["chi2_statistic"] == pytest.approx(0.0)
    assert ok["p_value"] == pytest.approx(1.0)
    assert ok["alpha"] == pytest.approx(0.001)
    assert ok["srm_detected"] is False

    # Skewed 0.80 vs 0.85 split at n=1,000,000 is strongly flagged
    bad = srm_test(n_treat=800_000, n_ctrl=200_000, expected_treat_share=0.85)
    assert bad["observed_treat_share"] == pytest.approx(0.80)
    assert bad["p_value"] < 0.001
    assert bad["srm_detected"] is True

    with pytest.raises(ValueError, match="non-negative"):
        srm_test(-1, 100, 0.85)
    with pytest.raises(ValueError, match="positive"):
        srm_test(0, 0, 0.85)
    with pytest.raises(ValueError, match="expected_treat_share"):
        srm_test(85, 15, 1.0)
    with pytest.raises(ValueError, match="alpha"):
        srm_test(85, 15, 0.85, alpha=0.0)


def test_standardized_mean_differences_random_vs_confounded() -> None:
    rng = np.random.default_rng(42)
    n = 20_000
    cols = FEATURES[:4]

    # Pure random assignment -> |SMD| near 0
    random_data: dict[str, np.ndarray] = {
        c: rng.normal(0.0, 1.0, size=n).astype(np.float32) for c in cols
    }
    treatment = rng.binomial(1, 0.85, size=n).astype(np.int8)
    random_data[TREATMENT] = treatment
    df_rand = pl.DataFrame(random_data)

    res_rand = standardized_mean_differences(df_rand, features=cols, treatment=TREATMENT)
    assert res_rand["max_abs_smd"] < 0.05
    assert res_rand["any_flagged"] is False
    assert res_rand["flagged_features"] == []

    # Confounded assignment -> f0 shifted by +0.8 in treatment arm
    conf_data = dict(random_data)
    conf_data["f0"] = (random_data["f0"] + 0.8 * treatment).astype(np.float32)
    df_conf = pd.DataFrame(conf_data)  # also exercise pandas DataFrame input

    res_conf = standardized_mean_differences(df_conf, features=cols, treatment=TREATMENT)
    assert res_conf["any_flagged"] is True
    assert "f0" in res_conf["flagged_features"]
    assert res_conf["per_feature"]["f0"]["smd"] > 0.7
    assert res_conf["per_feature"]["f0"]["flagged"] is True
    assert res_conf["per_feature"]["f1"]["flagged"] is False

    # Leakage guard: exposure must be rejected
    with pytest.raises(ValueError, match="exposure"):
        standardized_mean_differences(df_rand, features=[*cols, "exposure"])


def test_propensity_auc_check_random_vs_confounded() -> None:
    rng = np.random.default_rng(123)
    n = 6_000
    cols = FEATURES[:4]
    x = rng.normal(0.0, 1.0, size=(n, len(cols))).astype(np.float32)

    fast_lgb = {
        "n_estimators": 25,
        "learning_rate": 0.1,
        "num_leaves": 15,
        "min_child_samples": 50,
    }

    # Random treatment assignment -> AUC near 0.50
    t_rand = rng.binomial(1, 0.85, size=n).astype(np.int8)
    df_rand = pl.DataFrame({col: x[:, i] for i, col in enumerate(cols)} | {TREATMENT: t_rand})
    res_rand = propensity_auc_check(
        df_rand,
        features=cols,
        treatment=TREATMENT,
        max_rows=5_000,
        n_splits=3,
        n_bootstrap=60,
        max_threads=4,
        seed=42,
        lgb_params=fast_lgb,
    )
    assert res_rand["sample_rows"] == 5_000
    assert res_rand["total_rows"] == 6_000
    assert res_rand["sampled"] is True
    assert 0.44 <= res_rand["oof_auc"] <= 0.56
    assert res_rand["ci_low"] <= res_rand["oof_auc"] <= res_rand["ci_high"]

    # Confounded treatment assignment -> high AUC
    logits = 1.2 * x[:, 0] - 0.9 * x[:, 1]
    probs = 1.0 / (1.0 + np.exp(-logits))
    t_conf = rng.binomial(1, probs).astype(np.int8)
    df_conf = pl.DataFrame({col: x[:, i] for i, col in enumerate(cols)} | {TREATMENT: t_conf})
    res_conf = propensity_auc_check(
        df_conf,
        features=cols,
        treatment=TREATMENT,
        max_rows=6_000,
        n_splits=3,
        n_bootstrap=60,
        max_threads=4,
        seed=42,
        lgb_params=fast_lgb,
    )
    assert res_conf["oof_auc"] > 0.75
    assert res_conf["ci_low"] > 0.70

    with pytest.raises(ValueError, match="exposure"):
        propensity_auc_check(df_rand, features=[*cols, "exposure"])


def test_weighted_roc_auc_presorted_matches_sklearn_with_ties() -> None:
    rng = np.random.default_rng(7)
    y = rng.binomial(1, 0.3, size=500)
    # Discrete rounded scores guarantee many ties
    scores = np.round(rng.uniform(0.0, 1.0, size=500), 2)
    weights = rng.integers(0, 5, size=500).astype(np.float64)

    order = np.argsort(scores, kind="mergesort")
    y_sorted = y[order].astype(np.float64)
    s_sorted = scores[order]
    is_new = np.empty(len(s_sorted), dtype=bool)
    is_new[0] = True
    is_new[1:] = s_sorted[1:] != s_sorted[:-1]
    group_starts = np.flatnonzero(is_new)

    fast_auc = _weighted_roc_auc_presorted(y_sorted, group_starts, weights[order])
    sklearn_auc = float(roc_auc_score(y, scores, sample_weight=weights))
    assert fast_auc == pytest.approx(sklearn_auc, abs=1e-12)


def test_data_quality_report_catches_injected_issues() -> None:
    rng = np.random.default_rng(99)
    n = 300
    f0 = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    f1 = np.full(n, 3.5, dtype=np.float32)  # constant column
    treatment = rng.binomial(1, 0.85, size=n).astype(np.int8)
    visit = rng.binomial(1, 0.1, size=n).astype(np.int8)
    conversion = (visit & rng.binomial(1, 0.3, size=n)).astype(np.int8)
    exposure = (treatment & rng.binomial(1, 0.5, size=n)).astype(np.int8)

    # Inject 3 nulls in f0
    f0_list: list[float | None] = [float(v) for v in f0]
    f0_list[0] = None
    f0_list[10] = None
    f0_list[20] = None

    # Inject 2 visit=0 & conversion=1 violations (ensure rows 1 and 2 have visit=0, conv=1)
    visit[1] = 0
    conversion[1] = 1
    visit[2] = 0
    conversion[2] = 1

    base_df = pl.DataFrame(
        {
            "f0": pl.Series(f0_list, dtype=pl.Float32),
            "f1": pl.Series(f1, dtype=pl.Float32),
            TREATMENT: pl.Series(treatment, dtype=pl.Int8),
            PRIMARY_OUTCOME: pl.Series(visit, dtype=pl.Int8),
            SECONDARY_OUTCOME: pl.Series(conversion, dtype=pl.Int8),
            "exposure": pl.Series(exposure, dtype=pl.Int8),
        }
    )

    # Inject 2 exact duplicate rows (from rows with non-null f0 and valid visit/conv)
    row_a = base_df.slice(5, 1)
    row_b = base_df.slice(6, 1)
    # Ensure row_a and row_b didn't accidentally collide with visit=0 & conv=1
    df = pl.concat([base_df, row_a, row_b])

    report = data_quality_report(df, max_duplicate_rows=10_000, seed=42)
    assert report["row_count"] == n + 2
    assert report["null_counts"]["f0"] == 3
    assert report["total_nulls"] == 3
    assert report["duplicates"]["is_full_check"] is True
    assert report["duplicates"]["duplicate_rows"] == 2
    assert "f1" in report["constant_columns"]
    assert "f0" not in report["constant_columns"]
    assert report["value_ranges"]["f1"]["min"] == pytest.approx(3.5)
    assert report["value_ranges"]["f1"]["max"] == pytest.approx(3.5)
    assert "treatment" in report["outcome_rates_by_arm"]
    assert "control" in report["outcome_rates_by_arm"]
    assert report["visit_zero_implies_conversion_zero"]["violations"] == 2
    assert report["visit_zero_implies_conversion_zero"]["passed"] is False

    # Exercise sampled duplicate check path
    sampled_report = data_quality_report(df, max_duplicate_rows=50, seed=42)
    assert sampled_report["duplicates"]["is_full_check"] is False
    assert sampled_report["duplicates"]["checked_rows"] == 50
