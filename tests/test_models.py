"""Unit tests for uplift learners and baselines on synthetic planted-effect data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.metrics import roc_auc_score

from uplift.evaluation import qini_coefficient
from uplift.models import (
    CausalForestModel,
    PropensityScorer,
    RandomScorer,
    SLearner,
    TLearner,
    XLearner,
    resolve_lightgbm_params,
)

FAST_LGB_PARAMS = {
    "n_estimators": 80,
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
}


def _generate_heterogeneous_dataset(
    n_rows: int = 24_000,
    seed: int = 42,
    treat_share: float = 0.85,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic randomized dataset with planted CATE = 0.08 when x0 > 0 else 0."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n_rows, 6)).astype(np.float32)
    t = rng.binomial(1, treat_share, size=n_rows).astype(np.int8)

    # Baseline conversion probability: higher for sure-things (x0 <= 0) and varies with x1.
    # Persuadables (x0 > 0) have lower baseline rate but +0.08 treatment uplift, so a naive
    # propensity scorer ranks sure-things first while causal learners rank persuadables first.
    true_group = (x[:, 0] > 0.0).astype(np.int8)
    base_logit = -1.1 + 0.6 * x[:, 1] - 1.4 * true_group
    base_prob = 1.0 / (1.0 + np.exp(-base_logit))

    prob = np.clip(base_prob + t * np.where(true_group == 1, 0.12, 0.0), 0.0, 1.0)
    y = rng.binomial(1, prob).astype(np.int8)
    return x, t, y, true_group


def test_learners_recover_planted_heterogeneous_effect() -> None:
    x_train, t_train, y_train, _ = _generate_heterogeneous_dataset(n_rows=24_000, seed=42)
    x_test, t_test, y_test, true_group_test = _generate_heterogeneous_dataset(
        n_rows=30_000, seed=99
    )

    random_scorer = RandomScorer(seed=42).fit(x_train, t_train, y_train)
    propensity_scorer = PropensityScorer(FAST_LGB_PARAMS, seed=42, max_threads=4).fit(
        x_train, t_train, y_train
    )
    s_learner = SLearner(FAST_LGB_PARAMS, seed=42, max_threads=4).fit(x_train, t_train, y_train)
    t_learner = TLearner(FAST_LGB_PARAMS, seed=42, max_threads=4).fit(x_train, t_train, y_train)
    x_learner = XLearner(FAST_LGB_PARAMS, seed=42, max_threads=4).fit(x_train, t_train, y_train)

    assert x_learner.empirical_propensity_ is not None
    assert x_learner.empirical_propensity_ == pytest.approx(float(np.mean(t_train)), abs=1e-6)

    rand_scores = random_scorer.predict_uplift(x_test)
    prop_scores = propensity_scorer.predict_uplift(x_test)
    s_scores = s_learner.predict_uplift(x_test)
    t_scores = t_learner.predict_uplift(x_test)
    x_scores = x_learner.predict_uplift(x_test)

    # S-, T-, and X-learners must rank the uplift-positive group (x0 > 0) well above chance
    auc_s = float(roc_auc_score(true_group_test, s_scores))
    auc_t = float(roc_auc_score(true_group_test, t_scores))
    auc_x = float(roc_auc_score(true_group_test, x_scores))
    auc_prop = float(roc_auc_score(true_group_test, prop_scores))

    assert auc_s > 0.70
    assert auc_t > 0.70
    assert auc_x > 0.70
    # Propensity scorer targets high-baseline sure-things rather than persuadables
    assert auc_prop < 0.50

    # Uplift learners must beat random and propensity on Qini coefficient
    q_rand = qini_coefficient(y_test, t_test, rand_scores)
    q_prop = qini_coefficient(y_test, t_test, prop_scores)
    q_s = qini_coefficient(y_test, t_test, s_scores)
    q_t = qini_coefficient(y_test, t_test, t_scores)
    q_x = qini_coefficient(y_test, t_test, x_scores)

    assert abs(q_rand) < 0.08
    assert q_s > q_rand and q_s > q_prop
    assert q_t > q_rand and q_t > q_prop
    assert q_x > q_rand and q_x > q_prop


def test_planted_effect_at_005_threshold() -> None:
    """Verify S, T, X learners also recover a smaller +0.05 effect on x0 > 0."""
    rng = np.random.default_rng(7)
    n_train, n_test = 30_000, 12_000

    def sample_split(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x = rng.normal(0.0, 1.0, size=(n, 4)).astype(np.float32)
        t = rng.binomial(1, 0.5, size=n).astype(np.int8)
        grp = (x[:, 0] > 0.0).astype(np.int8)
        p = 0.10 + t * np.where(grp == 1, 0.05, 0.0)
        y = rng.binomial(1, p, size=n).astype(np.int8)
        return x, t, y, grp

    x_tr, t_tr, y_tr, _ = sample_split(n_train)
    x_te, _, _, grp_te = sample_split(n_test)

    for cls in (SLearner, TLearner, XLearner):
        model = cls(FAST_LGB_PARAMS, seed=42, max_threads=4).fit(x_tr, t_tr, y_tr)
        preds = model.predict_uplift(x_te)
        auc = float(roc_auc_score(grp_te, preds))
        assert auc > 0.70, f"{cls.__name__} AUC on true group was {auc:.3f} <= 0.70"


def test_dataframe_inputs_leakage_guard_and_thread_cap() -> None:
    rng = np.random.default_rng(11)
    n = 1_000
    df_pl = pl.DataFrame(
        {
            "f0": rng.normal(size=n).astype(np.float32),
            "f1": rng.normal(size=n).astype(np.float32),
            "exposure": rng.integers(0, 2, size=n, dtype=np.int8),
        }
    )
    t = rng.binomial(1, 0.5, size=n).astype(np.int8)
    y = rng.binomial(1, 0.2, size=n).astype(np.int8)

    # Leakage guard rejects DataFrame containing exposure
    with pytest.raises(ValueError, match="exposure"):
        SLearner(FAST_LGB_PARAMS).fit(df_pl, t, y)

    valid_pd = pd.DataFrame({"f0": df_pl["f0"].to_numpy(), "f1": df_pl["f1"].to_numpy()})
    model_a = TLearner({**FAST_LGB_PARAMS, "min_child_samples": 20}, seed=42).fit(valid_pd, t, y)
    model_b = TLearner({**FAST_LGB_PARAMS, "min_child_samples": 20}, seed=42).fit(valid_pd, t, y)
    assert np.allclose(model_a.predict_uplift(valid_pd), model_b.predict_uplift(valid_pd))

    with pytest.raises(ValueError, match="exposure"):
        model_a.predict_uplift(df_pl)

    # Thread cap enforcement
    resolved = resolve_lightgbm_params({"num_threads": 32, "bagging_freq": 2}, max_threads=16)
    assert resolved["n_jobs"] == 8
    assert resolved["subsample_freq"] == 2
    assert "num_threads" not in resolved
    assert "bagging_freq" not in resolved


def test_causal_forest_wrapper_recovers_heterogeneous_effect_and_ate() -> None:
    x_train, t_train, y_train, _ = _generate_heterogeneous_dataset(n_rows=10_000, seed=42)
    x_test, t_test, y_test, true_group_test = _generate_heterogeneous_dataset(n_rows=8_000, seed=99)

    cf = CausalForestModel(
        FAST_LGB_PARAMS,
        n_estimators=40,
        min_samples_leaf=50,
        propensity_mode="constant",
        seed=42,
        max_threads=4,
    ).fit(x_train, t_train, y_train)

    preds = cf.predict_uplift(x_test)
    assert float(roc_auc_score(true_group_test, preds)) > 0.70
    assert qini_coefficient(y_test, t_test, preds) > 0.05

    inf = cf.ate_inference(x_test, alpha=0.05)
    assert inf["ci_low"] < inf["ate"] < inf["ci_high"]
    # True overall ATE is ~0.06 (0.12 on half the population)
    assert 0.01 < inf["ate"] < 0.12
