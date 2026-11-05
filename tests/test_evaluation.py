"""Unit tests for vectorized uplift evaluation metrics and Poisson bootstrap CIs."""

from __future__ import annotations

import numpy as np
import pytest

from uplift.evaluation import (
    auuc,
    bootstrap_ci,
    evaluate_model_with_ci,
    paired_bootstrap_diff,
    qini_coefficient,
    qini_curve,
    uplift_at_k,
    uplift_curve,
)


def _make_planted_uplift_data(
    n: int = 20_000,
    seed: int = 42,
    treat_prob: float = 0.85,
    effect_size: float = 0.20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic randomized trial with heterogeneous uplift on x0 > 0."""
    rng = np.random.default_rng(seed)
    x0 = rng.normal(0.0, 1.0, size=n)
    t = rng.binomial(1, treat_prob, size=n).astype(np.int8)
    true_tau = np.where(x0 > 0.0, effect_size, 0.0)
    base_prob = 0.10
    p = base_prob + t * true_tau
    y = rng.binomial(1, p, size=n).astype(np.int8)
    return y, t, x0, true_tau


def test_curves_endpoints_and_oracle_beats_random() -> None:
    y, t, x0, true_tau = _make_planted_uplift_data(n=25_000, seed=7)
    rng = np.random.default_rng(99)
    random_score = rng.uniform(0.0, 1.0, size=len(y))
    # Continuous oracle score aligned with true heterogeneous effect
    oracle_score = np.where(x0 > 0.0, 1.0 + 0.01 * x0, 0.0 + 0.01 * x0)

    frac_u, gain_u = uplift_curve(y, t, oracle_score, n_points=100)
    frac_q, gain_q = qini_curve(y, t, oracle_score, n_points=100)

    assert len(frac_u) == 101
    assert len(frac_q) == 101
    assert frac_u[0] == pytest.approx(0.0)
    assert frac_u[-1] == pytest.approx(1.0)
    assert gain_u[0] == pytest.approx(0.0)
    assert gain_q[0] == pytest.approx(0.0)

    # Endpoint must match overall ATE * N for uplift_curve and Y_t - Y_c * N_t / N_c for qini_curve
    nt = float(np.sum(t == 1))
    nc = float(np.sum(t == 0))
    yt = float(np.sum(y[t == 1]))
    yc = float(np.sum(y[t == 0]))
    expected_u_end = (yt / nt - yc / nc) * (nt + nc)
    expected_q_end = yt - yc * (nt / nc)
    assert gain_u[-1] == pytest.approx(expected_u_end, rel=1e-9)
    assert gain_q[-1] == pytest.approx(expected_q_end, rel=1e-9)

    q_oracle = qini_coefficient(y, t, oracle_score)
    q_random = qini_coefficient(y, t, random_score)
    a_oracle = auuc(y, t, oracle_score)
    a_random = auuc(y, t, random_score)

    assert q_oracle > 0.15
    assert a_oracle > 0.15
    assert abs(q_random) < 0.05
    assert abs(a_random) < 0.05
    assert q_oracle > q_random
    assert a_oracle > a_random

    # Top-k uplift on oracle must exceed top-k on random and reflect planted ~0.20 effect
    u10_oracle = uplift_at_k(y, t, oracle_score, k=0.1)
    u20_oracle = uplift_at_k(y, t, oracle_score, k=0.2)
    u30_oracle = uplift_at_k(y, t, oracle_score, k=0.3)
    u10_random = uplift_at_k(y, t, random_score, k=0.1)

    assert u10_oracle == pytest.approx(0.20, abs=0.05)
    assert u10_oracle > u10_random
    # Since 50% of population has effect 0.20 and 50% has 0, u10/u20/u30 should all be ~0.20
    assert u20_oracle > 0.14
    assert u30_oracle > 0.14


def test_constant_score_tie_breaking_is_unbiased_on_sorted_treatment() -> None:
    # Construct dataset sorted by treatment (all t=1 first, then all t=0) with constant score.
    n = 4_000
    rng = np.random.default_rng(12)
    t = np.concatenate([np.ones(3_000, dtype=np.int8), np.zeros(1_000, dtype=np.int8)])
    y = rng.binomial(1, 0.10 + 0.05 * t, size=n).astype(np.int8)
    const_score = np.zeros(n, dtype=np.float64)

    q_const = qini_coefficient(y, t, const_score, seed=42)
    a_const = auuc(y, t, const_score, seed=42)
    assert abs(q_const) < 0.08
    assert abs(a_const) < 0.08


def test_bootstrap_ci_contains_true_value_and_matches_per_row() -> None:
    # Simple homogeneous ATE = 0.10 everywhere, so true uplift_at_10 == 0.10.
    n = 20_000
    rng = np.random.default_rng(123)
    t = rng.binomial(1, 0.5, size=n).astype(np.int8)
    y = rng.binomial(1, 0.20 + 0.10 * t, size=n).astype(np.int8)
    score = rng.uniform(0.0, 1.0, size=n)

    ci_fast = bootstrap_ci(uplift_at_k, y, t, score, n_boot=200, seed=42, k=0.1)
    assert ci_fast["ci_low"] < ci_fast["mean"] < ci_fast["ci_high"]
    assert ci_fast["ci_low"] <= 0.10 <= ci_fast["ci_high"]

    # Compare fast bin-collapsed path vs general chunked per-row Poisson path via wrapper
    def uplift_at_10_custom(
        yy: np.ndarray, tt: np.ndarray, ss: np.ndarray, *, weights: np.ndarray | None = None
    ) -> float:
        return uplift_at_k(yy, tt, ss, k=0.1, weights=weights)

    ci_general = bootstrap_ci(uplift_at_10_custom, y, t, score, n_boot=120, seed=42, chunk_size=30)
    assert ci_general["ci_low"] <= 0.10 <= ci_general["ci_high"]
    assert abs(ci_fast["mean"] - ci_general["mean"]) < 0.015
    assert abs(ci_fast["std"] - ci_general["std"]) < 0.015


def test_evaluate_model_with_ci_consistency_and_validation() -> None:
    y, t, x0, _ = _make_planted_uplift_data(n=10_000, seed=21)
    score = x0
    res = evaluate_model_with_ci(
        y, t, score, n_points=100, k_values=(0.1, 0.2, 0.3), n_boot=100, seed=42
    )
    m = res["metrics"]
    assert m["qini_coefficient"]["estimate"] == pytest.approx(qini_coefficient(y, t, score))
    assert m["auuc"]["estimate"] == pytest.approx(auuc(y, t, score))
    assert m["uplift_at_10"]["estimate"] == pytest.approx(uplift_at_k(y, t, score, k=0.1))
    assert m["uplift_at_20"]["estimate"] == pytest.approx(uplift_at_k(y, t, score, k=0.2))
    assert m["uplift_at_30"]["estimate"] == pytest.approx(uplift_at_k(y, t, score, k=0.3))
    for key in ("qini_coefficient", "auuc", "uplift_at_10", "uplift_at_20", "uplift_at_30"):
        assert m[key]["ci_low"] <= m[key]["mean"] <= m[key]["ci_high"]

    with pytest.raises(ValueError, match="Length mismatch"):
        qini_coefficient(y[:-1], t, score)
    with pytest.raises(ValueError, match="binary"):
        qini_coefficient(y, np.full_like(t, 2), score)
    with pytest.raises(ValueError, match="k must lie"):
        uplift_at_k(y, t, score, k=1.5)


def test_paired_bootstrap_diff_shared_weights_and_validation() -> None:
    y, t, x0, _ = _make_planted_uplift_data(n=15_000, seed=11)
    rng = np.random.default_rng(123)
    oracle = np.where(x0 > 0.0, 1.0 + 0.01 * x0, 0.01 * x0)
    # Correlated weaker ranker (mix of oracle and noise) so paired comparison tightens CIs
    weaker = 0.5 * oracle + rng.normal(0.0, 0.5, size=len(y))
    twin = oracle.copy()

    res = paired_bootstrap_diff(
        y,
        t,
        {"weaker": weaker, "oracle": oracle, "twin": twin},
        reference="weaker",
        n_boot=120,
        seed=42,
    )
    assert res["reference"] == "weaker"
    assert res["reference_qini"] == pytest.approx(qini_coefficient(y, t, weaker))
    cmp_oracle = res["comparisons"]["oracle"]
    expected_diff = qini_coefficient(y, t, oracle) - qini_coefficient(y, t, weaker)
    assert cmp_oracle["estimate"] == pytest.approx(expected_diff)
    assert cmp_oracle["ci_low"] <= cmp_oracle["mean"] <= cmp_oracle["ci_high"]
    assert cmp_oracle["ci_low"] > 0.0
    assert cmp_oracle["share_gt_zero"] == pytest.approx(1.0)

    # Comparing twin against oracle must have zero variance when oracle is the reference
    res_twin = paired_bootstrap_diff(
        y, t, {"oracle": oracle, "twin": twin}, reference="oracle", n_boot=60, seed=42
    )
    cmp_twin = res_twin["comparisons"]["twin"]
    assert cmp_twin["estimate"] == pytest.approx(0.0)
    assert cmp_twin["std"] == pytest.approx(0.0)
    assert cmp_twin["ci_low"] == pytest.approx(0.0)
    assert cmp_twin["ci_high"] == pytest.approx(0.0)

    with pytest.raises(ValueError, match="reference"):
        paired_bootstrap_diff(y, t, {"oracle": oracle}, reference="missing")
    with pytest.raises(ValueError, match="length mismatch"):
        paired_bootstrap_diff(y, t, {"oracle": oracle, "bad": oracle[:-1]}, reference="oracle")
