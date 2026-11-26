"""Fast unit tests on synthetic data for budget-constrained policy simulation."""

from __future__ import annotations

import numpy as np
import pytest

from uplift.policy import evaluate_policy_frontier, simulate_policies_with_sensitivity


def _make_policy_synthetic_data(
    n: int = 12_000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create synthetic data where persuadables (x0 > 0) have positive CATE and lower baseline."""
    rng = np.random.default_rng(seed)
    x0 = rng.normal(0.0, 1.0, size=n)
    t = rng.binomial(1, 0.5, size=n).astype(np.int8)

    # Sure-things (x0 <= 0) have high baseline conversion (0.12) and zero uplift.
    # Persuadables (x0 > 0) have low baseline conversion (0.02) and +0.10 conversion uplift.
    persuadable = x0 > 0.0
    p_conv = np.where(persuadable, 0.02 + 0.10 * t, 0.12)
    p_visit = np.clip(p_conv * 3.0 + 0.03 + np.where(persuadable, 0.15 * t, 0.0), 0.0, 1.0)

    y_conv = rng.binomial(1, p_conv, size=n).astype(np.int8)
    y_visit = np.maximum(y_conv, rng.binomial(1, p_visit, size=n).astype(np.int8))

    oracle_score = np.where(persuadable, 1.0 + 0.01 * x0, 0.0 + 0.01 * x0)
    propensity_score = np.where(persuadable, 0.02, 0.12) + rng.normal(0.0, 0.005, size=n)
    random_score = rng.uniform(0.0, 1.0, size=n)
    return y_conv, y_visit, t, oracle_score, propensity_score, random_score


def test_oracle_policy_beats_random_and_propensity() -> None:
    y_conv, y_visit, t, oracle, propensity, random_score = _make_policy_synthetic_data()
    budgets = [0.1, 0.2, 0.3, 0.5, 1.0]

    res = simulate_policies_with_sensitivity(
        y_conv,
        y_visit,
        t,
        {
            "random": random_score,
            "propensity": propensity,
            "s_learner": oracle,
        },
        best_cate_policy="s_learner",
        budget_fractions=budgets,
        value_per_conversion=50.0,
        cost_per_contact=1.0,
        value_cost_ratio_grid=(20.0, 50.0, 100.0),
        bootstrap_budgets=(0.1, 0.2, 0.3),
        n_boot=80,
        seed=42,
    )

    oracle_front = {r["budget_pct"]: r for r in res["policies"]["s_learner"]["frontier"]}
    prop_front = {r["budget_pct"]: r for r in res["policies"]["propensity"]["frontier"]}
    rand_front = {r["budget_pct"]: r for r in res["policies"]["random"]["frontier"]}

    # At 20% and 30% budgets, oracle targets persuadables (+0.10 uplift) while random gets ~0.05
    # and propensity targets sure-things (~0.00 uplift).
    for pct in (10, 20, 30):
        inc_o = oracle_front[pct]["incremental_conversions"]
        inc_r = rand_front[pct]["incremental_conversions"]
        inc_p = prop_front[pct]["incremental_conversions"]
        assert inc_o > inc_r
        assert inc_o > inc_p
        assert oracle_front[pct]["net_value"] > rand_front[pct]["net_value"]
        assert oracle_front[pct]["net_value"] > prop_front[pct]["net_value"]

    # Optimal budget for oracle should be selective (<= 50%) since only 50% are persuadable
    assert res["policies"]["s_learner"]["optimal_budget"]["budget_pct"] <= 50
    assert (
        res["policies"]["s_learner"]["optimal_budget"]["net_value"]
        > (res["policies"]["propensity"]["optimal_budget"]["net_value"])
    )

    # Bootstrap CIs must exist at 10/20/30% and bracket point estimates
    cis = res["policies"]["s_learner"]["bootstrap_cis_by_budget_pct"]
    for pct_str in ("10", "20", "30"):
        ci_nv = cis[pct_str]["net_value"]
        assert ci_nv["ci_low"] <= ci_nv["estimate"] <= ci_nv["ci_high"]


def test_policy_validation_errors() -> None:
    y = np.array([0, 1, 0, 1], dtype=np.int8)
    t = np.array([0, 1, 0, 1], dtype=np.int8)
    s = np.array([0.1, 0.4, 0.2, 0.8])
    with pytest.raises(ValueError, match="budget_fractions"):
        evaluate_policy_frontier(y, y, t, s, policy_name="x", budget_fractions=[0.0, 1.5])
