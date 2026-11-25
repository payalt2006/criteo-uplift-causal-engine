"""Fast smoke tests for DoWhy causal identification, estimation, and refutation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from uplift.causal import run_dowhy_analysis


def test_dowhy_recovers_planted_ate_and_passes_placebo() -> None:
    rng = np.random.default_rng(42)
    n = 3_000
    f0 = rng.normal(size=n)
    f1 = rng.normal(size=n)
    t = rng.binomial(1, 0.7, size=n)
    prob = np.clip(0.05 + 0.02 * f0 + 0.01 * f1 + 0.12 * t, 0.0, 1.0)
    y = rng.binomial(1, prob)
    df = pd.DataFrame({"f0": f0, "f1": f1, "treatment": t, "visit": y})

    res = run_dowhy_analysis(
        df,
        treatment="treatment",
        outcome="visit",
        common_causes=["f0", "f1"],
        num_simulations=10,
        subset_fraction=0.8,
        seed=42,
    )

    lr_ate = res["estimates"]["backdoor.linear_regression"]["ate_estimate"]
    psw_ate = res["estimates"]["backdoor.propensity_score_weighting"]["ate_estimate"]
    assert lr_ate == pytest.approx(0.12, abs=0.04)
    assert psw_ate == pytest.approx(0.12, abs=0.05)

    placebo = res["refutations"]["placebo_treatment_refuter"]
    rcc = res["refutations"]["random_common_cause"]
    subset = res["refutations"]["data_subset_refuter"]
    assert abs(placebo["new_effect"]) < 0.03
    assert placebo["passed"] is True
    assert rcc["passed"] is True
    assert subset["passed"] is True

    # Leakage guard
    df["exposure"] = np.zeros(n)
    with pytest.raises(ValueError, match="exposure"):
        run_dowhy_analysis(df, common_causes=["f0", "exposure"])
