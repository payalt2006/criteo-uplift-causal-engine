"""Unit tests for plotting helpers using synthetic JSON fixtures."""

from __future__ import annotations

import json
from pathlib import Path

from uplift.plots import generate_all_figures


def _fake_model_entry(qini: float, auuc_val: float) -> dict[str, object]:
    fractions = [0.0, 0.5, 1.0]
    return {
        "oof_metrics": {
            "qini_coefficient": {
                "estimate": qini,
                "ci_low": qini - 0.01,
                "ci_high": qini + 0.01,
            },
            "auuc": {
                "estimate": auuc_val,
                "ci_low": auuc_val - 0.01,
                "ci_high": auuc_val + 0.01,
            },
            "uplift_at_10": {"estimate": 0.05, "ci_low": 0.04, "ci_high": 0.06},
            "uplift_at_20": {"estimate": 0.03, "ci_low": 0.025, "ci_high": 0.035},
            "uplift_at_30": {"estimate": 0.02, "ci_low": 0.015, "ci_high": 0.025},
        },
        "curves": {
            "fractions": fractions,
            "qini_gain": [0.0, 60.0 + qini * 100.0, 100.0],
            "qini_random": [0.0, 50.0, 100.0],
            "uplift_gain": [0.0, 60.0 + auuc_val * 100.0, 100.0],
            "uplift_random": [0.0, 50.0, 100.0],
        },
    }


def test_generate_all_figures_from_synthetic_jsons(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    figures_dir = tmp_path / "figures"
    results_dir.mkdir(parents=True)

    visit_payload = {
        "run_metadata": {"outcome": "visit", "row_count": 1000, "ate": 0.01},
        "models": {
            "random": _fake_model_entry(0.0, 0.0),
            "propensity": _fake_model_entry(0.08, 0.08),
            "s_learner": _fake_model_entry(0.09, 0.09),
        },
    }
    (results_dir / "model_comparison_visit.json").write_text(
        json.dumps(visit_payload), encoding="utf-8"
    )

    validity_payload = {
        "smd": {
            "threshold": 0.1,
            "max_abs_smd": 0.04,
            "per_feature": {
                "f0": {"smd": -0.04},
                "f1": {"smd": 0.02},
            },
        }
    }
    (results_dir / "validity_checks.json").write_text(
        json.dumps(validity_payload), encoding="utf-8"
    )

    cuped_payload = {
        "simulation": {
            "alpha": 0.05,
            "n_reps": 50,
            "by_sample_size": {
                "5000": {
                    "aa_test": {
                        e: {"aa_false_positive_rate": 0.04}
                        for e in ("diff_in_means", "linear_cuped", "lin_regression", "gbdt_cuped")
                    },
                    "ab_test": {
                        "diff_in_means": {"variance_reduction_pct": 0.0},
                        "linear_cuped": {"variance_reduction_pct": 15.0},
                        "lin_regression": {"variance_reduction_pct": 20.0},
                        "gbdt_cuped": {"variance_reduction_pct": 28.0},
                    },
                }
            },
        }
    }
    (results_dir / "cuped_study.json").write_text(json.dumps(cuped_payload), encoding="utf-8")

    dowhy_payload = {
        "row_count": 1000,
        "run_metadata": {"num_simulations": 10},
        "diff_in_means_ate": 0.010,
        "estimates": {
            "backdoor.linear_regression": {"ate_estimate": 0.007},
            "backdoor.propensity_score_weighting": {"ate_estimate": 0.008},
        },
        "refutations": {
            "placebo_treatment_refuter": {"new_effect": 0.0001, "p_value": 0.5, "passed": True},
            "random_common_cause": {"new_effect": 0.007, "p_value": 0.4, "passed": True},
            "data_subset_refuter": {"new_effect": 0.0071, "p_value": 0.4, "passed": True},
        },
    }
    (results_dir / "dowhy_refutation.json").write_text(json.dumps(dowhy_payload), encoding="utf-8")

    policy_payload = {
        "by_score_source": {
            "visit": {
                "assumptions": {"value_per_conversion": 50.0, "cost_per_contact": 0.05},
                "policies": {
                    "random": {
                        "optimal_budget": {"budget_pct": 100, "net_value": 1000.0},
                        "frontier": [
                            {"budget_pct": 10, "net_value": 100.0, "incremental_conversions": 20.0},
                            {
                                "budget_pct": 100,
                                "net_value": 1000.0,
                                "incremental_conversions": 200.0,
                            },
                        ],
                    },
                    "s_learner": {
                        "optimal_budget": {"budget_pct": 10, "net_value": 5000.0},
                        "frontier": [
                            {
                                "budget_pct": 10,
                                "net_value": 5000.0,
                                "incremental_conversions": 150.0,
                            },
                            {
                                "budget_pct": 100,
                                "net_value": 1000.0,
                                "incremental_conversions": 200.0,
                            },
                        ],
                    },
                },
            }
        }
    }
    (results_dir / "policy_simulation.json").write_text(
        json.dumps(policy_payload), encoding="utf-8"
    )

    out_paths = generate_all_figures(results_dir, figures_dir, dpi=72)
    assert len(out_paths) == 7
    for p in out_paths:
        assert p.exists()
        assert p.stat().st_size > 1000
