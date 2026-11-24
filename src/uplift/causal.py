"""DoWhy causal identification, backdoor estimation, and refutation checks."""

from __future__ import annotations

import time
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from uplift.data import FEATURES, PRIMARY_OUTCOME, TREATMENT, validate_feature_columns


def _import_causal_model() -> Any:
    """Import ``dowhy.CausalModel`` while filtering third-party regex SyntaxWarnings."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=SyntaxWarning, module=r"dowhy(\..*)?")
        from dowhy import CausalModel

    return CausalModel


def _verdict_for_refuter(
    method_name: str,
    estimated_effect: float,
    new_effect: float,
    p_value: float | None,
    alpha: float,
) -> tuple[bool, str]:
    """Build an honest pass/fail flag and plain-English verdict from refutation outputs."""
    abs_est = abs(estimated_effect)
    diff = abs(new_effect - estimated_effect)
    rel_diff_pct = (100.0 * diff / abs_est) if abs_est > 1e-12 else 0.0
    p_str = f"{p_value:.4f}" if p_value is not None and np.isfinite(p_value) else "N/A"

    if method_name == "placebo_treatment_refuter":
        ratio_to_est = (abs(new_effect) / abs_est) if abs_est > 1e-12 else abs(new_effect)
        collapsed = ratio_to_est < 0.15
        passed = collapsed
        verdict = (
            f"PASS: Under placebo (permuted) treatment, estimated effect collapsed from "
            f"{estimated_effect:.6f} to {new_effect:.6f} ({100.0 * ratio_to_est:.2f}% of "
            f"original magnitude; refuter p={p_str}), confirming no spurious signal."
            if passed
            else f"WARN/FAIL: Under placebo treatment, effect remained {new_effect:.6f} vs "
            f"original {estimated_effect:.6f} ({100.0 * ratio_to_est:.2f}%; p={p_str})."
        )
        return passed, verdict

    if method_name == "random_common_cause":
        stable = rel_diff_pct < 5.0
        sig_ok = True if (p_value is None or not np.isfinite(p_value)) else (p_value >= alpha)
        passed = stable and sig_ok
        verdict = (
            f"PASS: Adding a random unobserved confounder left the estimate virtually unchanged "
            f"({estimated_effect:.6f} -> {new_effect:.6f}, {rel_diff_pct:.3f}% shift, p={p_str})."
            if passed
            else f"WARN/FAIL: Estimate shifted by {rel_diff_pct:.3f}% ({estimated_effect:.6f} -> "
            f"{new_effect:.6f}, p={p_str}) after adding a random common cause."
        )
        return passed, verdict

    if method_name == "data_subset_refuter":
        stable = rel_diff_pct < 15.0
        sig_ok = True if (p_value is None or not np.isfinite(p_value)) else (p_value >= alpha)
        passed = stable and sig_ok
        verdict = (
            f"PASS: Re-estimating across random data subsets remained consistent with the full "
            f"sample ({estimated_effect:.6f} -> {new_effect:.6f}, {rel_diff_pct:.3f}% shift, "
            f"p={p_str})."
            if passed
            else f"WARN/FAIL: Subset re-estimation shifted by {rel_diff_pct:.3f}% "
            f"({estimated_effect:.6f} -> {new_effect:.6f}, p={p_str})."
        )
        return passed, verdict

    return True, f"Refuter {method_name} produced new_effect={new_effect:.6f} (p={p_str})."


def run_dowhy_analysis(
    df: pd.DataFrame,
    *,
    treatment: str = TREATMENT,
    outcome: str = PRIMARY_OUTCOME,
    common_causes: Sequence[str] | None = None,
    num_simulations: int = 30,
    subset_fraction: float = 0.8,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Identify, estimate (linear regression + propensity weighting), and refute causal ATE."""
    cause_list = list(common_causes) if common_causes is not None else FEATURES
    causes = validate_feature_columns(cause_list)
    required = [treatment, outcome, *causes]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Input DataFrame is missing required columns: {missing}")
    if num_simulations < 2:
        raise ValueError(f"num_simulations must be >= 2, got {num_simulations}.")

    work_df = df[required].copy()
    # DoWhy expects float64/int64 numeric types without nullable arrow extensions
    for col in causes:
        work_df[col] = work_df[col].astype(np.float64)
    work_df[treatment] = work_df[treatment].astype(np.int64)
    work_df[outcome] = work_df[outcome].astype(np.float64)

    CausalModel = _import_causal_model()

    t0 = time.perf_counter()
    model = CausalModel(
        data=work_df,
        treatment=treatment,
        outcome=outcome,
        common_causes=causes,
    )
    identified_estimand = model.identify_effect(proceed_when_unidentifiable=True)
    identify_time = time.perf_counter() - t0

    # Simple unadjusted difference-in-means benchmark on the same sample
    t_mask = work_df[treatment].to_numpy() == 1
    y_vals = work_df[outcome].to_numpy()
    diff_in_means_ate = float(np.mean(y_vals[t_mask]) - np.mean(y_vals[~t_mask]))

    # Estimate with backdoor.linear_regression and backdoor.propensity_score_weighting
    estimators_out: dict[str, Any] = {}
    estimates_obj: dict[str, Any] = {}
    for method_name in ("backdoor.linear_regression", "backdoor.propensity_score_weighting"):
        est_t0 = time.perf_counter()
        est = model.estimate_effect(identified_estimand, method_name=method_name)
        est_dt = time.perf_counter() - est_t0
        estimates_obj[method_name] = est
        estimators_out[method_name] = {
            "method_name": method_name,
            "ate_estimate": float(est.value),
            "runtime_s": round(est_dt, 4),
        }

    # Refutations on the primary backdoor.linear_regression estimate
    primary_method = "backdoor.linear_regression"
    primary_est = estimates_obj[primary_method]
    refuter_specs: list[tuple[str, dict[str, Any]]] = [
        (
            "placebo_treatment_refuter",
            {
                "placebo_type": "permute",
                "num_simulations": int(num_simulations),
                "random_state": np.random.RandomState(seed + 1),
            },
        ),
        (
            "random_common_cause",
            {
                "num_simulations": int(num_simulations),
                "random_state": np.random.RandomState(seed + 2),
            },
        ),
        (
            "data_subset_refuter",
            {
                "subset_fraction": float(subset_fraction),
                "num_simulations": int(num_simulations),
                "random_state": np.random.RandomState(seed + 3),
            },
        ),
    ]

    refutations_out: dict[str, Any] = {}
    for ref_name, kwargs in refuter_specs:
        r_t0 = time.perf_counter()
        ref_res = model.refute_estimate(
            identified_estimand,
            primary_est,
            method_name=ref_name,
            **kwargs,
        )
        r_dt = time.perf_counter() - r_t0

        sig_res = getattr(ref_res, "refutation_result", None) or {}
        raw_p = sig_res.get("p_value")
        p_val = float(raw_p) if raw_p is not None and np.isfinite(float(raw_p)) else None
        is_sig = sig_res.get("is_statistically_significant")
        is_sig_bool = bool(is_sig) if is_sig is not None else None

        est_val = float(ref_res.estimated_effect)
        new_val = float(ref_res.new_effect)
        passed, verdict = _verdict_for_refuter(ref_name, est_val, new_val, p_val, alpha)

        refutations_out[ref_name] = {
            "refuter": ref_name,
            "target_estimator": primary_method,
            "estimated_effect": est_val,
            "new_effect": new_val,
            "abs_change": abs(new_val - est_val),
            "rel_change_pct": (100.0 * abs(new_val - est_val) / abs(est_val))
            if abs(est_val) > 1e-12
            else 0.0,
            "p_value": p_val,
            "is_statistically_significant": is_sig_bool,
            "num_simulations": int(num_simulations),
            "passed": passed,
            "verdict": verdict,
            "runtime_s": round(r_dt, 4),
        }

    return {
        "row_count": int(len(work_df)),
        "treatment": treatment,
        "outcome": outcome,
        "common_causes": causes,
        "diff_in_means_ate": diff_in_means_ate,
        "identification": {
            "estimand_type": str(
                getattr(identified_estimand, "estimand_type", "nonparametric-ate")
            ),
            "backdoor_variables": list(identified_estimand.get_backdoor_variables()),
            "runtime_s": round(identify_time, 4),
        },
        "estimates": estimators_out,
        "refutations": refutations_out,
    }
