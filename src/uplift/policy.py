"""Budget-constrained targeting policy simulation and ROI sensitivity analysis."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from uplift.evaluation import _sort_descending_tie_safe, _summarize_bootstrap


def _validate_policy_inputs(
    y_conversion: np.ndarray | Sequence[int],
    y_visit: np.ndarray | Sequence[int],
    t: np.ndarray | Sequence[int],
    score: np.ndarray | Sequence[float],
    budget_fractions: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[float]]:
    """Validate 1D binary outcomes, treatment, score, and sorted budget grid."""
    yc = np.asarray(y_conversion)
    yv = np.asarray(y_visit)
    t_arr = np.asarray(t)
    s_arr = np.asarray(score, dtype=np.float64)

    n = len(t_arr)
    if n == 0:
        raise ValueError("Input arrays must be non-empty.")
    if yc.shape != (n,) or yv.shape != (n,) or t_arr.ndim != 1 or s_arr.shape != (n,):
        raise ValueError(
            f"All arrays must be 1D of equal length; got yc={yc.shape}, yv={yv.shape}, "
            f"t={t_arr.shape}, score={s_arr.shape}."
        )
    if not np.all(np.isfinite(s_arr)):
        raise ValueError("score contains NaN or Inf values.")

    for name, arr in (("y_conversion", yc), ("y_visit", yv), ("t", t_arr)):
        if not np.all((arr == 0) | (arr == 1)):
            raise ValueError(f"{name} must contain only binary values 0 and 1.")

    t_i8 = t_arr.astype(np.int8, copy=False)
    if np.count_nonzero(t_i8) == 0 or np.count_nonzero(t_i8) == n:
        raise ValueError("Both treatment (t=1) and control (t=0) rows must be present.")

    budgets = sorted({float(k) for k in budget_fractions})
    if not budgets or any(not (0.0 < k <= 1.0) for k in budgets):
        raise ValueError(f"budget_fractions must be non-empty and in (0, 1], got {budgets}.")

    return (
        yc.astype(np.int8, copy=False),
        yv.astype(np.int8, copy=False),
        t_i8,
        s_arr,
        budgets,
    )


def _bin_counts_joint_binary(
    yc_sorted: np.ndarray,
    yv_sorted: np.ndarray,
    t_sorted: np.ndarray,
    cutoffs: np.ndarray,
) -> np.ndarray:
    """Count the 8 joint ``(t, y_visit, y_conversion)`` states per budget bin.

    State index: ``4 * t + 2 * y_visit + y_conversion`` in ``0..7``.
    """
    n = len(t_sorted)
    n_bins = len(cutoffs) - 1
    lengths = np.diff(cutoffs)
    bin_ids = np.repeat(np.arange(n_bins, dtype=np.int32), lengths)
    state = (
        4 * t_sorted.astype(np.int32) + 2 * yv_sorted.astype(np.int32) + yc_sorted.astype(np.int32)
    )
    combined = bin_ids * 8 + state
    if len(combined) != n:
        raise RuntimeError("Internal policy binning mismatch.")
    return np.bincount(combined, minlength=n_bins * 8).reshape(n_bins, 8)


def _extract_arm_totals(cum_counts: np.ndarray) -> tuple[np.ndarray, ...]:
    """Extract ``(nt, nc, yt_conv, yc_conv, yt_visit, yc_visit)`` from cumulative 8-state counts."""
    nt = cum_counts[..., 4] + cum_counts[..., 5] + cum_counts[..., 6] + cum_counts[..., 7]
    nc = cum_counts[..., 0] + cum_counts[..., 1] + cum_counts[..., 2] + cum_counts[..., 3]
    yt_conv = cum_counts[..., 5] + cum_counts[..., 7]
    yc_conv = cum_counts[..., 1] + cum_counts[..., 3]
    yt_visit = cum_counts[..., 6] + cum_counts[..., 7]
    yc_visit = cum_counts[..., 2] + cum_counts[..., 3]
    return nt, nc, yt_conv, yc_conv, yt_visit, yc_visit


def evaluate_policy_frontier(
    y_conversion: np.ndarray | Sequence[int],
    y_visit: np.ndarray | Sequence[int],
    t: np.ndarray | Sequence[int],
    score: np.ndarray | Sequence[float],
    *,
    policy_name: str,
    budget_fractions: Sequence[float],
    value_per_conversion: float = 50.0,
    cost_per_contact: float = 0.05,
    bootstrap_budgets: Sequence[float] = (0.10, 0.20, 0.30),
    n_boot: int = 200,
    ci_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate targeting policy across budget fractions with Poisson(1) bootstrap CIs."""
    if value_per_conversion < 0.0 or cost_per_contact < 0.0:
        raise ValueError("value_per_conversion and cost_per_contact must be non-negative.")

    yc, yv, t_arr, s_arr, budgets = _validate_policy_inputs(
        y_conversion, y_visit, t, score, budget_fractions
    )
    n = len(t_arr)
    order = _sort_descending_tie_safe(s_arr, seed=seed)
    yc_s = yc[order]
    yv_s = yv[order]
    t_s = t_arr[order]

    # Combine requested budgets and bootstrap budgets into one sorted cutoff list
    all_k = sorted({*budgets, *(float(b) for b in bootstrap_budgets)})
    cutoff_vals = [0]
    k_to_bin_idx: dict[float, int] = {}
    for k in all_k:
        m = max(1, min(n, int(round(k * n))))
        if m > cutoff_vals[-1]:
            cutoff_vals.append(m)
        k_to_bin_idx[k] = len(cutoff_vals) - 2  # 0-based index into cumulative bins

    cutoffs = np.array(cutoff_vals, dtype=np.int64)
    base_counts = _bin_counts_joint_binary(yc_s, yv_s, t_s, cutoffs)
    cum_base = np.cumsum(base_counts, axis=0, dtype=np.float64)

    nt_all, nc_all, ytc_all, ycc_all, ytv_all, ycv_all = _extract_arm_totals(cum_base)

    # Vectorized Poisson(1) bootstrap on the collapsed (n_bins, 8) matrix
    rng = np.random.default_rng(seed)
    boot_counts = rng.poisson(base_counts[None, :, :], size=(n_boot, len(cutoffs) - 1, 8))
    cum_boot = np.cumsum(boot_counts, axis=1, dtype=np.float64)
    nt_b, nc_b, ytc_b, ycc_b, ytv_b, ycv_b = _extract_arm_totals(cum_boot)

    boot_set = {round(float(b), 6) for b in bootstrap_budgets}
    frontier: list[dict[str, Any]] = []
    bootstrap_cis: dict[str, dict[str, Any]] = {}

    for k in budgets:
        idx = k_to_bin_idx[k]
        nt = float(nt_all[idx])
        nc = float(nc_all[idx])
        contacts = float(k * n)

        if nt > 0.0 and nc > 0.0:
            conv_rate_t = float(ytc_all[idx] / nt)
            conv_rate_c = float(ycc_all[idx] / nc)
            conv_uplift = conv_rate_t - conv_rate_c

            visit_rate_t = float(ytv_all[idx] / nt)
            visit_rate_c = float(ycv_all[idx] / nc)
            visit_uplift = visit_rate_t - visit_rate_c
        else:
            conv_uplift = float("nan")
            visit_uplift = float("nan")

        inc_conv = contacts * conv_uplift
        inc_visit = contacts * visit_uplift
        gross_value = float(value_per_conversion) * inc_conv
        total_cost = float(cost_per_contact) * contacts
        net_value = gross_value - total_cost
        roi_pct = (100.0 * net_value / total_cost) if total_cost > 0.0 else 0.0

        row_rec: dict[str, Any] = {
            "budget_fraction": float(k),
            "budget_pct": int(round(k * 100)),
            "contacts": contacts,
            "n_treated_targeted": int(round(nt)),
            "n_control_targeted": int(round(nc)),
            "conversion_uplift": float(conv_uplift),
            "visit_uplift": float(visit_uplift),
            "incremental_conversions": float(inc_conv),
            "incremental_visits": float(inc_visit),
            "gross_value": float(gross_value),
            "total_cost": float(total_cost),
            "net_value": float(net_value),
            "roi_pct": float(roi_pct),
        }

        if round(k, 6) in boot_set:
            valid = (nt_b[:, idx] > 0.0) & (nc_b[:, idx] > 0.0)
            nt_s = np.where(valid, nt_b[:, idx], 1.0)
            nc_s = np.where(valid, nc_b[:, idx], 1.0)
            mass_b = nt_b[:, idx] + nc_b[:, idx]

            cu_b = np.where(valid, ytc_b[:, idx] / nt_s - ycc_b[:, idx] / nc_s, np.nan)
            vu_b = np.where(valid, ytv_b[:, idx] / nt_s - ycv_b[:, idx] / nc_s, np.nan)
            ic_b = mass_b * cu_b
            iv_b = mass_b * vu_b
            nv_b = float(value_per_conversion) * ic_b - float(cost_per_contact) * mass_b

            ci_block = {
                "incremental_conversions": {
                    "estimate": float(inc_conv),
                    **_summarize_bootstrap(ic_b, ci_level=ci_level, n_boot=n_boot),
                },
                "incremental_visits": {
                    "estimate": float(inc_visit),
                    **_summarize_bootstrap(iv_b, ci_level=ci_level, n_boot=n_boot),
                },
                "net_value": {
                    "estimate": float(net_value),
                    **_summarize_bootstrap(nv_b, ci_level=ci_level, n_boot=n_boot),
                },
            }
            bootstrap_cis[str(int(round(k * 100)))] = ci_block

        frontier.append(row_rec)

    best_row = max(frontier, key=lambda r: r["net_value"])
    return {
        "policy": policy_name,
        "frontier": frontier,
        "bootstrap_cis_by_budget_pct": bootstrap_cis,
        "optimal_budget": {
            "budget_fraction": best_row["budget_fraction"],
            "budget_pct": best_row["budget_pct"],
            "net_value": best_row["net_value"],
            "roi_pct": best_row["roi_pct"],
            "incremental_conversions": best_row["incremental_conversions"],
            "incremental_visits": best_row["incremental_visits"],
            "zero_budget_dominates": bool(best_row["net_value"] <= 0.0),
        },
    }


def simulate_policies_with_sensitivity(
    y_conversion: np.ndarray | Sequence[int],
    y_visit: np.ndarray | Sequence[int],
    t: np.ndarray | Sequence[int],
    policy_scores: Mapping[str, np.ndarray | Sequence[float]],
    *,
    best_cate_policy: str,
    budget_fractions: Sequence[float],
    value_per_conversion: float = 50.0,
    cost_per_contact: float = 0.05,
    value_cost_ratio_grid: Sequence[float] = (200.0, 500.0, 1000.0, 2000.0, 5000.0),
    bootstrap_budgets: Sequence[float] = (0.10, 0.20, 0.30),
    n_boot: int = 200,
    ci_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Run policy simulation across all models, ROI uplift vs propensity, and sensitivity grid."""
    if best_cate_policy not in policy_scores:
        raise ValueError(f"best_cate_policy {best_cate_policy!r} not found in policy_scores.")
    if "propensity" not in policy_scores:
        raise ValueError("policy_scores must include 'propensity' for ROI comparison.")

    policies_out: dict[str, Any] = {}
    for name, scores in policy_scores.items():
        policies_out[name] = evaluate_policy_frontier(
            y_conversion,
            y_visit,
            t,
            scores,
            policy_name=name,
            budget_fractions=budget_fractions,
            value_per_conversion=value_per_conversion,
            cost_per_contact=cost_per_contact,
            bootstrap_budgets=bootstrap_budgets,
            n_boot=n_boot,
            ci_level=ci_level,
            seed=seed,
        )

    # Compute per-budget ROI uplift of best_cate_policy (and best CATE at each budget) vs propensity
    cate_frontier = policies_out[best_cate_policy]["frontier"]
    prop_frontier = policies_out["propensity"]["frontier"]
    roi_uplift_by_budget: list[dict[str, Any]] = []
    for c_row, p_row in zip(cate_frontier, prop_frontier, strict=True):
        delta_net = float(c_row["net_value"] - p_row["net_value"])
        delta_conv = float(c_row["incremental_conversions"] - p_row["incremental_conversions"])
        delta_visit = float(c_row["incremental_visits"] - p_row["incremental_visits"])
        delta_roi_pp = float(c_row["roi_pct"] - p_row["roi_pct"])
        rel_net = (
            float(100.0 * delta_net / abs(p_row["net_value"]))
            if abs(p_row["net_value"]) > 1e-9
            else None
        )
        roi_uplift_by_budget.append(
            {
                "budget_fraction": c_row["budget_fraction"],
                "budget_pct": c_row["budget_pct"],
                "best_cate_policy": best_cate_policy,
                "best_cate_net_value": c_row["net_value"],
                "propensity_net_value": p_row["net_value"],
                "delta_net_value": delta_net,
                "relative_net_value_uplift_pct": rel_net,
                "best_cate_roi_pct": c_row["roi_pct"],
                "propensity_roi_pct": p_row["roi_pct"],
                "delta_roi_percentage_points": delta_roi_pp,
                "delta_incremental_conversions": delta_conv,
                "delta_incremental_visits": delta_visit,
            }
        )

    # Sensitivity grid over value / cost ratio (holding cost_per_contact fixed)
    sensitivity_grid: list[dict[str, Any]] = []
    for ratio in value_cost_ratio_grid:
        ratio_f = float(ratio)
        val_conv = ratio_f * float(cost_per_contact)
        by_policy: dict[str, Any] = {}
        for name, p_res in policies_out.items():
            re_eval = []
            for r in p_res["frontier"]:
                gv = val_conv * r["incremental_conversions"]
                nv = gv - r["total_cost"]
                roi = (100.0 * nv / r["total_cost"]) if r["total_cost"] > 0.0 else 0.0
                re_eval.append(
                    {
                        "budget_fraction": r["budget_fraction"],
                        "budget_pct": r["budget_pct"],
                        "net_value": float(nv),
                        "roi_pct": float(roi),
                        "incremental_conversions": r["incremental_conversions"],
                    }
                )
            opt = max(re_eval, key=lambda x: x["net_value"])
            by_policy[name] = {
                "optimal_budget_fraction": opt["budget_fraction"],
                "optimal_budget_pct": opt["budget_pct"],
                "peak_net_value": opt["net_value"],
                "peak_roi_pct": opt["roi_pct"],
                "incremental_conversions_at_opt": opt["incremental_conversions"],
                "zero_budget_dominates": bool(opt["net_value"] <= 0.0),
            }

        sensitivity_grid.append(
            {
                "value_cost_ratio": ratio_f,
                "value_per_conversion": val_conv,
                "cost_per_contact": float(cost_per_contact),
                "by_policy": by_policy,
                "peak_net_value_diff_cate_minus_propensity": float(
                    by_policy[best_cate_policy]["peak_net_value"]
                    - by_policy["propensity"]["peak_net_value"]
                ),
            }
        )

    return {
        "assumptions": {
            "value_per_conversion": float(value_per_conversion),
            "cost_per_contact": float(cost_per_contact),
            "value_cost_ratio": float(value_per_conversion / cost_per_contact)
            if cost_per_contact > 0.0
            else None,
            "note": (
                "Monetary parameters are explicit modeling assumptions (not observed in Criteo): "
                "value_per_conversion represents unit contribution margin/LTV per conversion, and "
                "cost_per_contact represents per-user targeting cost."
            ),
        },
        "best_cate_policy": best_cate_policy,
        "policies": policies_out,
        "roi_uplift_best_cate_vs_propensity": roi_uplift_by_budget,
        "sensitivity_grid": sensitivity_grid,
    }
