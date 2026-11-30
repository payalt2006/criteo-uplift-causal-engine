"""Publication-quality matplotlib visualizations generated solely from JSON results."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "random": "Random",
    "propensity": "Propensity",
    "s_learner": "S-Learner",
    "t_learner": "T-Learner",
    "x_learner": "X-Learner",
    "causal_forest": "CausalForestDML",
}

MODEL_COLORS: dict[str, str] = {
    "random": "#6c757d",
    "propensity": "#e67e22",
    "s_learner": "#1f77b4",
    "t_learner": "#9467bd",
    "x_learner": "#2ca02c",
    "causal_forest": "#d62728",
}

MODEL_LINESTYLES: dict[str, str] = {
    "random": ":",
    "propensity": "--",
    "s_learner": "-",
    "t_learner": "-.",
    "x_learner": "-",
    "causal_forest": "-",
}

ESTIMATOR_DISPLAY_NAMES: dict[str, str] = {
    "diff_in_means": "Diff-in-Means",
    "linear_cuped": "Linear CUPED",
    "lin_regression": "Lin (2013)",
    "gbdt_cuped": "GBDT-CUPED",
}

ESTIMATOR_COLORS: dict[str, str] = {
    "diff_in_means": "#6c757d",
    "linear_cuped": "#1f77b4",
    "lin_regression": "#ff7f0e",
    "gbdt_cuped": "#2ca02c",
}


def _apply_clean_style(ax: plt.Axes) -> None:
    """Apply clean, minimal report styling to a matplotlib Axes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35)
    ax.tick_params(labelsize=9)


def _save_figure(fig: plt.Figure, out_path: Path, dpi: int = 150) -> Path:
    """Save figure to ``out_path`` at ``dpi`` and close it."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _extract_model_metrics(model_entry: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the metrics dict whether stored under ``oof_metrics`` or ``metrics``."""
    if "oof_metrics" in model_entry:
        return model_entry["oof_metrics"]
    if "metrics" in model_entry:
        return model_entry["metrics"]
    raise KeyError("Model entry lacks both 'oof_metrics' and 'metrics'.")


def plot_qini_uplift_curves(
    comparison_data: Mapping[str, Any],
    out_path: Path,
    *,
    title_prefix: str = "",
    dpi: int = 150,
) -> Path:
    """Plot cumulative Qini and Uplift curves per model alongside the random baseline."""
    models = comparison_data["models"]
    meta = comparison_data.get("run_metadata", {})
    outcome = str(meta.get("outcome", "outcome"))
    row_count = meta.get("row_count", meta.get("holdout_rows"))
    n_str = f"N={int(row_count):,}" if row_count is not None else ""

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), constrained_layout=True)

    first_model = next(iter(models.values()))
    frac_ref = np.asarray(first_model["curves"]["fractions"], dtype=np.float64) * 100.0
    q_rand_ref = np.asarray(first_model["curves"]["qini_random"], dtype=np.float64)
    u_rand_ref = np.asarray(first_model["curves"]["uplift_random"], dtype=np.float64)

    axes[0].plot(
        frac_ref,
        q_rand_ref,
        color="#222222",
        linestyle="--",
        linewidth=1.5,
        label="Random Baseline (0.000)",
        zorder=2,
    )
    axes[1].plot(
        frac_ref,
        u_rand_ref,
        color="#222222",
        linestyle="--",
        linewidth=1.5,
        label="Random Baseline (0.000)",
        zorder=2,
    )

    for model_key, entry in models.items():
        curves = entry["curves"]
        metrics = _extract_model_metrics(entry)
        qini_val = float(metrics["qini_coefficient"]["estimate"])
        auuc_val = float(metrics["auuc"]["estimate"])
        frac = np.asarray(curves["fractions"], dtype=np.float64) * 100.0
        q_gain = np.asarray(curves["qini_gain"], dtype=np.float64)
        u_gain = np.asarray(curves["uplift_gain"], dtype=np.float64)

        label_base = MODEL_DISPLAY_NAMES.get(model_key, model_key)
        color = MODEL_COLORS.get(model_key, "#333333")
        ls = MODEL_LINESTYLES.get(model_key, "-")
        lw = 1.4 if model_key == "random" else 2.0
        alpha = 0.75 if model_key == "random" else 0.95

        axes[0].plot(
            frac,
            q_gain,
            color=color,
            linestyle=ls,
            linewidth=lw,
            alpha=alpha,
            label=f"{label_base} (Qini={qini_val:+.4f})",
        )
        axes[1].plot(
            frac,
            u_gain,
            color=color,
            linestyle=ls,
            linewidth=lw,
            alpha=alpha,
            label=f"{label_base} (AUUC={auuc_val:+.4f})",
        )

    axes[0].set_title("Cumulative Qini Curve", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Targeted Population (%)", fontsize=10)
    axes[0].set_ylabel("Incremental Outcomes: $Y_t - Y_c (N_t / N_c)$", fontsize=10)
    axes[0].legend(loc="lower right", fontsize=8.5, frameon=True, framealpha=0.9)
    _apply_clean_style(axes[0])

    axes[1].set_title("Cumulative Uplift Curve", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Targeted Population (%)", fontsize=10)
    axes[1].set_ylabel("Incremental Outcomes: $(Y_t/N_t - Y_c/N_c) \\cdot N$", fontsize=10)
    axes[1].legend(loc="lower right", fontsize=8.5, frameon=True, framealpha=0.9)
    _apply_clean_style(axes[1])

    prefix = f"{title_prefix} — " if title_prefix else ""
    subtitle = f" ({n_str})" if n_str else ""
    fig.suptitle(
        f"{prefix}Qini & Uplift Curves for '{outcome}'{subtitle}",
        fontsize=13,
        fontweight="bold",
    )
    return _save_figure(fig, out_path, dpi=dpi)


def plot_causal_forest_holdout(
    cf_data: Mapping[str, Any],
    out_path: Path,
    *,
    dpi: int = 150,
) -> Path:
    """Plot 2M holdout Qini curves (including CausalForestDML) and ATE comparison."""
    models = cf_data["models"]
    meta = cf_data.get("run_metadata", {})
    ate_cmp = cf_data["ate_comparison"]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), constrained_layout=True)

    first_model = next(iter(models.values()))
    frac_ref = np.asarray(first_model["curves"]["fractions"], dtype=np.float64) * 100.0
    q_rand_ref = np.asarray(first_model["curves"]["qini_random"], dtype=np.float64)
    axes[0].plot(
        frac_ref,
        q_rand_ref,
        color="#222222",
        linestyle="--",
        linewidth=1.5,
        label="Random Baseline (0.0000)",
    )

    for model_key, entry in models.items():
        curves = entry["curves"]
        metrics = _extract_model_metrics(entry)
        qini_val = float(metrics["qini_coefficient"]["estimate"])
        frac = np.asarray(curves["fractions"], dtype=np.float64) * 100.0
        q_gain = np.asarray(curves["qini_gain"], dtype=np.float64)
        axes[0].plot(
            frac,
            q_gain,
            color=MODEL_COLORS.get(model_key, "#333333"),
            linestyle=MODEL_LINESTYLES.get(model_key, "-"),
            linewidth=1.4 if model_key == "random" else 2.0,
            label=f"{MODEL_DISPLAY_NAMES.get(model_key, model_key)} ({qini_val:+.4f})",
        )

    axes[0].set_title(
        "2M Holdout Qini Curves (incl. CausalForestDML)", fontsize=11, fontweight="bold"
    )
    axes[0].set_xlabel("Targeted Population (%)", fontsize=10)
    axes[0].set_ylabel("Incremental Visits: $Y_t - Y_c (N_t / N_c)$", fontsize=10)
    axes[0].legend(loc="lower right", fontsize=8.5, frameon=True, framealpha=0.9)
    _apply_clean_style(axes[0])

    # Panel B: ATE inference comparison
    cf_inf = ate_cmp["causal_forest_ate_inference"]
    dm_inf = ate_cmp["holdout_diff_in_means"]
    labels = ["Unadjusted\nDiff-in-Means", "CausalForestDML\n(BLB Orthogonalized)"]
    ates = [float(dm_inf["ate"]), float(cf_inf["ate"])]
    err_low = [ates[0] - float(dm_inf["ci_low"]), ates[1] - float(cf_inf["ci_low"])]
    err_high = [float(dm_inf["ci_high"]) - ates[0], float(cf_inf["ci_high"]) - ates[1]]
    y_pos = np.arange(len(labels))

    axes[1].axvline(0.0, color="#666666", linestyle="--", linewidth=1.1)
    axes[1].errorbar(
        ates,
        y_pos,
        xerr=[err_low, err_high],
        fmt="o",
        color="#1f77b4",
        ecolor="#1f77b4",
        elinewidth=2.2,
        capsize=6,
        markersize=8,
    )
    for idx, (val, lo, hi) in enumerate(
        zip(
            ates,
            [dm_inf["ci_low"], cf_inf["ci_low"]],
            [dm_inf["ci_high"], cf_inf["ci_high"]],
            strict=True,
        )
    ):
        axes[1].text(
            val,
            idx + 0.16,
            f"{val:.5f} [{lo:.5f}, {hi:.5f}]",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(labels, fontsize=9.5)
    axes[1].set_ylim(-0.6, 1.7)
    axes[1].set_xlabel("Estimated Visit ATE (95% CI)", fontsize=10)
    axes[1].set_title(
        "Holdout ATE: Raw vs Orthogonalized DML Estimate", fontsize=11, fontweight="bold"
    )
    _apply_clean_style(axes[1])

    train_n = int(meta.get("train_rows", 0))
    hold_n = int(meta.get("holdout_rows", 0))
    fig.suptitle(
        f"CausalForestDML Holdout Evaluation "
        f"(Train={train_n:,}, Holdout={hold_n:,}, Outcome='visit')",
        fontsize=13,
        fontweight="bold",
    )
    return _save_figure(fig, out_path, dpi=dpi)


def plot_qini_bar_with_ci(
    datasets: Sequence[tuple[str, Mapping[str, Any]]],
    out_path: Path,
    *,
    dpi: int = 150,
) -> Path:
    """Plot horizontal bar charts of Qini coefficients with 95% bootstrap CI error bars."""
    if not datasets:
        raise ValueError("datasets must be non-empty.")

    n_panels = len(datasets)
    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=(5.5 * n_panels, 4.8),
        constrained_layout=True,
        squeeze=False,
    )

    for ax, (panel_title, data) in zip(axes[0], datasets, strict=True):
        models = data["models"]
        keys = list(models.keys())
        ests = []
        lows = []
        highs = []
        for k in keys:
            q = _extract_model_metrics(models[k])["qini_coefficient"]
            est = float(q["estimate"])
            ests.append(est)
            lows.append(max(0.0, est - float(q["ci_low"])))
            highs.append(max(0.0, float(q["ci_high"]) - est))

        y_pos = np.arange(len(keys))
        colors = [MODEL_COLORS.get(k, "#333333") for k in keys]
        labels = [MODEL_DISPLAY_NAMES.get(k, k) for k in keys]

        ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.1)
        bars = ax.barh(
            y_pos,
            ests,
            xerr=[lows, highs],
            color=colors,
            alpha=0.88,
            edgecolor="#222222",
            linewidth=0.6,
            capsize=4,
            error_kw={"elinewidth": 1.4, "ecolor": "#222222"},
        )
        max_x = max(abs(e + h) for e, h in zip(ests, highs, strict=True)) or 0.1
        ax.set_xlim(min(-0.015, min(ests) - 0.02), max_x * 1.28)
        for bar, est, hi in zip(bars, ests, highs, strict=True):
            x_text = max(est + hi, 0.0) + max_x * 0.02
            ax.text(
                x_text,
                bar.get_y() + bar.get_height() / 2.0,
                f"{est:.4f}",
                va="center",
                ha="left",
                fontsize=8.5,
            )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9.5)
        ax.invert_yaxis()
        ax.set_xlabel("Normalized Qini Coefficient (95% CI)", fontsize=9.5)
        ax.set_title(panel_title, fontsize=10.5, fontweight="bold")
        _apply_clean_style(ax)

    fig.suptitle(
        "Model Ranking by Normalized Qini Coefficient (with 95% Poisson-Bootstrap CIs)",
        fontsize=13,
        fontweight="bold",
    )
    return _save_figure(fig, out_path, dpi=dpi)


def plot_uplift_at_k(
    datasets: Sequence[tuple[str, Mapping[str, Any]]],
    out_path: Path,
    *,
    dpi: int = 150,
) -> Path:
    """Plot uplift@10%, uplift@20%, and uplift@30% per model with 95% CI error bars."""
    if not datasets:
        raise ValueError("datasets must be non-empty.")

    n_panels = len(datasets)
    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=(6.4 * n_panels, 5.0),
        constrained_layout=True,
        squeeze=False,
    )
    k_keys = ("uplift_at_10", "uplift_at_20", "uplift_at_30")
    k_labels = ("Top 10%", "Top 20%", "Top 30%")

    for ax, (panel_title, data) in zip(axes[0], datasets, strict=True):
        models = data["models"]
        model_keys = list(models.keys())
        n_models = len(model_keys)
        x_base = np.arange(len(k_keys), dtype=np.float64)
        bar_width = min(0.15, 0.78 / max(n_models, 1))

        for idx, m_key in enumerate(model_keys):
            metrics = _extract_model_metrics(models[m_key])
            offset = (idx - (n_models - 1) / 2.0) * bar_width
            ests = [float(metrics[k]["estimate"]) * 100.0 for k in k_keys]
            err_lo = [
                max(0.0, (float(metrics[k]["estimate"]) - float(metrics[k]["ci_low"])) * 100.0)
                for k in k_keys
            ]
            err_hi = [
                max(0.0, (float(metrics[k]["ci_high"]) - float(metrics[k]["estimate"])) * 100.0)
                for k in k_keys
            ]
            ax.bar(
                x_base + offset,
                ests,
                width=bar_width * 0.92,
                yerr=[err_lo, err_hi],
                color=MODEL_COLORS.get(m_key, "#333333"),
                edgecolor="#222222",
                linewidth=0.5,
                alpha=0.9,
                capsize=2.5,
                error_kw={"elinewidth": 1.1, "ecolor": "#222222"},
                label=MODEL_DISPLAY_NAMES.get(m_key, m_key),
            )

        ate = data.get("run_metadata", {}).get("ate")
        if ate is not None:
            ax.axhline(
                float(ate) * 100.0,
                color="#222222",
                linestyle="--",
                linewidth=1.1,
                label=f"Overall ATE ({float(ate) * 100.0:.3f} pp)",
            )

        ax.set_xticks(x_base)
        ax.set_xticklabels(k_labels, fontsize=10)
        ax.set_ylabel("Incremental Uplift (percentage points)", fontsize=10)
        ax.set_title(panel_title, fontsize=10.5, fontweight="bold")
        ax.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.9)
        _apply_clean_style(ax)

    fig.suptitle(
        "Uplift@10% / 20% / 30% Across Models (95% Poisson-Bootstrap CIs)",
        fontsize=13,
        fontweight="bold",
    )
    return _save_figure(fig, out_path, dpi=dpi)


def plot_cuped_study(
    cuped_data: Mapping[str, Any],
    out_path: Path,
    *,
    dpi: int = 150,
) -> Path:
    """Plot CUPED A/B variance reduction % and A/A false-positive-rate calibration."""
    sim = cuped_data["simulation"]
    by_n = sim["by_sample_size"]
    n_keys = sorted(by_n.keys(), key=lambda x: int(x))
    estimators = ("diff_in_means", "linear_cuped", "lin_regression", "gbdt_cuped")
    adj_estimators = ("linear_cuped", "lin_regression", "gbdt_cuped")
    alpha = float(sim.get("alpha", 0.05))
    n_reps = int(sim.get("n_reps", 200))

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), constrained_layout=True)

    # Panel A: A/B Variance Reduction % per estimator per sample size
    x_pos = np.arange(len(adj_estimators), dtype=np.float64)
    width = 0.34 if len(n_keys) == 2 else min(0.28, 0.7 / max(len(n_keys), 1))
    n_colors = ["#4c78a8", "#2ca02c", "#e67e22"]

    for idx, n_key in enumerate(n_keys):
        block = by_n[n_key]["ab_test"]
        vals = [float(block[e]["variance_reduction_pct"]) for e in adj_estimators]
        offset = (idx - (len(n_keys) - 1) / 2.0) * width
        bars = axes[0].bar(
            x_pos + offset,
            vals,
            width=width * 0.92,
            color=n_colors[idx % len(n_colors)],
            edgecolor="#222222",
            linewidth=0.6,
            alpha=0.9,
            label=f"n = {int(n_key):,}",
        )
        for bar, val in zip(bars, vals, strict=True):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.6,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels([ESTIMATOR_DISPLAY_NAMES[e] for e in adj_estimators], fontsize=9.5)
    axes[0].set_ylabel("Empirical Variance Reduction vs Diff-in-Means (%)", fontsize=9.5)
    axes[0].set_ylim(0.0, max(38.0, axes[0].get_ylim()[1] * 1.15))
    axes[0].set_title(
        "A/B Variance Reduction by Estimator & Sample Size", fontsize=11, fontweight="bold"
    )
    axes[0].legend(loc="upper left", fontsize=9, frameon=True)
    _apply_clean_style(axes[0])

    # Panel B: A/A False Positive Rate calibration
    x_aa = np.arange(len(estimators), dtype=np.float64)
    mc_se = math.sqrt(alpha * (1.0 - alpha) / max(n_reps, 1))
    band_lo = max(0.0, alpha - 1.96 * mc_se)
    band_hi = min(1.0, alpha + 1.96 * mc_se)
    axes[1].axhspan(
        band_lo,
        band_hi,
        color="#cccccc",
        alpha=0.30,
        label=f"95% MC Band ([{band_lo:.3f}, {band_hi:.3f}])",
    )
    axes[1].axhline(
        alpha,
        color="#222222",
        linestyle="--",
        linewidth=1.3,
        label=f"Nominal alpha = {alpha:.2f}",
    )

    for idx, n_key in enumerate(n_keys):
        block = by_n[n_key]["aa_test"]
        fprs = [float(block[e]["aa_false_positive_rate"]) for e in estimators]
        offset = (idx - (len(n_keys) - 1) / 2.0) * width
        bars = axes[1].bar(
            x_aa + offset,
            fprs,
            width=width * 0.92,
            color=n_colors[idx % len(n_colors)],
            edgecolor="#222222",
            linewidth=0.6,
            alpha=0.9,
            label=f"n = {int(n_key):,}",
        )
        for bar, fpr in zip(bars, fprs, strict=True):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2.0,
                fpr + 0.002,
                f"{fpr:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    axes[1].set_xticks(x_aa)
    axes[1].set_xticklabels([ESTIMATOR_DISPLAY_NAMES[e] for e in estimators], fontsize=9)
    axes[1].set_ylabel("Observed A/A False Positive Rate", fontsize=9.5)
    axes[1].set_ylim(0.0, max(0.11, band_hi * 1.25))
    axes[1].set_title(
        f"A/A Type-I Error Calibration ({n_reps} Control-Only Reps)",
        fontsize=11,
        fontweight="bold",
    )
    axes[1].legend(loc="upper right", fontsize=8.2, frameon=True)
    _apply_clean_style(axes[1])

    fig.suptitle(
        "CUPED / Lin (2013) / GBDT-CUPED Monte Carlo Study "
        "(Outcome='visit', Pre-Treatment Covariates)",
        fontsize=13,
        fontweight="bold",
    )
    return _save_figure(fig, out_path, dpi=dpi)


def plot_policy_frontier(
    policy_data: Mapping[str, Any],
    out_path: Path,
    *,
    dpi: int = 150,
) -> Path:
    """Plot net value vs budget and incremental conversions vs budget across policies."""
    by_source = policy_data["by_score_source"]
    sources = [s for s in ("visit", "conversion") if s in by_source]
    if not sources:
        sources = list(by_source.keys())

    n_rows = len(sources)
    fig, axes = plt.subplots(
        n_rows,
        2,
        figsize=(13.0, 4.8 * n_rows),
        constrained_layout=True,
        squeeze=False,
    )

    for row_idx, src in enumerate(sources):
        src_block = by_source[src]
        policies = src_block["policies"]
        assumptions = src_block.get("assumptions", {})
        val_c = float(assumptions.get("value_per_conversion", 50.0))
        cost_c = float(assumptions.get("cost_per_contact", 0.05))

        ax_net = axes[row_idx, 0]
        ax_conv = axes[row_idx, 1]
        ax_net.axhline(0.0, color="#222222", linestyle="--", linewidth=1.1, alpha=0.8)

        for p_key, p_val in policies.items():
            frontier = p_val["frontier"]
            budgets = [float(r["budget_pct"]) for r in frontier]
            net_k = [float(r["net_value"]) / 1_000.0 for r in frontier]
            inc_conv_k = [float(r["incremental_conversions"]) / 1_000.0 for r in frontier]
            opt = p_val["optimal_budget"]

            label = MODEL_DISPLAY_NAMES.get(p_key, p_key)
            color = MODEL_COLORS.get(p_key, "#333333")
            ls = MODEL_LINESTYLES.get(p_key, "-")

            ax_net.plot(
                budgets,
                net_k,
                color=color,
                linestyle=ls,
                linewidth=2.0,
                marker="o",
                markersize=3.2,
                label=f"{label} (Peak ${opt['net_value'] / 1000.0:.1f}k @ {opt['budget_pct']}%)",
            )
            ax_net.scatter(
                [float(opt["budget_pct"])],
                [float(opt["net_value"]) / 1_000.0],
                color=color,
                edgecolor="#111111",
                s=65,
                zorder=5,
            )

            ax_conv.plot(
                budgets,
                inc_conv_k,
                color=color,
                linestyle=ls,
                linewidth=2.0,
                marker="o",
                markersize=3.2,
                label=label,
            )

        ax_net.set_title(
            f"Net Value Frontier — '{src}' Scores "
            f"(Assumed ${val_c:.0f}/conv, ${cost_c:.2f}/contact)",
            fontsize=10.5,
            fontweight="bold",
            parse_math=False,
        )
        ax_net.set_xlabel("Contact Budget (% of Users Targeted)", fontsize=9.5)
        ax_net.set_ylabel("Assumed Net Value ($ Thousands)", fontsize=9.5)
        ax_net.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.9)
        _apply_clean_style(ax_net)

        ax_conv.set_title(
            f"Incremental Conversions vs Budget — '{src}' Scores",
            fontsize=10.5,
            fontweight="bold",
        )
        ax_conv.set_xlabel("Contact Budget (% of Users Targeted)", fontsize=9.5)
        ax_conv.set_ylabel("Incremental Conversions (Thousands)", fontsize=9.5)
        ax_conv.legend(loc="lower right", fontsize=8.5, frameon=True, framealpha=0.9)
        _apply_clean_style(ax_conv)

    fig.suptitle(
        "Budget-Constrained Targeting Policy Simulation (13.98M Full OOF Dataset)",
        fontsize=13,
        fontweight="bold",
    )
    return _save_figure(fig, out_path, dpi=dpi)


def plot_covariate_balance(
    validity_data: Mapping[str, Any],
    out_path: Path,
    *,
    dpi: int = 150,
) -> Path:
    """Plot a covariate-balance Love plot of Standardized Mean Differences (SMD)."""
    smd_block = validity_data["smd"]
    threshold = float(smd_block["threshold"])
    per_feature = smd_block["per_feature"]

    items = sorted(
        per_feature.items(),
        key=lambda kv: abs(float(kv[1]["smd"])),
        reverse=True,
    )
    features = [kv[0] for kv in items]
    smds = [float(kv[1]["smd"]) for kv in items]
    abs_smds = [abs(v) for v in smds]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), constrained_layout=True)
    y_pos = np.arange(len(features))

    # Left panel: signed SMD
    axes[0].axvline(0.0, color="#222222", linewidth=1.0)
    axes[0].axvline(
        -threshold, color="#d62728", linestyle="--", linewidth=1.2, label=f"±{threshold} threshold"
    )
    axes[0].axvline(threshold, color="#d62728", linestyle="--", linewidth=1.2)
    axes[0].hlines(y_pos, 0.0, smds, color="#1f77b4", linewidth=1.6, alpha=0.75)
    axes[0].scatter(smds, y_pos, color="#1f77b4", s=55, zorder=4)
    for idx, val in enumerate(smds):
        ha = "left" if val >= 0 else "right"
        pad = 0.003 if val >= 0 else -0.003
        axes[0].text(val + pad, idx, f"{val:+.4f}", va="center", ha=ha, fontsize=8.5)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(features, fontsize=9.5)
    axes[0].invert_yaxis()
    axes[0].set_xlim(-threshold * 1.25, threshold * 1.25)
    axes[0].set_xlabel("Signed SMD: $(\\mu_{treat} - \\mu_{ctrl}) / SD_{pooled}$", fontsize=9.5)
    axes[0].set_title("Signed Standardized Mean Difference", fontsize=10.5, fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=8.5, frameon=True)
    _apply_clean_style(axes[0])

    # Right panel: |SMD| Love plot
    axes[1].axvline(
        threshold,
        color="#d62728",
        linestyle="--",
        linewidth=1.2,
        label=f"|SMD| = {threshold} threshold",
    )
    axes[1].hlines(y_pos, 0.0, abs_smds, color="#2ca02c", linewidth=1.6, alpha=0.75)
    axes[1].scatter(abs_smds, y_pos, color="#2ca02c", s=55, zorder=4)
    for idx, val in enumerate(abs_smds):
        axes[1].text(val + 0.0025, idx, f"{val:.4f}", va="center", ha="left", fontsize=8.5)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(features, fontsize=9.5)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0.0, threshold * 1.2)
    axes[1].set_xlabel("Absolute SMD: $|SMD|$", fontsize=9.5)
    axes[1].set_title("Absolute Balance Love Plot", fontsize=10.5, fontweight="bold")
    axes[1].legend(loc="lower right", fontsize=8.5, frameon=True)
    _apply_clean_style(axes[1])

    max_abs = float(smd_block["max_abs_smd"])
    fig.suptitle(
        f"Pre-Treatment Covariate Balance Across Arms (max |SMD| = {max_abs:.4f} < {threshold})",
        fontsize=13,
        fontweight="bold",
    )
    return _save_figure(fig, out_path, dpi=dpi)


def plot_dowhy_refutations(
    dowhy_data: Mapping[str, Any],
    out_path: Path,
    *,
    dpi: int = 150,
) -> Path:
    """Plot DoWhy backdoor estimates against placebo, random common cause, and subset refuters."""
    estimates = dowhy_data["estimates"]
    refutations = dowhy_data["refutations"]
    diff_ate = float(dowhy_data["diff_in_means_ate"])

    labels: list[str] = ["Unadjusted\nDiff-in-Means"]
    values: list[float] = [diff_ate]
    colors: list[str] = ["#6c757d"]
    notes: list[str] = ["Raw arm diff"]

    est_order = (
        ("backdoor.linear_regression", "DoWhy Backdoor\nLinear Regression", "#1f77b4"),
        ("backdoor.propensity_score_weighting", "DoWhy Backdoor\nPropensity Weighting", "#17becf"),
    )
    for key, disp, col in est_order:
        if key in estimates:
            labels.append(disp)
            values.append(float(estimates[key]["ate_estimate"]))
            colors.append(col)
            notes.append("Estimator")

    ref_order = (
        ("random_common_cause", "Refuter: Random\nCommon Cause", "#2ca02c"),
        ("data_subset_refuter", "Refuter: Data\nSubset (80%)", "#2ca02c"),
        ("placebo_treatment_refuter", "Refuter: Placebo\nTreatment", "#e67e22"),
    )
    for key, disp, col in ref_order:
        if key in refutations:
            r = refutations[key]
            labels.append(disp)
            values.append(float(r["new_effect"]))
            colors.append(col if r.get("passed", True) else "#d62728")
            p_val = r.get("p_value")
            p_str = f"p={float(p_val):.3f}" if p_val is not None else ""
            status = "PASS" if r.get("passed", True) else "WARN"
            notes.append(f"{status} ({p_str})" if p_str else status)

    fig, ax = plt.subplots(figsize=(9.5, 4.8), constrained_layout=True)
    y_pos = np.arange(len(labels))
    ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.1)

    if "backdoor.linear_regression" in estimates:
        lr_val = float(estimates["backdoor.linear_regression"]["ate_estimate"])
        ax.axvline(
            lr_val,
            color="#1f77b4",
            linestyle=":",
            linewidth=1.3,
            alpha=0.8,
            label=f"Backdoor LR baseline ({lr_val:.5f})",
        )

    bars = ax.barh(
        y_pos,
        values,
        color=colors,
        alpha=0.88,
        edgecolor="#222222",
        linewidth=0.6,
        height=0.58,
    )
    max_x = max(abs(v) for v in values) or 0.01
    ax.set_xlim(min(-0.0015, min(values) - 0.0015), max_x * 1.38)

    for bar, val, note in zip(bars, values, notes, strict=True):
        x_text = max(val, 0.0) + max_x * 0.025
        ax.text(
            x_text,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:+.6f}  [{note}]",
            va="center",
            ha="left",
            fontsize=8.5,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("Estimated Visit ATE", fontsize=10)
    row_count = int(dowhy_data.get("row_count", 0))
    n_sims = int(dowhy_data.get("run_metadata", {}).get("num_simulations", 30))
    ax.set_title(
        f"DoWhy Backdoor Identification & Refutation Summary "
        f"(N={row_count:,}, {n_sims} sims/refuter)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    _apply_clean_style(ax)
    return _save_figure(fig, out_path, dpi=dpi)


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def generate_all_figures(
    results_dir: Path,
    figures_dir: Path,
    *,
    dpi: int = 150,
) -> list[Path]:
    """Generate all report PNGs in ``figures_dir`` from JSON files in ``results_dir``."""
    generated: list[Path] = []

    visit_comp = _load_json_if_exists(results_dir / "model_comparison_visit.json")
    conv_comp = _load_json_if_exists(results_dir / "model_comparison_conversion.json")
    cf_visit = _load_json_if_exists(results_dir / "causal_forest_visit.json")
    cuped_data = _load_json_if_exists(results_dir / "cuped_study.json")
    policy_data = _load_json_if_exists(results_dir / "policy_simulation.json")
    validity_data = _load_json_if_exists(results_dir / "validity_checks.json")
    dowhy_data = _load_json_if_exists(results_dir / "dowhy_refutation.json")

    if visit_comp is not None:
        generated.append(
            plot_qini_uplift_curves(
                visit_comp,
                figures_dir / "qini_uplift_curves_visit.png",
                title_prefix="Full-Data OOF",
                dpi=dpi,
            )
        )
    if conv_comp is not None:
        generated.append(
            plot_qini_uplift_curves(
                conv_comp,
                figures_dir / "qini_uplift_curves_conversion.png",
                title_prefix="Full-Data OOF",
                dpi=dpi,
            )
        )
    if cf_visit is not None:
        generated.append(
            plot_causal_forest_holdout(
                cf_visit,
                figures_dir / "causal_forest_holdout_visit.png",
                dpi=dpi,
            )
        )

    qini_panels: list[tuple[str, Mapping[str, Any]]] = []
    uplift_k_panels: list[tuple[str, Mapping[str, Any]]] = []
    if visit_comp is not None:
        qini_panels.append(("Visit — Full OOF (13.98M)", visit_comp))
        uplift_k_panels.append(("Visit — Full OOF (13.98M)", visit_comp))
    if conv_comp is not None:
        qini_panels.append(("Conversion — Full OOF (13.98M)", conv_comp))
        uplift_k_panels.append(("Conversion — Full OOF (13.98M)", conv_comp))
    if cf_visit is not None:
        qini_panels.append(("Visit — 2M Holdout (incl. CausalForest)", cf_visit))

    if qini_panels:
        generated.append(
            plot_qini_bar_with_ci(qini_panels, figures_dir / "qini_coefficients_ci.png", dpi=dpi)
        )
    if uplift_k_panels:
        generated.append(
            plot_uplift_at_k(uplift_k_panels, figures_dir / "uplift_at_k.png", dpi=dpi)
        )

    if cuped_data is not None:
        generated.append(
            plot_cuped_study(cuped_data, figures_dir / "cuped_variance_study.png", dpi=dpi)
        )
    if policy_data is not None:
        generated.append(
            plot_policy_frontier(policy_data, figures_dir / "policy_frontier.png", dpi=dpi)
        )
    if validity_data is not None:
        generated.append(
            plot_covariate_balance(
                validity_data, figures_dir / "covariate_balance_love_plot.png", dpi=dpi
            )
        )
    if dowhy_data is not None:
        generated.append(
            plot_dowhy_refutations(
                dowhy_data, figures_dir / "dowhy_refutation_summary.png", dpi=dpi
            )
        )

    return generated
