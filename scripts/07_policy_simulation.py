"""Run budget-constrained targeting policy simulation and ROI sensitivity on OOF scores."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from uplift.config import apply_thread_limits, load_config, resolve_path
from uplift.data import OUTCOMES, PRIMARY_OUTCOME, SECONDARY_OUTCOME
from uplift.policy import simulate_policies_with_sensitivity

POLICY_NAMES: tuple[str, ...] = (
    "random",
    "propensity",
    "s_learner",
    "t_learner",
    "x_learner",
)
CATE_POLICY_CANDIDATES: tuple[str, ...] = ("s_learner", "t_learner", "x_learner")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample-frac",
        type=float,
        default=1.0,
        help="Optional sampling fraction in (0, 1] for fast smoke testing.",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=None,
        help="Bootstrap replicates for 10/20/30%% CIs (defaults to evaluation.n_bootstrap).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML configuration file.",
    )
    return parser.parse_args()


def _select_best_cate_policy(results_dir: Path, outcome: str) -> tuple[str, dict[str, float]]:
    """Select the highest-Qini CATE learner from ``model_comparison_{outcome}.json``."""
    comp_path = results_dir / f"model_comparison_{outcome}.json"
    if not comp_path.exists():
        return "s_learner", {}
    with comp_path.open("r", encoding="utf-8") as fh:
        comp = json.load(fh)
    qini_by_model = {
        m: float(comp["models"][m]["oof_metrics"]["qini_coefficient"]["estimate"])
        for m in POLICY_NAMES
        if m in comp.get("models", {})
    }
    best_cate = max(
        (m for m in CATE_POLICY_CANDIDATES if m in qini_by_model),
        key=lambda m: qini_by_model[m],
        default="s_learner",
    )
    return best_cate, qini_by_model


def main() -> None:
    t_start = time.perf_counter()
    args = parse_args()
    if not (0.0 < args.sample_frac <= 1.0):
        raise ValueError(f"--sample-frac must lie in (0, 1], got {args.sample_frac}")

    cfg = load_config(args.config)
    max_threads = min(int(cfg["compute"]["max_threads"]), 8)
    apply_thread_limits(max_threads)

    seed = int(cfg["project"]["seed"])
    eval_cfg = cfg["evaluation"]
    train_cfg = cfg["training"]
    policy_cfg = cfg["policy"]

    oof_dir = resolve_path(train_cfg["oof_dir"])
    results_dir = resolve_path(train_cfg["results_dir"])
    output_path = results_dir / "policy_simulation.json"

    budget_fractions = [float(b) for b in policy_cfg["budget_fractions"]]
    bootstrap_budgets = [float(b) for b in policy_cfg["bootstrap_budgets"]]
    value_per_conversion = float(policy_cfg["value_per_conversion"])
    cost_per_contact = float(policy_cfg["cost_per_contact"])
    ratio_grid = [float(r) for r in policy_cfg["value_cost_ratio_grid"]]
    n_boot = int(args.n_boot) if args.n_boot is not None else int(eval_cfg["n_bootstrap"])
    ci_level = float(eval_cfg["ci_level"])

    by_score_source: dict[str, Any] = {}
    available_sources: list[str] = []

    for outcome in OUTCOMES:
        oof_path = oof_dir / f"oof_{outcome}.parquet"
        if not oof_path.exists():
            print(f"[warn] Missing {oof_path}; skipping score source {outcome}.")
            continue
        available_sources.append(outcome)

        t0 = time.perf_counter()
        df = pl.read_parquet(oof_path)
        if args.sample_frac < 1.0:
            df = df.sample(fraction=args.sample_frac, seed=seed, with_replacement=False)

        n_rows = df.height
        t_arr = df["treatment"].to_numpy().astype(np.int8, copy=False)
        yc_arr = df[SECONDARY_OUTCOME].to_numpy().astype(np.int8, copy=False)
        yv_arr = df[PRIMARY_OUTCOME].to_numpy().astype(np.int8, copy=False)
        policy_scores = {
            name: df[f"score_{name}"].to_numpy().astype(np.float64, copy=False)
            for name in POLICY_NAMES
        }
        del df
        gc.collect()

        best_cate, qini_map = _select_best_cate_policy(results_dir, outcome)
        sim_out = simulate_policies_with_sensitivity(
            yc_arr,
            yv_arr,
            t_arr,
            policy_scores,
            best_cate_policy=best_cate,
            budget_fractions=budget_fractions,
            value_per_conversion=value_per_conversion,
            cost_per_contact=cost_per_contact,
            value_cost_ratio_grid=ratio_grid,
            bootstrap_budgets=bootstrap_budgets,
            n_boot=n_boot,
            ci_level=ci_level,
            seed=seed,
        )
        elapsed = time.perf_counter() - t0
        by_score_source[outcome] = {
            "oof_parquet_path": oof_path.relative_to(resolve_path(".")).as_posix(),
            "row_count": int(n_rows),
            "is_full_dataset": bool(args.sample_frac == 1.0 and n_rows == 13_979_592),
            "oof_qini_by_model": qini_map,
            "runtime_s": round(elapsed, 3),
            **sim_out,
        }

        print(
            f"\n[score_source={outcome}] N={n_rows:,} | best_cate={best_cate} | "
            f"elapsed={elapsed:.2f}s"
        )
        for name in POLICY_NAMES:
            opt = sim_out["policies"][name]["optimal_budget"]
            print(
                f"  {name:10s} | opt_budget={opt['budget_pct']:3d}% | "
                f"net_val=${opt['net_value']:11,.2f} | ROI={opt['roi_pct']:+7.2f}% | "
                f"inc_conv={opt['incremental_conversions']:8,.1f} | "
                f"inc_visit={opt['incremental_visits']:9,.1f}"
            )

    if not available_sources:
        raise FileNotFoundError(
            f"No OOF prediction files found in {oof_dir}. Run scripts/03_train_evaluate.py first."
        )

    total_runtime = time.perf_counter() - t_start
    payload: dict[str, Any] = {
        "run_metadata": {
            "score_sources_evaluated": available_sources,
            "sample_frac": float(args.sample_frac),
            "budget_fractions": budget_fractions,
            "bootstrap_budgets": bootstrap_budgets,
            "n_bootstrap": n_boot,
            "ci_level": ci_level,
            "value_per_conversion": value_per_conversion,
            "cost_per_contact": cost_per_contact,
            "value_cost_ratio_grid": ratio_grid,
            "seed": seed,
            "max_threads": max_threads,
            "total_runtime_s": round(total_runtime, 3),
        },
        "by_score_source": by_score_source,
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    part_path = output_path.with_name(output_path.name + ".part")
    with part_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    part_path.replace(output_path)

    print(f"\nSaved policy simulation -> {output_path} (total {total_runtime:.2f}s)")


if __name__ == "__main__":
    main()
