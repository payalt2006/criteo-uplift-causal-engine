"""Run DoWhy causal identification, estimation, and refutation on a 1M stratified sample."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sklearn.model_selection import StratifiedShuffleSplit

from uplift.causal import run_dowhy_analysis
from uplift.config import apply_thread_limits, load_config, resolve_path
from uplift.data import PRIMARY_OUTCOME, SECONDARY_OUTCOME, validate_feature_columns


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--outcome",
        type=str,
        choices=[PRIMARY_OUTCOME, SECONDARY_OUTCOME],
        default=PRIMARY_OUTCOME,
        help="Target outcome column (defaults to 'visit').",
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=None,
        help="Stratified sample size (defaults to dowhy.sample_rows in config).",
    )
    parser.add_argument(
        "--sample-frac",
        type=float,
        default=1.0,
        help="Optional scale factor in (0, 1] applied to sample_rows for smoke tests.",
    )
    parser.add_argument(
        "--num-simulations",
        type=int,
        default=None,
        help="Refutation simulation count (defaults to dowhy.num_simulations in config).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML configuration file.",
    )
    return parser.parse_args()


def main() -> None:
    t_start = time.perf_counter()
    args = parse_args()
    if not (0.0 < args.sample_frac <= 1.0):
        raise ValueError(f"--sample-frac must lie in (0, 1], got {args.sample_frac}")

    cfg = load_config(args.config)
    max_threads = min(int(cfg["compute"]["max_threads"]), 8)
    apply_thread_limits(max_threads)

    seed = int(cfg["project"]["seed"])
    data_cfg = cfg["data"]
    dowhy_cfg = cfg["dowhy"]

    features = validate_feature_columns(data_cfg["features"])
    treatment_col = str(data_cfg["treatment"])
    outcome_col = str(args.outcome)
    base_rows = (
        int(args.sample_rows) if args.sample_rows is not None else int(dowhy_cfg["sample_rows"])
    )
    target_rows = max(1000, int(round(base_rows * args.sample_frac)))
    num_sims = (
        int(args.num_simulations)
        if args.num_simulations is not None
        else int(dowhy_cfg["num_simulations"])
    )
    subset_fraction = float(dowhy_cfg["subset_fraction"])
    alpha = float(dowhy_cfg["alpha"])

    parquet_path = resolve_path(data_cfg["processed_path"])
    results_dir = resolve_path(cfg["training"]["results_dir"])
    output_path = results_dir / "dowhy_refutation.json"

    print(
        f"[06_dowhy_refutation] outcome={outcome_col}, target_rows={target_rows:,}, "
        f"num_simulations={num_sims}, subset_fraction={subset_fraction}"
    )

    t0 = time.perf_counter()
    df_pl = pl.read_parquet(parquet_path, columns=[*features, treatment_col, outcome_col])
    total_rows = df_pl.height
    if target_rows < total_rows:
        t_all = df_pl[treatment_col].to_numpy().astype(np.int8, copy=False)
        y_all = df_pl[outcome_col].to_numpy().astype(np.int8, copy=False)
        strat_key = (2 * t_all + y_all).astype(np.int8, copy=False)
        splitter = StratifiedShuffleSplit(n_splits=1, train_size=target_rows, random_state=seed)
        sample_idx, _ = next(splitter.split(np.empty(total_rows), strat_key))
        df_sample = df_pl[sample_idx].to_pandas()
        del t_all, y_all, strat_key, sample_idx
    else:
        df_sample = df_pl.to_pandas()
    del df_pl
    gc.collect()

    print(
        f"[sample] Prepared {len(df_sample):,} stratified rows in {time.perf_counter() - t0:.2f}s"
    )

    analysis = run_dowhy_analysis(
        df_sample,
        treatment=treatment_col,
        outcome=outcome_col,
        common_causes=features,
        num_simulations=num_sims,
        subset_fraction=subset_fraction,
        alpha=alpha,
        seed=seed,
    )
    total_runtime = time.perf_counter() - t_start

    payload: dict[str, Any] = {
        "run_metadata": {
            "outcome": outcome_col,
            "total_dataset_rows": int(total_rows),
            "sample_rows": int(len(df_sample)),
            "sample_frac": float(args.sample_frac),
            "stratified_on": f"{treatment_col} x {outcome_col}",
            "num_simulations": num_sims,
            "subset_fraction": subset_fraction,
            "alpha": alpha,
            "seed": seed,
            "max_threads": max_threads,
            "total_runtime_s": round(total_runtime, 3),
        },
        **analysis,
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    part_path = output_path.with_name(output_path.name + ".part")
    with part_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    part_path.replace(output_path)

    print(f"\nSaved DoWhy refutation report -> {output_path}")
    for name, est in analysis["estimates"].items():
        print(f"  Estimator {name}: ATE={est['ate_estimate']:.6f} ({est['runtime_s']:.2f}s)")
    for name, ref in analysis["refutations"].items():
        print(f"  Refuter {name}: {ref['verdict']} ({ref['runtime_s']:.2f}s)")
    print(f"Total runtime: {total_runtime:.2f}s")


if __name__ == "__main__":
    main()
