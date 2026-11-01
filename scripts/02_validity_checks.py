"""Run experiment-validity, covariate-balance, and data-quality checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from uplift.checks import (
    data_quality_report,
    propensity_auc_check,
    srm_test,
    standardized_mean_differences,
)
from uplift.config import apply_thread_limits, load_config, resolve_path
from uplift.data import load, validate_feature_columns


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output JSON path (defaults to checks.output_path in config).",
    )
    parser.add_argument(
        "--sample-frac",
        type=float,
        default=None,
        help="Optional row sampling fraction in (0, 1] for fast smoke testing.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    max_threads = min(int(cfg["compute"]["max_threads"]), 8)
    apply_thread_limits(max_threads)

    seed = int(cfg["project"]["seed"])
    data_cfg = cfg["data"]
    checks_cfg = cfg["checks"]

    features = validate_feature_columns(data_cfg["features"])
    treatment = str(data_cfg["treatment"])
    primary_outcome = str(data_cfg["primary_outcome"])
    secondary_outcome = str(data_cfg["secondary_outcome"])

    output_path = resolve_path(
        args.output if args.output is not None else checks_cfg["output_path"]
    )
    parquet_path = resolve_path(data_cfg["processed_path"])

    print(
        f"Loading data from {parquet_path} "
        f"(sample_frac={args.sample_frac if args.sample_frac is not None else 1.0}) ..."
    )
    df = load(frac=args.sample_frac, seed=seed, backend="polars", path=parquet_path)
    print(f"Loaded {df.height:,} rows x {df.width} columns.")

    print("Running data-quality report ...")
    quality = data_quality_report(
        df,
        treatment=treatment,
        primary_outcome=primary_outcome,
        secondary_outcome=secondary_outcome,
        max_duplicate_rows=int(checks_cfg["duplicate_sample_rows"]),
        seed=seed,
    )

    n_treat = int(quality["outcome_rates_by_arm"]["treatment"]["n"])
    n_ctrl = int(quality["outcome_rates_by_arm"]["control"]["n"])
    expected_share = float(checks_cfg["expected_treat_share"])
    srm_alpha = float(checks_cfg["srm_alpha"])

    print(f"Running SRM test (expected_treat_share={expected_share}, alpha={srm_alpha}) ...")
    srm = srm_test(n_treat, n_ctrl, expected_share, alpha=srm_alpha)

    smd_threshold = float(checks_cfg["smd_threshold"])
    print(
        f"Running SMD balance check across {len(features)} features (threshold={smd_threshold}) ..."
    )
    smd = standardized_mean_differences(
        df,
        features=features,
        treatment=treatment,
        threshold=smd_threshold,
    )

    prop_max_rows = int(checks_cfg["propensity_max_rows"])
    prop_folds = int(checks_cfg["propensity_cv_folds"])
    prop_boot = int(checks_cfg["propensity_n_bootstrap"])
    print(
        f"Running {prop_folds}-fold LightGBM propensity AUC check "
        f"(max_rows={prop_max_rows:,}, n_bootstrap={prop_boot}, max_threads={max_threads}) ..."
    )
    propensity = propensity_auc_check(
        df,
        features=features,
        treatment=treatment,
        max_rows=prop_max_rows,
        n_splits=prop_folds,
        n_bootstrap=prop_boot,
        max_threads=max_threads,
        seed=seed,
        lgb_params=cfg["models"]["lightgbm"],
    )

    results: dict[str, Any] = {
        "run_metadata": {
            "sample_frac": args.sample_frac if args.sample_frac is not None else 1.0,
            "row_count": df.height,
            "seed": seed,
            "max_threads": max_threads,
        },
        "srm": srm,
        "smd": smd,
        "propensity_auc": propensity,
        "data_quality": quality,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print(f"\nSaved validity checks -> {output_path}")
    print(
        f"SRM: observed={srm['observed_treat_share']:.6f} vs "
        f"expected={srm['expected_treat_share']:.4f} | "
        f"chi2={srm['chi2_statistic']:.4f}, p={srm['p_value']:.4g}, "
        f"srm_detected={srm['srm_detected']}"
    )
    print(f"SMD: max |SMD|={smd['max_abs_smd']:.6f}, flagged={smd['flagged_features']}")
    print(
        f"Propensity AUC: {propensity['oof_auc']:.5f} "
        f"(95% CI [{propensity['ci_low']:.5f}, {propensity['ci_high']:.5f}]) "
        f"on {propensity['sample_rows']:,} rows"
    )
    print(
        f"Data quality: nulls={quality['total_nulls']}, "
        f"dup_rate={quality['duplicates']['duplicate_rate']:.6f} "
        f"(checked {quality['duplicates']['checked_rows']:,} rows), "
        f"const_cols={quality['constant_columns']}, "
        f"visit=0&conv!=0 violations={quality['visit_zero_implies_conversion_zero']['violations']}"
    )


if __name__ == "__main__":
    main()
