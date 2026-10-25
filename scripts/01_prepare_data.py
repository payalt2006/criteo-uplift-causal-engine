"""Download Criteo Uplift v2.1, convert to Parquet, and write data summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import polars as pl

from uplift.config import apply_thread_limits, load_config, resolve_path
from uplift.data import (
    ALL_COLUMNS,
    PRIMARY_OUTCOME,
    SECONDARY_OUTCOME,
    TREATMENT,
    csv_to_parquet,
    download,
)


def compute_summary(
    parquet_path: Path,
    raw_path: Path,
) -> dict[str, Any]:
    """Compute dataset summary metrics from ``parquet_path`` using streaming Polars."""
    lf = pl.scan_parquet(parquet_path)
    schema = lf.collect_schema()

    null_exprs = [pl.col(col).null_count().alias(f"__null_{col}") for col in ALL_COLUMNS]
    overall_df = lf.select(
        [
            pl.len().alias("row_count"),
            pl.col(TREATMENT).mean().alias("treatment_share"),
            pl.col(TREATMENT).sum().alias("treated_count"),
            pl.col(PRIMARY_OUTCOME).mean().alias("visit_rate_overall"),
            pl.col(SECONDARY_OUTCOME).mean().alias("conversion_rate_overall"),
            pl.col("exposure").mean().alias("exposure_rate_overall"),
            *null_exprs,
        ]
    ).collect()

    overall = overall_df.to_dicts()[0]
    row_count = int(overall["row_count"])
    treated_count = int(overall["treated_count"])
    control_count = row_count - treated_count

    by_arm_df = (
        lf.group_by(TREATMENT)
        .agg(
            [
                pl.len().alias("n"),
                pl.col(PRIMARY_OUTCOME).mean().alias("visit_rate"),
                pl.col(SECONDARY_OUTCOME).mean().alias("conversion_rate"),
                pl.col("exposure").mean().alias("exposure_rate"),
            ]
        )
        .sort(TREATMENT)
        .collect()
    )

    visit_by_arm: dict[str, float] = {}
    conversion_by_arm: dict[str, float] = {}
    exposure_by_arm: dict[str, float] = {}
    counts_by_arm: dict[str, int] = {}
    for row in by_arm_df.to_dicts():
        arm_label = "treatment" if int(row[TREATMENT]) == 1 else "control"
        counts_by_arm[arm_label] = int(row["n"])
        visit_by_arm[arm_label] = float(row["visit_rate"])
        conversion_by_arm[arm_label] = float(row["conversion_rate"])
        exposure_by_arm[arm_label] = float(row["exposure_rate"])

    null_counts = {col: int(overall[f"__null_{col}"]) for col in ALL_COLUMNS}
    raw_bytes = raw_path.stat().st_size if raw_path.exists() else 0
    parquet_bytes = parquet_path.stat().st_size

    return {
        "row_count": row_count,
        "counts_by_arm": counts_by_arm,
        "treatment_share": float(overall["treatment_share"]),
        "treated_count": treated_count,
        "control_count": control_count,
        "visit_rate_overall": float(overall["visit_rate_overall"]),
        "visit_rate_by_arm": visit_by_arm,
        "conversion_rate_overall": float(overall["conversion_rate_overall"]),
        "conversion_rate_by_arm": conversion_by_arm,
        "exposure_rate_overall": float(overall["exposure_rate_overall"]),
        "exposure_rate_by_arm": exposure_by_arm,
        "null_counts": null_counts,
        "total_nulls": sum(null_counts.values()),
        "schema": {name: str(dtype) for name, dtype in schema.items()},
        "file_sizes": {
            "raw_gz_bytes": raw_bytes,
            "raw_gz_mb": round(raw_bytes / (1024 * 1024), 2),
            "parquet_bytes": parquet_bytes,
            "parquet_mb": round(parquet_bytes / (1024 * 1024), 2),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip download if raw .csv.gz already exists locally.",
    )
    parser.add_argument(
        "--sample-frac",
        type=float,
        default=None,
        help="Optional fraction of rows to sample into a test Parquet (e.g. 0.02).",
    )
    parser.add_argument(
        "--n-rows",
        type=int,
        default=None,
        help="Optional max rows to read from raw CSV (for quick smoke tests).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    apply_thread_limits(int(cfg["compute"]["max_threads"]))

    data_cfg = cfg["data"]
    raw_path = resolve_path(data_cfg["raw_path"])
    processed_path = resolve_path(data_cfg["processed_path"])
    summary_path = resolve_path(data_cfg["summary_path"])
    compression = str(data_cfg.get("compression", "zstd"))

    if not args.skip_download:
        print(f"Downloading dataset to {raw_path} ...")
        download(data_cfg["url"], raw_path)
    elif not raw_path.exists():
        raise FileNotFoundError(f"--skip-download set, but {raw_path} does not exist.")

    print(f"Converting {raw_path} -> {processed_path} (compression={compression}) ...")
    csv_to_parquet(
        raw_path,
        processed_path,
        compression=compression,
        n_rows=args.n_rows,
    )

    if args.sample_frac is not None:
        if not (0.0 < args.sample_frac <= 1.0):
            raise ValueError(f"--sample-frac must be in (0, 1], got {args.sample_frac}")
        if args.sample_frac < 1.0:
            seed = int(cfg["project"]["seed"])
            print(f"Sampling {args.sample_frac:.2%} of rows (seed={seed}) ...")
            df = pl.read_parquet(processed_path).sample(
                fraction=args.sample_frac,
                seed=seed,
                with_replacement=False,
            )
            df.write_parquet(processed_path, compression=compression)

    print(f"Computing summary metrics -> {summary_path} ...")
    summary = compute_summary(processed_path, raw_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(
        f"Done: {summary['row_count']:,} rows | "
        f"treatment={summary['treatment_share']:.4f} | "
        f"visit={summary['visit_rate_overall']:.5f} | "
        f"conversion={summary['conversion_rate_overall']:.5f} | "
        f"parquet={summary['file_sizes']['parquet_mb']} MB"
    )


if __name__ == "__main__":
    main()
