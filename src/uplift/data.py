"""Data download, ingestion, schema validation, and loading utilities."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, overload

import polars as pl
import requests
from tqdm import tqdm

from uplift.config import load_config, resolve_path

if TYPE_CHECKING:
    import pandas as pd

FEATURES: list[str] = [f"f{i}" for i in range(12)]
TREATMENT: str = "treatment"
PRIMARY_OUTCOME: str = "visit"
SECONDARY_OUTCOME: str = "conversion"
OUTCOMES: list[str] = [PRIMARY_OUTCOME, SECONDARY_OUTCOME]
# Post-treatment exposure must never enter model feature matrices (leakage guard).
FORBIDDEN_FEATURES: list[str] = ["exposure"]
FLAG_COLUMNS: list[str] = [TREATMENT, SECONDARY_OUTCOME, PRIMARY_OUTCOME, *FORBIDDEN_FEATURES]
ALL_COLUMNS: list[str] = [*FEATURES, *FLAG_COLUMNS]


def validate_feature_columns(columns: Iterable[str]) -> list[str]:
    """Verify that no forbidden post-treatment columns appear in ``columns``."""
    cols = list(columns)
    forbidden = set(FORBIDDEN_FEATURES)
    found = [col for col in cols if col in forbidden]
    if found:
        raise ValueError(
            f"Forbidden post-treatment column(s) detected in features: {found}. "
            "Remove them to prevent target leakage."
        )
    return cols


def _parse_content_length(headers: MappingLike) -> int | None:
    raw = headers.get("Content-Length")
    if raw is None:
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _remote_content_length(url: str, timeout: int) -> int | None:
    try:
        head = requests.head(url, allow_redirects=True, timeout=timeout)
        if head.ok:
            return _parse_content_length(head.headers)
    except requests.RequestException:
        return None
    return None


def download(
    url: str,
    dest: str | Path,
    *,
    chunk_size: int = 1024 * 1024,
    timeout: int = 60,
) -> Path:
    """Stream-download ``url`` to ``dest`` with a progress bar.

    Skips downloading if ``dest`` already exists and matches the remote ``Content-Length``.
    """
    dest_path = Path(dest)
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    if dest_path.exists():
        expected = _remote_content_length(url, timeout=timeout)
        if expected is not None and dest_path.stat().st_size == expected:
            return dest_path

    part_path = dest_path.with_name(dest_path.name + ".part")
    with requests.get(url, stream=True, allow_redirects=True, timeout=timeout) as resp:
        resp.raise_for_status()
        expected = _parse_content_length(resp.headers)
        if dest_path.exists() and expected is not None and dest_path.stat().st_size == expected:
            return dest_path

        downloaded = 0
        with (
            part_path.open("wb") as fh,
            tqdm(
                total=expected,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=dest_path.name,
            ) as pbar,
        ):
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                fh.write(chunk)
                downloaded += len(chunk)
                pbar.update(len(chunk))

        if expected is not None and downloaded != expected:
            part_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Incomplete download for {url}: expected {expected} bytes, got {downloaded}"
            )

    part_path.replace(dest_path)
    return dest_path


def csv_to_parquet(
    src_gz: str | Path,
    dst_parquet: str | Path,
    *,
    compression: str = "zstd",
    n_rows: int | None = None,
    low_memory: bool = True,
) -> Path:
    """Convert a gzipped CSV file to zstd-compressed Parquet using streaming Polars.

    Casts ``f0``..``f11`` to ``Float32`` and binary flags (``treatment``, ``conversion``,
    ``visit``, ``exposure``) to ``Int8``.
    """
    src_path = Path(src_gz)
    dst_path = Path(dst_parquet)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    schema_overrides: dict[str, pl.DataType] = {col: pl.Float32() for col in FEATURES}
    lf = pl.scan_csv(
        src_path,
        schema_overrides=schema_overrides,
        n_rows=n_rows,
        low_memory=low_memory,
    )

    available = set(lf.collect_schema().names())
    missing = [col for col in ALL_COLUMNS if col not in available]
    if missing:
        raise ValueError(f"Source CSV {src_path} is missing expected columns: {missing}")

    cast_exprs = [pl.col(col).cast(pl.Float32) for col in FEATURES] + [
        pl.col(col).cast(pl.Int8) for col in FLAG_COLUMNS
    ]

    part_path = dst_path.with_name(dst_path.name + ".part")
    try:
        lf.with_columns(cast_exprs).select(ALL_COLUMNS).sink_parquet(
            part_path,
            compression=compression,  # type: ignore[arg-type]
        )
        part_path.replace(dst_path)
    except Exception:
        part_path.unlink(missing_ok=True)
        raise

    return dst_path


@overload
def load(
    frac: float | None = None,
    seed: int = 42,
    backend: Literal["polars"] = "polars",
    path: str | Path | None = None,
    columns: Sequence[str] | None = None,
) -> pl.DataFrame: ...


@overload
def load(
    frac: float | None = None,
    seed: int = 42,
    *,
    backend: Literal["pandas"],
    path: str | Path | None = None,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame: ...


def load(
    frac: float | None = None,
    seed: int = 42,
    backend: Literal["polars", "pandas"] = "polars",
    path: str | Path | None = None,
    columns: Sequence[str] | None = None,
) -> pl.DataFrame | pd.DataFrame:
    """Load processed Criteo Parquet data as a Polars or pandas DataFrame.

    Parameters
    ----------
    frac:
        Optional reproducible sampling fraction in ``(0, 1]``.
    seed:
        Random seed used when ``frac < 1.0``.
    backend:
        Output DataFrame type: ``"polars"`` or ``"pandas"``.
    path:
        Parquet file path. Defaults to ``data.processed_path`` in ``configs/default.yaml``.
    columns:
        Optional subset of columns to read from Parquet.
    """
    if frac is not None and not (0.0 < frac <= 1.0):
        raise ValueError(f"frac must be in (0, 1], got {frac}")
    if backend not in ("polars", "pandas"):
        raise ValueError(f"backend must be 'polars' or 'pandas', got {backend!r}")

    if path is None:
        cfg = load_config()
        parquet_path = resolve_path(cfg["data"]["processed_path"])
    else:
        parquet_path = resolve_path(path)

    col_list = list(columns) if columns is not None else None
    df = pl.read_parquet(parquet_path, columns=col_list)

    if frac is not None and frac < 1.0:
        df = df.sample(fraction=frac, seed=seed, with_replacement=False)

    if backend == "pandas":
        return df.to_pandas()
    return df


if TYPE_CHECKING:
    from collections.abc import Mapping

    MappingLike = Mapping[str, str]
