"""Unit tests for data ingestion, schema guards, and configuration."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from uplift.config import apply_thread_limits, load_config
from uplift.data import (
    ALL_COLUMNS,
    FEATURES,
    FLAG_COLUMNS,
    FORBIDDEN_FEATURES,
    PRIMARY_OUTCOME,
    SECONDARY_OUTCOME,
    TREATMENT,
    csv_to_parquet,
    download,
    load,
    validate_feature_columns,
)


def _make_synthetic_df(n_rows: int = 200, seed: int = 42) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    data: dict[str, np.ndarray] = {
        col: rng.normal(loc=0.0, scale=1.0, size=n_rows).astype(np.float32) for col in FEATURES
    }
    treatment = rng.binomial(1, 0.85, size=n_rows).astype(np.int8)
    visit = rng.binomial(1, 0.05 + 0.02 * treatment, size=n_rows).astype(np.int8)
    conversion = (visit & rng.binomial(1, 0.1, size=n_rows)).astype(np.int8)
    exposure = (treatment & rng.binomial(1, 0.5, size=n_rows)).astype(np.int8)

    data[TREATMENT] = treatment
    data[SECONDARY_OUTCOME] = conversion
    data[PRIMARY_OUTCOME] = visit
    data["exposure"] = exposure
    return pl.DataFrame(data)


def test_features_never_contain_exposure() -> None:
    assert len(FEATURES) == 12
    assert FEATURES == [f"f{i}" for i in range(12)]
    assert "exposure" in FORBIDDEN_FEATURES
    assert "exposure" not in FEATURES
    assert TREATMENT not in FEATURES
    assert PRIMARY_OUTCOME not in FEATURES
    assert SECONDARY_OUTCOME not in FEATURES

    assert validate_feature_columns(FEATURES) == FEATURES
    with pytest.raises(ValueError, match="exposure"):
        validate_feature_columns([*FEATURES, "exposure"])


def test_csv_to_parquet_and_load(tmp_path: Path) -> None:
    df_synth = _make_synthetic_df(n_rows=100, seed=7)
    src_gz = tmp_path / "synthetic.csv.gz"
    dst_parquet = tmp_path / "synthetic.parquet"

    csv_bytes = df_synth.write_csv().encode("utf-8")
    with gzip.open(src_gz, "wb") as fh:
        fh.write(csv_bytes)

    out_path = csv_to_parquet(src_gz, dst_parquet, compression="zstd")
    assert out_path == dst_parquet
    assert dst_parquet.exists()

    loaded_pl = load(path=dst_parquet)
    assert isinstance(loaded_pl, pl.DataFrame)
    assert loaded_pl.shape == (100, len(ALL_COLUMNS))
    for col in FEATURES:
        assert loaded_pl.schema[col] == pl.Float32
    for col in FLAG_COLUMNS:
        assert loaded_pl.schema[col] == pl.Int8

    loaded_pd = load(path=dst_parquet, backend="pandas")
    assert isinstance(loaded_pd, pd.DataFrame)
    assert loaded_pd.shape == (100, len(ALL_COLUMNS))


def test_load_reproducible_sampling(tmp_path: Path) -> None:
    df_synth = _make_synthetic_df(n_rows=200, seed=11)
    dst_parquet = tmp_path / "sample_test.parquet"
    df_synth.write_parquet(dst_parquet)

    s1 = load(frac=0.25, seed=99, path=dst_parquet)
    s2 = load(frac=0.25, seed=99, path=dst_parquet)
    assert s1.height == 50
    assert s1.equals(s2)

    with pytest.raises(ValueError, match="frac"):
        load(frac=0.0, path=dst_parquet)
    with pytest.raises(ValueError, match="frac"):
        load(frac=1.5, path=dst_parquet)


def test_download_skips_when_size_matches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = b"f0,treatment\n0.1,1\n"
    dest = tmp_path / "criteo.csv.gz"
    calls = {"get": 0, "head": 0}

    class FakeResponse:
        def __init__(self, body: bytes) -> None:
            self.headers = {"Content-Length": str(len(body))}
            self.ok = True
            self._body = body

        def raise_for_status(self) -> None:
            return None

        def iter_content(self, chunk_size: int = 1024) -> list[bytes]:
            return [self._body[i : i + chunk_size] for i in range(0, len(self._body), chunk_size)]

        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def fake_head(url: str, **kwargs: object) -> FakeResponse:
        calls["head"] += 1
        return FakeResponse(payload)

    def fake_get(url: str, **kwargs: object) -> FakeResponse:
        calls["get"] += 1
        return FakeResponse(payload)

    monkeypatch.setattr("uplift.data.requests.head", fake_head)
    monkeypatch.setattr("uplift.data.requests.get", fake_get)

    download("https://example.invalid/data.csv.gz", dest, chunk_size=5)
    assert dest.read_bytes() == payload
    assert calls["get"] == 1

    # Second call sees existing file with matching Content-Length and skips GET.
    download("https://example.invalid/data.csv.gz", dest, chunk_size=5)
    assert calls["head"] == 1
    assert calls["get"] == 1


def test_load_config_and_thread_limits() -> None:
    cfg = load_config()
    assert cfg["compute"]["max_threads"] == 8
    assert cfg["data"]["features"] == FEATURES
    assert cfg["data"]["forbidden_features"] == FORBIDDEN_FEATURES
    apply_thread_limits(cfg["compute"]["max_threads"])
