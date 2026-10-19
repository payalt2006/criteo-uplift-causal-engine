"""Configuration loading and runtime resource helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")


def get_repo_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[2]


def resolve_path(path: str | Path, root: Path | None = None) -> Path:
    """Resolve a path relative to the repository root if it is not absolute."""
    p = Path(path)
    if p.is_absolute():
        return p
    base = root if root is not None else get_repo_root()
    return base / p


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration from ``path`` (defaults to ``configs/default.yaml``)."""
    cfg_path = resolve_path(path if path is not None else DEFAULT_CONFIG_PATH)
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in config file {cfg_path}, got {type(data).__name__}")
    return data


def apply_thread_limits(max_threads: int = 8) -> None:
    """Cap common numerical and Polars thread pools to ``max_threads``."""
    limit = str(int(max_threads))
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMBA_NUM_THREADS",
        "POLARS_MAX_THREADS",
    ):
        os.environ[var] = limit
