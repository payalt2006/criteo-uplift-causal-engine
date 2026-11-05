"""Vectorized uplift evaluation metrics and Poisson-bootstrap confidence intervals.

Designed for 14M-row datasets using single-pass sorting, quantile-grid binning, and
memory-safe vectorized Poisson(1) bootstrap resamples.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np


def _validate_inputs(
    y: np.ndarray | Sequence[float],
    t: np.ndarray | Sequence[int],
    score: np.ndarray | Sequence[float],
    weights: np.ndarray | Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Validate and coerce 1D outcome, treatment, score, and optional weight arrays."""
    y_arr = np.asarray(y, dtype=np.float64)
    t_arr = np.asarray(t)
    s_arr = np.asarray(score)

    if y_arr.ndim != 1 or t_arr.ndim != 1 or s_arr.ndim != 1:
        raise ValueError(
            "y, t, and score must be 1D arrays; "
            f"got shapes {y_arr.shape}, {t_arr.shape}, {s_arr.shape}."
        )
    n = y_arr.shape[0]
    if n == 0:
        raise ValueError("Input arrays must be non-empty.")
    if t_arr.shape[0] != n or s_arr.shape[0] != n:
        raise ValueError(
            f"Length mismatch: len(y)={n}, len(t)={t_arr.shape[0]}, len(score)={s_arr.shape[0]}."
        )
    if not np.all(np.isfinite(s_arr)):
        raise ValueError("score contains NaN or Inf values.")
    if not np.all(np.isfinite(y_arr)):
        raise ValueError("y contains NaN or Inf values.")

    if not np.all((t_arr == 0) | (t_arr == 1)):
        raise ValueError("t must contain only binary values 0 and 1.")
    t_i8 = t_arr.astype(np.int8, copy=False)
    n_treat = int(np.count_nonzero(t_i8))
    if n_treat == 0 or n_treat == n:
        raise ValueError("Both treatment (t=1) and control (t=0) observations must be present.")

    w_arr: np.ndarray | None = None
    if weights is not None:
        w_arr = np.asarray(weights, dtype=np.float64)
        if w_arr.shape != (n,):
            raise ValueError(f"weights must have shape ({n},), got {w_arr.shape}.")
        if np.any(w_arr < 0.0) or not np.all(np.isfinite(w_arr)):
            raise ValueError("weights must be finite and non-negative.")
        if float(w_arr.sum()) <= 0.0:
            raise ValueError("weights must have positive total sum.")

    return y_arr, t_i8, s_arr, w_arr


def _sort_descending_tie_safe(score: np.ndarray, *, seed: int = 42) -> np.ndarray:
    """Return indices sorting ``score`` descending, breaking ties deterministically at random.

    Pre-permuting with a fixed seed before a stable mergesort ensures tied scores (such as
    constant scores or discrete oracle groups) never inherit dataset row ordering.
    """
    n = score.shape[0]
    idx_dtype = np.int32 if n < 2**31 else np.int64
    rng = np.random.default_rng(seed)
    perm = rng.permutation(np.arange(n, dtype=idx_dtype))
    local_order = np.argsort(-score[perm], kind="mergesort")
    return perm[local_order]


def _make_cutoffs(n: int, n_points: int) -> np.ndarray:
    """Return strictly increasing bin boundary indices from ``0`` to ``n``."""
    if n_points < 2:
        raise ValueError(f"n_points must be >= 2, got {n_points}.")
    n_eff = min(int(n_points), n)
    cutoffs = np.round(np.linspace(0, n, n_eff + 1)).astype(np.int64)
    cutoffs[0] = 0
    cutoffs[-1] = n
    # Ensure strictly increasing cutoffs (always true when n_eff <= n, guarded for safety).
    cutoffs = np.unique(cutoffs)
    return cutoffs


def _cumulative_arm_stats_presorted(
    y_sorted: np.ndarray,
    t_sorted: np.ndarray,
    cutoffs: np.ndarray,
    w_sorted: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute cumulative ``(x, nt, nc, yt, yc)`` on pre-sorted rows over ``cutoffs``."""
    starts = cutoffs[:-1]
    t_f = t_sorted.astype(np.float64, copy=False)
    c_f = 1.0 - t_f

    if w_sorted is None:
        wt = t_f
        wc = c_f
    else:
        wt = w_sorted * t_f
        wc = w_sorted * c_f

    wty = wt * y_sorted
    wcy = wc * y_sorted

    nt_bins = np.add.reduceat(wt, starts)
    nc_bins = np.add.reduceat(wc, starts)
    yt_bins = np.add.reduceat(wty, starts)
    yc_bins = np.add.reduceat(wcy, starts)

    nt = np.concatenate(([0.0], np.cumsum(nt_bins)))
    nc = np.concatenate(([0.0], np.cumsum(nc_bins)))
    yt = np.concatenate(([0.0], np.cumsum(yt_bins)))
    yc = np.concatenate(([0.0], np.cumsum(yc_bins)))
    n_tot = nt + nc
    total_mass = float(n_tot[-1])
    x = n_tot / total_mass if total_mass > 0.0 else np.linspace(0.0, 1.0, len(cutoffs))
    return x, nt, nc, yt, yc


def _uplift_from_cumulative(
    nt: np.ndarray,
    nc: np.ndarray,
    yt: np.ndarray,
    yc: np.ndarray,
) -> np.ndarray:
    """Compute ``(Y_t/N_t - Y_c/N_c) * (N_t + N_c)`` with zero where either arm is empty."""
    valid = (nt > 0.0) & (nc > 0.0)
    nt_safe = np.where(valid, nt, 1.0)
    nc_safe = np.where(valid, nc, 1.0)
    return np.where(valid, (yt / nt_safe - yc / nc_safe) * (nt + nc), 0.0)


def _qini_from_cumulative(
    nt: np.ndarray,
    nc: np.ndarray,
    yt: np.ndarray,
    yc: np.ndarray,
) -> np.ndarray:
    """Compute Radcliffe Qini gain ``Y_t - Y_c * (N_t / N_c)`` (0 subtraction when N_c == 0)."""
    nc_pos = nc > 0.0
    nc_safe = np.where(nc_pos, nc, 1.0)
    return np.where(nc_pos, yt - yc * (nt / nc_safe), yt)


def _perfect_curves_binary_analytical(
    nt_tot: np.ndarray | float,
    nc_tot: np.ndarray | float,
    yt_tot: np.ndarray | float,
    yc_tot: np.ndarray | float,
    x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute analytical perfect Uplift and Qini curves on grid ``x`` for binary ``y``.

    Follows the standard Radcliffe / scikit-uplift convention allowing negative effects:
    treated positives ``(t=1, y=1)`` first, zero outcomes ``(y=0)`` mixed proportionally
    in the middle, and control positives ``(t=0, y=1)`` last.
    """
    n_all = nt_tot + nc_tot
    m1 = yt_tot
    m3 = yc_tot
    m2 = np.maximum(n_all - m1 - m3, 0.0)
    nt0 = np.maximum(nt_tot - m1, 0.0)
    pt0 = np.where(m2 > 0.0, nt0 / np.where(m2 > 0.0, m2, 1.0), 0.0)

    w = x * n_all
    w1 = np.minimum(w, m1)
    w2 = np.clip(w - m1, 0.0, m2)
    w3 = np.clip(w - m1 - m2, 0.0, m3)

    nt_p = w1 + pt0 * w2
    nc_p = (1.0 - pt0) * w2 + w3
    yt_p = w1
    yc_p = w3

    u_perf = _uplift_from_cumulative(nt_p, nc_p, yt_p, yc_p)
    q_perf = _qini_from_cumulative(nt_p, nc_p, yt_p, yc_p)
    return u_perf, q_perf


def _compute_perfect_curves(
    y: np.ndarray,
    t: np.ndarray,
    x: np.ndarray,
    cutoffs: np.ndarray,
    nt_tot: float,
    nc_tot: float,
    yt_tot: float,
    yc_tot: float,
    weights: np.ndarray | None,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return perfect Uplift and Qini curves for binary or general outcomes."""
    if np.all((y == 0.0) | (y == 1.0)):
        return _perfect_curves_binary_analytical(nt_tot, nc_tot, yt_tot, yc_tot, x)

    # Fallback for non-binary outcomes: sort by signed outcome contribution.
    perf_score = np.where(t == 1, y, -y)
    order = _sort_descending_tie_safe(perf_score, seed=seed)
    w_s = weights[order] if weights is not None else None
    _, nt_p, nc_p, yt_p, yc_p = _cumulative_arm_stats_presorted(
        y[order], t[order], cutoffs, w_sorted=w_s
    )
    return _uplift_from_cumulative(nt_p, nc_p, yt_p, yc_p), _qini_from_cumulative(
        nt_p, nc_p, yt_p, yc_p
    )


def uplift_curve(
    y: np.ndarray | Sequence[float],
    t: np.ndarray | Sequence[int],
    score: np.ndarray | Sequence[float],
    *,
    n_points: int = 100,
    weights: np.ndarray | Sequence[float] | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the cumulative incremental uplift curve on a quantile grid.

    Uses ``(Y_t / N_t - Y_c / N_c) * (N_t + N_c)`` at ``n_points`` quantile cutoffs
    (plus origin ``0.0``), sorted descending by ``score``.

    Returns
    -------
    fractions:
        1D array of targeted population fractions in ``[0, 1]``.
    gain:
        1D array of cumulative incremental outcomes at each cutoff.
    """
    y_arr, t_arr, s_arr, w_arr = _validate_inputs(y, t, score, weights=weights)
    order = _sort_descending_tie_safe(s_arr, seed=seed)
    cutoffs = _make_cutoffs(len(y_arr), n_points)
    w_s = w_arr[order] if w_arr is not None else None
    x, nt, nc, yt, yc = _cumulative_arm_stats_presorted(
        y_arr[order], t_arr[order], cutoffs, w_sorted=w_s
    )
    return x, _uplift_from_cumulative(nt, nc, yt, yc)


def qini_curve(
    y: np.ndarray | Sequence[float],
    t: np.ndarray | Sequence[int],
    score: np.ndarray | Sequence[float],
    *,
    n_points: int = 100,
    weights: np.ndarray | Sequence[float] | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the Radcliffe Qini curve ``Y_t - Y_c * (N_t / N_c)`` on a quantile grid.

    Returns
    -------
    fractions:
        1D array of targeted population fractions in ``[0, 1]``.
    qini:
        1D array of Qini incremental gains at each cutoff.
    """
    y_arr, t_arr, s_arr, w_arr = _validate_inputs(y, t, score, weights=weights)
    order = _sort_descending_tie_safe(s_arr, seed=seed)
    cutoffs = _make_cutoffs(len(y_arr), n_points)
    w_s = w_arr[order] if w_arr is not None else None
    x, nt, nc, yt, yc = _cumulative_arm_stats_presorted(
        y_arr[order], t_arr[order], cutoffs, w_sorted=w_s
    )
    return x, _qini_from_cumulative(nt, nc, yt, yc)


def qini_coefficient(
    y: np.ndarray | Sequence[float],
    t: np.ndarray | Sequence[int],
    score: np.ndarray | Sequence[float],
    *,
    n_points: int = 100,
    weights: np.ndarray | Sequence[float] | None = None,
    seed: int = 42,
) -> float:
    """Compute the normalized Qini coefficient.

    Defined as the area between the model Qini curve and the random baseline divided by
    the area between the perfect (oracle) Qini curve and the random baseline, using the
    Radcliffe / scikit-uplift perfect ordering with negative effects allowed.
    Random ordering yields ``0.0``; perfect ordering yields ``1.0``.
    """
    y_arr, t_arr, s_arr, w_arr = _validate_inputs(y, t, score, weights=weights)
    order = _sort_descending_tie_safe(s_arr, seed=seed)
    cutoffs = _make_cutoffs(len(y_arr), n_points)
    w_s = w_arr[order] if w_arr is not None else None
    x, nt, nc, yt, yc = _cumulative_arm_stats_presorted(
        y_arr[order], t_arr[order], cutoffs, w_sorted=w_s
    )
    q_model = _qini_from_cumulative(nt, nc, yt, yc)
    q_random = x * q_model[-1]
    _, q_perfect = _compute_perfect_curves(
        y_arr,
        t_arr,
        x,
        cutoffs,
        float(nt[-1]),
        float(nc[-1]),
        float(yt[-1]),
        float(yc[-1]),
        w_arr,
        seed,
    )
    area_model = float(np.trapezoid(q_model - q_random, x))
    area_perfect = float(np.trapezoid(q_perfect - q_random, x))
    return float(area_model / area_perfect) if area_perfect != 0.0 else 0.0


def auuc(
    y: np.ndarray | Sequence[float],
    t: np.ndarray | Sequence[int],
    score: np.ndarray | Sequence[float],
    *,
    n_points: int = 100,
    weights: np.ndarray | Sequence[float] | None = None,
    seed: int = 42,
) -> float:
    """Compute the normalized Area Under the Uplift Curve (AUUC).

    Defined as the area between the model uplift curve and the random baseline divided by
    the area between the perfect uplift curve and the random baseline.
    Random ordering yields ``0.0``; perfect ordering yields ``1.0``.
    """
    y_arr, t_arr, s_arr, w_arr = _validate_inputs(y, t, score, weights=weights)
    order = _sort_descending_tie_safe(s_arr, seed=seed)
    cutoffs = _make_cutoffs(len(y_arr), n_points)
    w_s = w_arr[order] if w_arr is not None else None
    x, nt, nc, yt, yc = _cumulative_arm_stats_presorted(
        y_arr[order], t_arr[order], cutoffs, w_sorted=w_s
    )
    u_model = _uplift_from_cumulative(nt, nc, yt, yc)
    u_random = x * u_model[-1]
    u_perfect, _ = _compute_perfect_curves(
        y_arr,
        t_arr,
        x,
        cutoffs,
        float(nt[-1]),
        float(nc[-1]),
        float(yt[-1]),
        float(yc[-1]),
        w_arr,
        seed,
    )
    area_model = float(np.trapezoid(u_model - u_random, x))
    area_perfect = float(np.trapezoid(u_perfect - u_random, x))
    return float(area_model / area_perfect) if area_perfect != 0.0 else 0.0


def uplift_at_k(
    y: np.ndarray | Sequence[float],
    t: np.ndarray | Sequence[int],
    score: np.ndarray | Sequence[float],
    k: float = 0.1,
    *,
    weights: np.ndarray | Sequence[float] | None = None,
    seed: int = 42,
) -> float:
    """Compute treated-minus-control outcome rate in the top-``k`` score fraction."""
    if not (0.0 < k <= 1.0):
        raise ValueError(f"k must lie in (0, 1], got {k}.")
    y_arr, t_arr, s_arr, w_arr = _validate_inputs(y, t, score, weights=weights)
    order = _sort_descending_tie_safe(s_arr, seed=seed)
    m = max(1, int(round(float(k) * len(y_arr))))
    top_idx = order[:m]

    y_top = y_arr[top_idx]
    t_top = t_arr[top_idx].astype(np.float64, copy=False)
    c_top = 1.0 - t_top

    if w_arr is None:
        nt = float(t_top.sum())
        nc = float(c_top.sum())
        yt = float((t_top * y_top).sum())
        yc = float((c_top * y_top).sum())
    else:
        w_top = w_arr[top_idx]
        wt = w_top * t_top
        wc = w_top * c_top
        nt = float(wt.sum())
        nc = float(wc.sum())
        yt = float((wt * y_top).sum())
        yc = float((wc * y_top).sum())

    if nt <= 0.0 or nc <= 0.0:
        return float("nan")
    return float((yt / nt) - (yc / nc))


def _bin_counts_presorted_binary(
    y_sorted: np.ndarray,
    t_sorted: np.ndarray,
    cutoffs: np.ndarray,
) -> np.ndarray:
    """Count the 4 binary ``(t, y)`` states in each bin ``[cutoffs[i], cutoffs[i+1])``.

    State encoding: ``0=(t=0,y=0), 1=(t=0,y=1), 2=(t=1,y=0), 3=(t=1,y=1)``.
    Returns an integer array of shape ``(n_bins, 4)``.
    """
    n = len(y_sorted)
    n_bins = len(cutoffs) - 1
    lengths = np.diff(cutoffs)
    bin_ids = np.repeat(np.arange(n_bins, dtype=np.int32), lengths)
    y_int = y_sorted.astype(np.int8, copy=False)
    t_int = t_sorted.astype(np.int8, copy=False)
    state = (2 * t_int + y_int).astype(np.int32, copy=False)
    combined = bin_ids * 4 + state
    if len(combined) != n:
        raise RuntimeError("Internal binning mismatch.")
    return np.bincount(combined, minlength=n_bins * 4).reshape(n_bins, 4)


def _metrics_from_bin_counts_batch(
    counts: np.ndarray,
    k_bin_indices: Sequence[int] = (),
) -> dict[str, np.ndarray]:
    """Vectorized computation of Qini, AUUC, and uplift@k over a batch of bin counts.

    Parameters
    ----------
    counts:
        Array of shape ``(B, n_bins, 4)`` containing counts for states ``(00, 01, 10, 11)``.
    k_bin_indices:
        Bin boundary indices (1-based into cumulative arrays) for ``uplift@k``.
    """
    b_size, n_bins, _ = counts.shape
    nt_bins = counts[:, :, 2] + counts[:, :, 3]
    nc_bins = counts[:, :, 0] + counts[:, :, 1]
    yt_bins = counts[:, :, 3]
    yc_bins = counts[:, :, 1]

    zeros = np.zeros((b_size, 1), dtype=np.float64)
    nt = np.concatenate((zeros, np.cumsum(nt_bins, axis=1, dtype=np.float64)), axis=1)
    nc = np.concatenate((zeros, np.cumsum(nc_bins, axis=1, dtype=np.float64)), axis=1)
    yt = np.concatenate((zeros, np.cumsum(yt_bins, axis=1, dtype=np.float64)), axis=1)
    yc = np.concatenate((zeros, np.cumsum(yc_bins, axis=1, dtype=np.float64)), axis=1)

    n_tot = nt + nc
    total_mass = n_tot[:, -1:]
    x = np.where(total_mass > 0.0, n_tot / np.where(total_mass > 0.0, total_mass, 1.0), 0.0)

    q_model = _qini_from_cumulative(nt, nc, yt, yc)
    u_model = _uplift_from_cumulative(nt, nc, yt, yc)
    q_random = x * q_model[:, -1:]
    u_random = x * u_model[:, -1:]

    u_perf, q_perf = _perfect_curves_binary_analytical(
        nt[:, -1:], nc[:, -1:], yt[:, -1:], yc[:, -1:], x
    )

    q_area_m = np.trapezoid(q_model - q_random, x, axis=1)
    q_area_p = np.trapezoid(q_perf - q_random, x, axis=1)
    qini_vals = np.where(q_area_p != 0.0, q_area_m / np.where(q_area_p != 0.0, q_area_p, 1.0), 0.0)

    u_area_m = np.trapezoid(u_model - u_random, x, axis=1)
    u_area_p = np.trapezoid(u_perf - u_random, x, axis=1)
    auuc_vals = np.where(u_area_p != 0.0, u_area_m / np.where(u_area_p != 0.0, u_area_p, 1.0), 0.0)

    out: dict[str, np.ndarray] = {
        "qini_coefficient": qini_vals,
        "auuc": auuc_vals,
    }
    for idx in k_bin_indices:
        nt_k = nt[:, idx]
        nc_k = nc[:, idx]
        valid = (nt_k > 0.0) & (nc_k > 0.0)
        rate_t = yt[:, idx] / np.where(valid, nt_k, 1.0)
        rate_c = yc[:, idx] / np.where(valid, nc_k, 1.0)
        out[f"uplift_bin_{idx}"] = np.where(valid, rate_t - rate_c, np.nan)
    return out


_FAST_BIN_METRICS = {qini_coefficient, auuc, uplift_at_k}


def _summarize_bootstrap(
    samples: np.ndarray,
    *,
    ci_level: float,
    n_boot: int,
) -> dict[str, float]:
    """Summarize finite bootstrap replicates into mean, std, and percentile CI."""
    finite = samples[np.isfinite(samples)]
    if len(finite) == 0:
        raise RuntimeError("All bootstrap replicates produced non-finite values.")
    alpha = 1.0 - ci_level
    ci_low, ci_high = np.quantile(finite, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "n_boot": int(n_boot),
        "n_valid_boot": int(len(finite)),
        "ci_level": float(ci_level),
    }


def bootstrap_ci(
    metric_fn: Callable[..., float],
    y: np.ndarray | Sequence[float],
    t: np.ndarray | Sequence[int],
    score: np.ndarray | Sequence[float],
    *,
    n_boot: int = 200,
    ci_level: float = 0.95,
    seed: int = 42,
    chunk_size: int | None = None,
    **metric_kwargs: Any,
) -> dict[str, float]:
    """Compute a Poisson(1) bootstrap mean and percentile confidence interval.

    For the built-in binary-outcome metrics (``qini_coefficient``, ``auuc``, ``uplift_at_k``),
    uses the exact additivity of independent Poisson(1) weights within pre-sorted quantile
    bins (``sum_{i in bin} Poisson(1) == Poisson(bin_count)``), enabling 200 replicates on
    14M rows in under a second. For general ``metric_fn`` callables or non-binary outcomes,
    generates chunked per-row ``Poisson(1)`` weight arrays bounded in memory and passes
    ``weights=...`` to ``metric_fn``.
    """
    if n_boot < 2:
        raise ValueError(f"n_boot must be >= 2, got {n_boot}.")
    if not (0.0 < ci_level < 1.0):
        raise ValueError(f"ci_level must lie in (0, 1), got {ci_level}.")

    y_arr, t_arr, s_arr, _ = _validate_inputs(y, t, score)
    n = len(y_arr)
    is_binary_y = bool(np.all((y_arr == 0.0) | (y_arr == 1.0)))

    # Fast exact bin-collapsed Poisson path for built-in binary-outcome metrics.
    if metric_fn in _FAST_BIN_METRICS and is_binary_y:
        sort_seed = int(metric_kwargs.get("seed", 42))
        order = _sort_descending_tie_safe(s_arr, seed=sort_seed)
        y_s = y_arr[order]
        t_s = t_arr[order]

        if metric_fn is uplift_at_k:
            k_val = float(metric_kwargs.get("k", 0.1))
            if not (0.0 < k_val <= 1.0):
                raise ValueError(f"k must lie in (0, 1], got {k_val}.")
            m = max(1, int(round(k_val * n)))
            cutoffs = (
                np.array([0, m, n], dtype=np.int64) if m < n else np.array([0, n], dtype=np.int64)
            )
            base_counts = _bin_counts_presorted_binary(y_s, t_s, cutoffs)
            rng = np.random.default_rng(seed)
            boot_counts = rng.poisson(base_counts[None, :, :], size=(n_boot, len(cutoffs) - 1, 4))
            res = _metrics_from_bin_counts_batch(boot_counts, k_bin_indices=(1,))
            return _summarize_bootstrap(res["uplift_bin_1"], ci_level=ci_level, n_boot=n_boot)

        n_points = int(metric_kwargs.get("n_points", 100))
        cutoffs = _make_cutoffs(n, n_points)
        base_counts = _bin_counts_presorted_binary(y_s, t_s, cutoffs)
        rng = np.random.default_rng(seed)
        boot_counts = rng.poisson(base_counts[None, :, :], size=(n_boot, len(cutoffs) - 1, 4))
        res = _metrics_from_bin_counts_batch(boot_counts)
        key = "qini_coefficient" if metric_fn is qini_coefficient else "auuc"
        return _summarize_bootstrap(res[key], ci_level=ci_level, n_boot=n_boot)

    # General memory-safe chunked per-row Poisson(1) bootstrap path.
    if chunk_size is None:
        # Cap each chunk's weight matrix at ~200 MB (25M float64/int64 entries).
        max_entries = 25_000_000
        eff_chunk = max(1, min(n_boot, max_entries // n))
    else:
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
        eff_chunk = int(chunk_size)

    rng = np.random.default_rng(seed)
    samples = np.empty(n_boot, dtype=np.float64)
    idx = 0
    while idx < n_boot:
        b = min(eff_chunk, n_boot - idx)
        weights_chunk = rng.poisson(1.0, size=(b, n)).astype(np.float64, copy=False)
        for j in range(b):
            samples[idx + j] = float(
                metric_fn(y_arr, t_arr, s_arr, weights=weights_chunk[j], **metric_kwargs)
            )
        idx += b

    return _summarize_bootstrap(samples, ci_level=ci_level, n_boot=n_boot)


def evaluate_model_with_ci(
    y: np.ndarray | Sequence[float],
    t: np.ndarray | Sequence[int],
    score: np.ndarray | Sequence[float],
    *,
    n_points: int = 100,
    k_values: Sequence[float] = (0.1, 0.2, 0.3),
    n_boot: int = 200,
    ci_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute curves, point metrics, and Poisson-bootstrap CIs in a single sort pass.

    Evaluates ``qini_coefficient``, ``auuc``, and ``uplift_at_k`` for each ``k`` in
    ``k_values`` simultaneously, returning JSON-serializable metric dicts and curve arrays.
    """
    y_arr, t_arr, s_arr, _ = _validate_inputs(y, t, score)
    n = len(y_arr)
    is_binary_y = bool(np.all((y_arr == 0.0) | (y_arr == 1.0)))
    if not is_binary_y:
        raise ValueError("evaluate_model_with_ci expects binary outcomes y in {0, 1}.")

    order = _sort_descending_tie_safe(s_arr, seed=seed)
    y_s = y_arr[order]
    t_s = t_arr[order]

    # Build grid cutoffs including any k_values cutoffs so one binning pass handles all metrics.
    base_cutoffs = _make_cutoffs(n, n_points)
    extra_cutoffs = [max(1, min(n, int(round(float(k) * n)))) for k in k_values]
    all_cutoffs = np.unique(np.concatenate((base_cutoffs, np.array(extra_cutoffs, dtype=np.int64))))

    # Point curves on the regular n_points grid (for plotting and point Qini/AUUC).
    x_grid, nt, nc, yt, yc = _cumulative_arm_stats_presorted(y_s, t_s, base_cutoffs)
    u_curve = _uplift_from_cumulative(nt, nc, yt, yc)
    q_curve = _qini_from_cumulative(nt, nc, yt, yc)
    u_rand = x_grid * u_curve[-1]
    q_rand = x_grid * q_curve[-1]
    u_perf, q_perf = _perfect_curves_binary_analytical(
        float(nt[-1]), float(nc[-1]), float(yt[-1]), float(yc[-1]), x_grid
    )

    q_area_p = float(np.trapezoid(q_perf - q_rand, x_grid))
    q_point = float(np.trapezoid(q_curve - q_rand, x_grid) / q_area_p) if q_area_p != 0.0 else 0.0
    u_area_p = float(np.trapezoid(u_perf - u_rand, x_grid))
    u_point = float(np.trapezoid(u_curve - u_rand, x_grid) / u_area_p) if u_area_p != 0.0 else 0.0

    # Point uplift@k on exact top-k cutoffs.
    k_points: dict[float, float] = {}
    k_bin_indices: list[int] = []
    for k in k_values:
        k_f = float(k)
        m = max(1, min(n, int(round(k_f * n))))
        bin_idx = int(np.searchsorted(all_cutoffs, m))
        k_bin_indices.append(bin_idx)
        # Compute point estimate from sorted prefix [:m]
        t_top = t_s[:m].astype(np.float64, copy=False)
        c_top = 1.0 - t_top
        nt_k = float(t_top.sum())
        nc_k = float(c_top.sum())
        if nt_k > 0.0 and nc_k > 0.0:
            yt_k = float((t_top * y_s[:m]).sum())
            yc_k = float((c_top * y_s[:m]).sum())
            k_points[k_f] = (yt_k / nt_k) - (yc_k / nc_k)
        else:
            k_points[k_f] = float("nan")

    # Vectorized bin-collapsed Poisson bootstrap across all metrics at once.
    base_counts_curve = _bin_counts_presorted_binary(y_s, t_s, base_cutoffs)
    rng = np.random.default_rng(seed)
    boot_counts_curve = rng.poisson(
        base_counts_curve[None, :, :], size=(n_boot, len(base_cutoffs) - 1, 4)
    )
    curve_boot = _metrics_from_bin_counts_batch(boot_counts_curve)

    # Check if all k cutoffs already lie on base_cutoffs (e.g. 0.1, 0.2, 0.3 on n_points=100).
    k_on_base = all(int(round(float(k) * n)) in set(base_cutoffs.tolist()) for k in k_values)
    if k_on_base:
        base_k_indices = [
            int(np.searchsorted(base_cutoffs, int(round(float(k) * n)))) for k in k_values
        ]
        k_boot = _metrics_from_bin_counts_batch(boot_counts_curve, k_bin_indices=base_k_indices)
        k_lookup = {
            float(k): k_boot[f"uplift_bin_{idx}"]
            for k, idx in zip(k_values, base_k_indices, strict=True)
        }
    else:
        base_counts_all = _bin_counts_presorted_binary(y_s, t_s, all_cutoffs)
        boot_counts_all = rng.poisson(
            base_counts_all[None, :, :], size=(n_boot, len(all_cutoffs) - 1, 4)
        )
        k_boot = _metrics_from_bin_counts_batch(boot_counts_all, k_bin_indices=k_bin_indices)
        k_lookup = {
            float(k): k_boot[f"uplift_bin_{idx}"]
            for k, idx in zip(k_values, k_bin_indices, strict=True)
        }

    qini_ci = _summarize_bootstrap(curve_boot["qini_coefficient"], ci_level=ci_level, n_boot=n_boot)
    auuc_ci = _summarize_bootstrap(curve_boot["auuc"], ci_level=ci_level, n_boot=n_boot)

    metrics_out: dict[str, dict[str, float]] = {
        "qini_coefficient": {"estimate": q_point, **qini_ci},
        "auuc": {"estimate": u_point, **auuc_ci},
    }
    for k in k_values:
        k_f = float(k)
        pct_label = int(round(k_f * 100))
        k_ci = _summarize_bootstrap(k_lookup[k_f], ci_level=ci_level, n_boot=n_boot)
        metrics_out[f"uplift_at_{pct_label}"] = {"estimate": k_points[k_f], **k_ci}

    return {
        "metrics": metrics_out,
        "curves": {
            "fractions": [float(v) for v in x_grid],
            "uplift_gain": [float(v) for v in u_curve],
            "uplift_random": [float(v) for v in u_rand],
            "qini_gain": [float(v) for v in q_curve],
            "qini_random": [float(v) for v in q_rand],
        },
    }


def paired_bootstrap_diff(
    y: np.ndarray | Sequence[float],
    t: np.ndarray | Sequence[int],
    scores_by_model: Mapping[str, np.ndarray | Sequence[float]],
    reference: str,
    *,
    n_points: int = 100,
    n_boot: int = 200,
    ci_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare Qini coefficients against a reference model using shared Poisson(1) weights.

    Every bootstrap replicate draws a single length-``N`` ``Poisson(1)`` weight vector and
    applies it simultaneously to every model's pre-binned sort order, pairing evaluation
    noise across models. Note that this captures evaluation-sample variance only, holding
    out-of-fold model predictions fixed.
    """
    if not scores_by_model:
        raise ValueError("scores_by_model must be non-empty.")
    if reference not in scores_by_model:
        raise ValueError(f"reference {reference!r} not found in scores_by_model.")
    if n_boot < 2:
        raise ValueError(f"n_boot must be >= 2, got {n_boot}.")
    if not (0.0 < ci_level < 1.0):
        raise ValueError(f"ci_level must lie in (0, 1), got {ci_level}.")

    y_arr, t_arr, ref_s, _ = _validate_inputs(y, t, scores_by_model[reference])
    n = len(y_arr)
    if not bool(np.all((y_arr == 0.0) | (y_arr == 1.0))):
        raise ValueError("paired_bootstrap_diff expects binary outcomes y in {0, 1}.")

    validated_scores: dict[str, np.ndarray] = {reference: ref_s}
    for name, raw_score in scores_by_model.items():
        if name == reference:
            continue
        s_arr = np.asarray(raw_score)
        if s_arr.ndim != 1 or s_arr.shape[0] != n:
            raise ValueError(
                f"Score length mismatch for {name!r}: expected ({n},), got {s_arr.shape}."
            )
        if not np.all(np.isfinite(s_arr)):
            raise ValueError(f"Score for {name!r} contains NaN or Inf values.")
        validated_scores[name] = s_arr

    cutoffs = _make_cutoffs(n, n_points)
    n_bins = len(cutoffs) - 1
    lengths = np.diff(cutoffs)
    comb_dtype = np.uint16 if n_bins * 4 <= 65535 else np.int32
    bin_id_sorted = np.repeat(np.arange(n_bins, dtype=comb_dtype), lengths)
    state = (2 * t_arr.astype(np.int8, copy=False) + y_arr.astype(np.int8, copy=False)).astype(
        comb_dtype, copy=False
    )

    combined_by_model: dict[str, np.ndarray] = {}
    point_qini: dict[str, float] = {}
    for name, s_arr in validated_scores.items():
        order = _sort_descending_tie_safe(s_arr, seed=seed)
        base_counts = _bin_counts_presorted_binary(y_arr[order], t_arr[order], cutoffs)
        point_qini[name] = float(
            _metrics_from_bin_counts_batch(base_counts[None, :, :])["qini_coefficient"][0]
        )
        bin_orig = np.empty(n, dtype=comb_dtype)
        bin_orig[order] = bin_id_sorted
        combined_by_model[name] = (bin_orig * comb_dtype(4) + state).astype(comb_dtype, copy=False)

    rng = np.random.default_rng(seed)
    boot_counts: dict[str, np.ndarray] = {
        name: np.empty((n_boot, n_bins, 4), dtype=np.float64) for name in validated_scores
    }
    for b in range(n_boot):
        w = rng.poisson(1.0, size=n).astype(np.float64, copy=False)
        for name, comb in combined_by_model.items():
            boot_counts[name][b] = np.bincount(comb, weights=w, minlength=n_bins * 4).reshape(
                n_bins, 4
            )

    qini_boot: dict[str, np.ndarray] = {
        name: _metrics_from_bin_counts_batch(counts)["qini_coefficient"]
        for name, counts in boot_counts.items()
    }
    ref_boot = qini_boot[reference]
    ref_point = point_qini[reference]

    comparisons: dict[str, dict[str, float]] = {}
    for name in validated_scores:
        if name == reference:
            continue
        diffs = qini_boot[name] - ref_boot
        summary = _summarize_bootstrap(diffs, ci_level=ci_level, n_boot=n_boot)
        finite_diffs = diffs[np.isfinite(diffs)]
        comparisons[name] = {
            "estimate": float(point_qini[name] - ref_point),
            "model_qini": float(point_qini[name]),
            "reference_qini": float(ref_point),
            **summary,
            "share_gt_zero": float(np.mean(finite_diffs > 0.0)),
        }

    return {
        "reference": reference,
        "reference_qini": float(ref_point),
        "n_boot": int(n_boot),
        "ci_level": float(ci_level),
        "n_points": int(n_points),
        "models_qini": point_qini,
        "comparisons": comparisons,
    }
