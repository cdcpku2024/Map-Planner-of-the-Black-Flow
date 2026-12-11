"""Shared statistical inference utilities for the Blackflow Sea v2 project.

Provides map-clustered inference primitives shared across members A, B, C, and D:
  - load_balanced_results: read wide CSV into balanced (N, T, K) arrays
  - make_cluster_indices: generate (n_boot, N) whole-map bootstrap index matrix
  - map_cluster_bootstrap: whole-map cluster bootstrap (supports scalar or dict stats)
  - crn_variance_reduction: paired vs unpaired variance and variance reduction rate
  - paired_map_test: map-level paired t-test + cluster bootstrap CI
  - pairwise_strategy_tests: all-pairs CRN tests with Holm and BH corrections
  - holm_adjust / bh_adjust / t_interval / percentile_ci / boot_p_value

No simulator modules are imported; only numpy, scipy, and stdlib are required.
"""

from __future__ import annotations

import csv
import math
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats


DEFAULT_BOOT_DRAWS = 4000
DEFAULT_SEED = 20261208


def load_balanced_results(
    csv_path: str,
    strategy_cols: Optional[Sequence[str]] = None,
    map_col: str = "map_id",
    rep_col: str = "event_seed",
) -> Tuple[List[int], List[str], np.ndarray]:
    """Load a balanced wide evaluation table into shape (N_maps, T_reps, K_strats)."""
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty CSV file: {csv_path}")

    header = list(rows[0].keys())
    if map_col not in header or rep_col not in header:
        raise ValueError(f"Missing '{map_col}' or '{rep_col}' in {csv_path}")

    if strategy_cols is None:
        excluded = {map_col, rep_col, "map_seed", "oracle_violation"}
        strategies = [
            c for c in header
            if c not in excluded and not c.startswith("success_")
            and c not in {"map_quality", "map_quality_q1", "q_se", "event_luck", "tier"}
        ]
    else:
        strategies = [s.strip() for s in strategy_cols if s.strip()]
        missing = [s for s in strategies if s not in header]
        if missing:
            raise ValueError(f"Strategy columns missing from {csv_path}: {missing}")

    map_ids = sorted({int(r[map_col]) for r in rows})
    rep_ids = sorted({int(r[rep_col]) for r in rows})
    m_idx = {m: i for i, m in enumerate(map_ids)}
    r_idx = {r: t for t, r in enumerate(rep_ids)}

    Y = np.full((len(map_ids), len(rep_ids), len(strategies)), np.nan, dtype=float)
    for row in rows:
        i = m_idx[int(row[map_col])]
        t = r_idx[int(row[rep_col])]
        for k, s in enumerate(strategies):
            Y[i, t, k] = float(row[s])

    if np.isnan(Y).any():
        raise ValueError(f"Unbalanced panel detected in {csv_path}")
    return map_ids, strategies, Y


def holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values (controls FWER)."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return p.copy()
    order = np.argsort(p)
    adjusted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def bh_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg step-up adjusted p-values (controls FDR)."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return p.copy()
    order = np.argsort(p)
    sorted_p = p[order]
    raw = sorted_p * m / np.arange(1, m + 1)
    monotone = np.minimum.accumulate(raw[::-1])[::-1]
    adjusted = np.empty(m, dtype=float)
    adjusted[order] = np.minimum(1.0, monotone)
    return adjusted


def t_interval(values: Sequence[float], level: float = 0.95) -> Tuple[float, float, float, float]:
    """Return (mean, half_width, ci_low, ci_high) using Student-t(df=n-1)."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    mean = float(np.mean(arr))
    if n < 2:
        return mean, 0.0, mean, mean
    alpha = 1.0 - level
    half = float(stats.t.ppf(1.0 - alpha / 2.0, n - 1) * np.std(arr, ddof=1) / math.sqrt(n))
    return mean, half, mean - half, mean + half


def percentile_ci(draws: Sequence[float], level: float = 0.95) -> Tuple[float, float]:
    """Return (ci_low, ci_high) percentile confidence interval."""
    arr = np.asarray(draws, dtype=float)
    lo = (1.0 - level) / 2.0
    return float(np.quantile(arr, lo)), float(np.quantile(arr, 1.0 - lo))


def boot_p_value(draws: Sequence[float], null_value: float = 0.0) -> float:
    """Two-sided bootstrap p-value against null_value."""
    arr = np.asarray(draws, dtype=float)
    return float(min(1.0, 2.0 * min(np.mean(arr <= null_value), np.mean(arr >= null_value))))


def make_cluster_indices(
    n_maps: int,
    n_boot: int = DEFAULT_BOOT_DRAWS,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Generate (n_boot, n_maps) whole-map bootstrap indices (aligned with §3.1)."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_maps, size=(n_boot, n_maps))


def map_cluster_bootstrap(
    data: np.ndarray,
    stat_fn: Callable[[np.ndarray], Union[float, Dict[str, float]]],
    n_boot: int = DEFAULT_BOOT_DRAWS,
    seed: int = DEFAULT_SEED,
    level: float = 0.95,
    idx: Optional[np.ndarray] = None,
) -> Dict:
    """Whole-map cluster bootstrap along axis 0 of `data`.

    Parameters
    ----------
    data : np.ndarray
        Array whose first axis indexes independent maps (length N).
    stat_fn : callable
        Takes a slice `data_sample` with shape (N, ...) and returns either a
        float or a dict mapping metric names to floats. For quantile-defined
        quantities (e.g., quartile splits or W_s(alpha)), recompute the
        quantile thresholds inside `stat_fn` on each bootstrap draw (aligned
        with quality_analysis.py).
    idx : np.ndarray, optional
        Pre-sampled integer index matrix of shape (n_boot, N) for sharing
        bootstrap draws across multiple analyses.
    """
    n_maps = data.shape[0]
    if idx is None:
        idx = make_cluster_indices(n_maps, n_boot=n_boot, seed=seed)
    else:
        n_boot = idx.shape[0]

    point = stat_fn(data)
    scalar_mode = not isinstance(point, dict)
    if scalar_mode:
        point_dict = {"value": float(point)}
    else:
        point_dict = {k: float(v) for k, v in point.items()}

    keys = list(point_dict.keys())
    draws_by_key: Dict[str, np.ndarray] = {k: np.empty(n_boot, dtype=float) for k in keys}

    for b in range(n_boot):
        res = stat_fn(data[idx[b]])
        if scalar_mode:
            draws_by_key["value"][b] = float(res)
        else:
            for k in keys:
                draws_by_key[k][b] = float(res[k])

    summary: Dict[str, Dict[str, float]] = {}
    for k in keys:
        d = draws_by_key[k]
        finite = d[np.isfinite(d)]
        ci_low, ci_high = percentile_ci(finite, level=level) if len(finite) > 0 else (float("nan"), float("nan"))
        summary[k] = {
            "estimate": point_dict[k],
            "se": float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0,
            "ci_low": ci_low,
            "ci_high": ci_high,
        }

    if scalar_mode:
        out = dict(summary["value"])
        out["draws"] = draws_by_key["value"]
        return out
    return {"metrics": summary, "draws": draws_by_key, "n_boot": n_boot}


def crn_variance_reduction(y_a: np.ndarray, y_b: np.ndarray) -> Dict[str, float]:
    """Compare map-level paired CRN variance against unpaired independent variance."""
    a_map = np.asarray(y_a, dtype=float).mean(axis=1)
    b_map = np.asarray(y_b, dtype=float).mean(axis=1)
    n_maps = len(a_map)
    diff = a_map - b_map
    var_paired = float(np.var(diff, ddof=1))
    var_unpaired = float(np.var(a_map, ddof=1) + np.var(b_map, ddof=1))
    se_paired = math.sqrt(var_paired / n_maps)
    se_unpaired = math.sqrt(var_unpaired / n_maps)
    vr = 1.0 - var_paired / var_unpaired if var_unpaired > 0 else 0.0
    eff_mult = var_unpaired / var_paired if var_paired > 0 else float("inf")
    return {
        "var_paired": var_paired,
        "var_unpaired": var_unpaired,
        "se_paired": se_paired,
        "se_unpaired": se_unpaired,
        "var_reduction": vr,
        "effective_sample_multiplier": eff_mult,
    }


def paired_map_test(
    y_a: np.ndarray,
    y_b: np.ndarray,
    n_boot: int = DEFAULT_BOOT_DRAWS,
    seed: int = DEFAULT_SEED,
    level: float = 0.95,
    idx: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Map-level CRN paired t-test and cluster bootstrap CI for E[R_a - R_b]."""
    a_map = np.asarray(y_a, dtype=float).mean(axis=1)
    b_map = np.asarray(y_b, dtype=float).mean(axis=1)
    diff = a_map - b_map
    n_maps = len(diff)

    mean_diff, half, t_ci_low, t_ci_high = t_interval(diff, level=level)
    se_paired = float(np.std(diff, ddof=1) / math.sqrt(n_maps))
    t_stat = mean_diff / se_paired if se_paired > 0 else 0.0
    p_t = float(2.0 * stats.t.sf(abs(t_stat), df=n_maps - 1))

    if idx is None:
        idx = make_cluster_indices(n_maps, n_boot=n_boot, seed=seed)
    boot_means = diff[idx].mean(axis=1)
    boot_ci_low, boot_ci_high = percentile_ci(boot_means, level=level)
    p_boot = boot_p_value(boot_means, null_value=0.0)

    vr_info = crn_variance_reduction(y_a, y_b)
    return {
        "n_maps": int(n_maps),
        "mean_diff": mean_diff,
        "se_paired": se_paired,
        "se_unpaired": vr_info["se_unpaired"],
        "var_reduction": vr_info["var_reduction"],
        "effective_sample_multiplier": vr_info["effective_sample_multiplier"],
        "t_stat": t_stat,
        "df": int(n_maps - 1),
        "p_t": p_t,
        "t_ci_low": t_ci_low,
        "t_ci_high": t_ci_high,
        "boot_ci_low": boot_ci_low,
        "boot_ci_high": boot_ci_high,
        "p_boot": p_boot,
    }


def pairwise_strategy_tests(
    Y: np.ndarray,
    strategy_names: Sequence[str],
    n_boot: int = DEFAULT_BOOT_DRAWS,
    seed: int = DEFAULT_SEED,
    level: float = 0.95,
    alpha: float = 0.05,
) -> List[Dict]:
    """Run all K*(K-1)/2 map-level CRN paired tests with Holm and BH corrections."""
    n_maps, _, n_strats = Y.shape
    if len(strategy_names) != n_strats:
        raise ValueError("strategy_names length must match Y.shape[2]")

    idx = make_cluster_indices(n_maps, n_boot=n_boot, seed=seed)

    rows: List[Dict] = []
    for i in range(n_strats):
        for j in range(i + 1, n_strats):
            res = paired_map_test(
                Y[:, :, i],
                Y[:, :, j],
                n_boot=n_boot,
                seed=seed,
                level=level,
                idx=idx,
            )
            res["strategy_a"] = strategy_names[i]
            res["strategy_b"] = strategy_names[j]
            rows.append(res)

    p_t_raw = [r["p_t"] for r in rows]
    p_boot_raw = [r["p_boot"] for r in rows]
    p_t_holm = holm_adjust(p_t_raw)
    p_t_bh = bh_adjust(p_t_raw)
    p_boot_holm = holm_adjust(p_boot_raw)
    p_boot_bh = bh_adjust(p_boot_raw)

    for k, r in enumerate(rows):
        r["p_t_holm"] = float(p_t_holm[k])
        r["p_t_bh"] = float(p_t_bh[k])
        r["p_boot_holm"] = float(p_boot_holm[k])
        r["p_boot_bh"] = float(p_boot_bh[k])
        r["sig_holm_05"] = bool(r["p_t_holm"] < alpha)
    return rows


if __name__ == "__main__":
    # Self-test for shared inference primitives
    adj = holm_adjust([0.01, 0.04, 0.03, 0.20])
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.20]), f"Unexpected Holm output: {adj}"

    rng = np.random.default_rng(42)
    base = rng.normal(10.0, 2.0, size=(50, 10))
    ya = base + rng.normal(0.5, 0.2, size=(50, 10))
    yb = base + rng.normal(0.0, 0.2, size=(50, 10))
    pt = paired_map_test(ya, yb, n_boot=500, seed=123)
    assert pt["var_reduction"] > 0.90, f"Expected high CRN variance reduction, got {pt['var_reduction']}"
    assert pt["p_t"] < 1e-10

    boot1 = map_cluster_bootstrap(ya, lambda x: {"m": float(x.mean())}, n_boot=300, seed=99)
    boot2 = map_cluster_bootstrap(ya, lambda x: {"m": float(x.mean())}, n_boot=300, seed=99)
    assert boot1["metrics"]["m"]["ci_low"] == boot2["metrics"]["m"]["ci_low"]

    idx_check = make_cluster_indices(150, 4000, 20261208)
    expected_idx = np.random.default_rng(20261208).integers(0, 150, size=(4000, 150))
    assert np.array_equal(idx_check, expected_idx)
    print("shared_inference.py self-test passed.")
