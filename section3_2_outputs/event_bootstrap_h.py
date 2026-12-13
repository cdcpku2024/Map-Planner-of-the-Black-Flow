"""Within-map event bootstrap for eta_S and h(x).

For each map, resample its T event seeds with replacement.  All strategies in a
map share the same resampled events, preserving the CRN pairing.  Recompute
V_S, V_U and eta_S on every draw, then propagate the draws to the seven Q bins
and to the linear/quadratic h(x) models.

This isolates finite-T uncertainty.  It is a separate sensitivity from the
map-cluster bootstrap in h_curve_analysis.py, which holds the 20 events fixed.
"""

import argparse
import csv
import json
import math
import os
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "PingFang SC", "Arial Unicode MS",
    "Noto Sans CJK SC", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

POOLS = [
    (
        "5pool",
        "5 策略池（含固定路线）",
        ["ce_conservative", "ce_balanced", "ce_aggressive", "fixed", "greedy"],
        "sim_v2_one_layer/per_map_metrics.csv",
    ),
    (
        "4pool",
        "4 策略池（仅自适应策略）",
        ["ce_conservative", "ce_balanced", "ce_aggressive", "greedy"],
        "section3_2_outputs/per_map_metrics_pool4.csv",
    ),
]


def read_csv(path: str) -> List[Dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_q(q_path: str) -> Dict[int, float]:
    return {int(r["map_id"]): float(r["Q"]) for r in read_csv(q_path)}


def load_metrics(path: str) -> Dict[int, Dict[str, str]]:
    return {int(r["map_id"]): r for r in read_csv(path)}


def load_eval(results_path: str, strategies: List[str]) -> Tuple[List[int], List[np.ndarray]]:
    by_map: Dict[int, List[Dict[str, str]]] = defaultdict(list)
    for row in read_csv(results_path):
        by_map[int(row["map_id"])].append(row)

    maps = sorted(by_map)
    arrays = []
    n_events = None
    for m in maps:
        rows = sorted(by_map[m], key=lambda r: int(r["event_seed"]))
        if n_events is None:
            n_events = len(rows)
        if len(rows) != n_events:
            raise ValueError(f"map {m} has {len(rows)} events, expected {n_events}")
        arrays.append(np.array([[float(r[s]) for s in strategies] for r in rows], dtype=float))
    return maps, arrays


def equal_count_groups(Q: np.ndarray, n_bins: int) -> List[np.ndarray]:
    return np.array_split(np.argsort(Q, kind="mergesort"), n_bins)


def bootstrap_eta(y: np.ndarray, n_draws: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return V_S, V_U, eta and validity for each resampled event set."""
    T, K = y.shape
    idx = rng.integers(0, T, size=(n_draws, T))
    yb = y[idx]
    mu = yb.mean(axis=1)
    centered = yb - mu[:, None, :]

    s2_j = np.sum(centered**2, axis=1) / (T - 1)
    s2_sum = np.sum(centered.sum(axis=2) ** 2, axis=1) / (T - 1)
    v_u = s2_j.mean(axis=1)
    v_s = (
        np.sum((mu - mu.mean(axis=1, keepdims=True)) ** 2, axis=1) / K
        - (s2_j.sum(axis=1) - s2_sum / K) / (K * T)
    )
    denom = v_s + v_u
    valid = denom > 0
    eta = np.full(n_draws, np.nan)
    eta[valid] = v_s[valid] / denom[valid]
    return v_s, v_u, eta, valid


def fit_quadratic_bootstrap(
    eta_boot: np.ndarray, Q: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_draws = eta_boot.shape[0]
    x = Q - Q.mean()
    Xlin = np.column_stack([np.ones(len(x)), x])
    Xquad = np.column_stack([np.ones(len(x)), x, x**2])
    beta_lin = np.full((n_draws, 2), np.nan)
    beta_quad = np.full((n_draws, 3), np.nan)

    for b in range(n_draws):
        y = eta_boot[b]
        mask = np.isfinite(y)
        if mask.sum() < 3:
            continue
        beta_lin[b] = np.linalg.lstsq(Xlin[mask], y[mask], rcond=None)[0]
        beta_quad[b] = np.linalg.lstsq(Xquad[mask], y[mask], rcond=None)[0]
    return beta_lin, beta_quad, Xlin


def safe_percentile(values: np.ndarray, qs=(2.5, 97.5)) -> Tuple[float, float]:
    vals = values[np.isfinite(values)]
    if len(vals) == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(vals, qs)
    return float(lo), float(hi)


def summarize_pool(
    name: str,
    label: str,
    maps: List[int],
    arrays: List[np.ndarray],
    eta_hat: np.ndarray,
    vs_hat: np.ndarray,
    vu_hat: np.ndarray,
    Q: np.ndarray,
    n_draws: int,
    seed: int,
    n_bins: int,
) -> Dict:
    rng = np.random.default_rng(seed)
    T = arrays[0].shape[0]
    K = arrays[0].shape[1]
    n = len(maps)

    eta_boot = np.full((n_draws, n), np.nan)
    vs_boot = np.full((n_draws, n), np.nan)
    vu_boot = np.full((n_draws, n), np.nan)
    valid_boot = np.zeros((n_draws, n), dtype=bool)

    for i, y in enumerate(arrays):
        vs, vu, eta, valid = bootstrap_eta(y, n_draws, rng)
        vs_boot[:, i] = vs
        vu_boot[:, i] = vu
        eta_boot[:, i] = eta
        valid_boot[:, i] = valid

    map_rows = []
    for i, m in enumerate(maps):
        eta_vals = eta_boot[:, i]
        valid = valid_boot[:, i]
        finite = np.isfinite(eta_vals)
        eta_lo, eta_hi = safe_percentile(eta_vals)
        vs_vals = vs_boot[:, i]
        vu_vals = vu_boot[:, i]
        map_rows.append({
            "pool": name,
            "map_id": m,
            "Q": round(float(Q[i]), 4),
            "VS_hat": round(float(vs_hat[i]), 4),
            "VU_hat": round(float(vu_hat[i]), 4),
            "eta_hat": round(float(eta_hat[i]), 4),
            "VS_event_mean": round(float(np.nanmean(vs_vals)), 4),
            "VS_event_sd": round(float(np.nanstd(vs_vals, ddof=1)), 4),
            "prob_VS_negative": round(float(np.mean(vs_vals < 0)), 4),
            "VU_event_mean": round(float(np.nanmean(vu_vals)), 4),
            "VU_event_sd": round(float(np.nanstd(vu_vals, ddof=1)), 4),
            "eta_event_mean": round(float(np.nanmean(eta_vals)), 4) if finite.any() else "",
            "eta_event_sd": round(float(np.nanstd(eta_vals, ddof=1)), 4) if finite.sum() > 1 else "",
            "eta_event_q025": round(eta_lo, 4) if math.isfinite(eta_lo) else "",
            "eta_event_q975": round(eta_hi, 4) if math.isfinite(eta_hi) else "",
            "prob_eta_negative": round(float(np.mean(eta_vals[finite] < 0)), 4) if finite.any() else "",
            "prob_eta_undefined": round(float(1.0 - valid.mean()), 4),
        })

    groups = equal_count_groups(Q, n_bins)
    bin_means = np.full((n_draws, n_bins), np.nan)
    for j, idx in enumerate(groups):
        bin_means[:, j] = np.nanmean(eta_boot[:, idx], axis=1)

    q_centers = np.array([Q[idx].mean() for idx in groups])
    point_h = np.array([np.nanmean(eta_hat[idx]) for idx in groups])
    bin_rows = []
    for j, idx in enumerate(groups):
        vals = bin_means[:, j]
        finite = np.isfinite(vals)
        lo, hi = safe_percentile(vals)
        bin_rows.append({
            "pool": name,
            "bin": j,
            "q_mean": round(float(q_centers[j]), 4),
            "n_maps": int(len(idx)),
            "h_point": round(float(point_h[j]), 4),
            "event_mean": round(float(np.nanmean(vals)), 4) if finite.any() else "",
            "event_sd": round(float(np.nanstd(vals, ddof=1)), 4) if finite.sum() > 1 else "",
            "event_ci95_lo": round(lo, 4) if math.isfinite(lo) else "",
            "event_ci95_hi": round(hi, 4) if math.isfinite(hi) else "",
        })

    beta_lin, beta_quad, Xlin = fit_quadratic_bootstrap(eta_boot, Q)
    x = Q - Q.mean()
    Xquad = np.column_stack([np.ones(len(x)), x, x**2])
    full_lin = np.linalg.lstsq(Xlin, eta_hat, rcond=None)[0]
    full_quad = np.linalg.lstsq(Xquad, eta_hat, rcond=None)[0]

    model_rows = []
    names_lin = ["intercept", "Q_centered"]
    names_quad = ["intercept", "Q_centered", "Q_centered^2"]
    for term, full_b, boot_b in zip(names_lin, full_lin, beta_lin.T):
        lo, hi = safe_percentile(boot_b)
        model_rows.append({
            "pool": name,
            "model": "linear",
            "term": term,
            "estimate_full": round(float(full_b), 4),
            "event_mean": round(float(np.nanmean(boot_b)), 4),
            "event_sd": round(float(np.nanstd(boot_b, ddof=1)), 4),
            "event_ci95_lo": round(lo, 4) if math.isfinite(lo) else "",
            "event_ci95_hi": round(hi, 4) if math.isfinite(hi) else "",
        })
    for term, full_b, boot_b in zip(names_quad, full_quad, beta_quad.T):
        lo, hi = safe_percentile(boot_b)
        model_rows.append({
            "pool": name,
            "model": "quadratic",
            "term": term,
            "estimate_full": round(float(full_b), 4),
            "event_mean": round(float(np.nanmean(boot_b)), 4),
            "event_sd": round(float(np.nanstd(boot_b, ddof=1)), 4),
            "event_ci95_lo": round(lo, 4) if math.isfinite(lo) else "",
            "event_ci95_hi": round(hi, 4) if math.isfinite(hi) else "",
        })

    b2 = beta_quad[:, 2]
    b2_lo, b2_hi = safe_percentile(b2)
    turn = np.full(n_draws, np.nan)
    concave = np.isfinite(b2) & (b2 < 0)
    turn[concave] = Q.mean() - beta_quad[concave, 1] / (2 * beta_quad[concave, 2])
    turn_lo, turn_hi = safe_percentile(turn)
    turn_in_range = (turn >= Q.min()) & (turn <= Q.max())
    turn_in_range_share = float(np.nanmean(turn_in_range[concave])) if concave.any() else float("nan")

    peak_bin = int(np.nanargmax(point_h))
    peak_ok = np.isfinite(bin_means[:, peak_bin]) & np.isfinite(bin_means[:, -1])
    peak_above_last = bin_means[peak_ok, peak_bin] > bin_means[peak_ok, -1]
    prob_peak_above_last = float(np.mean(peak_above_last)) if len(peak_above_last) else float("nan")

    eta_event_sd = np.array([
        np.nanstd(eta_boot[:, i], ddof=1) if np.isfinite(eta_boot[:, i]).sum() > 1 else np.nan
        for i in range(n)
    ])
    prob_negative = np.array([
        np.mean(eta_boot[valid_boot[:, i], i] < 0) if valid_boot[:, i].any() else np.nan
        for i in range(n)
    ])

    summary = {
        "label": label,
        "n_maps": n,
        "T": T,
        "K": K,
        "eta_hat_mean": round(float(np.nanmean(eta_hat)), 4),
        "eta_event_sd_mean": round(float(np.nanmean(eta_event_sd)), 4),
        "eta_event_sd_median": round(float(np.nanmedian(eta_event_sd)), 4),
        "eta_event_sd_max": round(float(np.nanmax(eta_event_sd)), 4),
        "mean_prob_eta_negative": round(float(np.nanmean(prob_negative)), 4),
        "maps_prob_negative_gt_0.5": int(np.sum(prob_negative > 0.5)),
        "maps_eta_undefined_any": int(np.sum(~valid_boot.all(axis=0))),
        "quadratic": {
            "b2_full": round(float(full_quad[2]), 4),
            "b2_event_mean": round(float(np.nanmean(b2)), 4),
            "b2_event_sd": round(float(np.nanstd(b2, ddof=1)), 4),
            "b2_event_ci95": [round(b2_lo, 4), round(b2_hi, 4)],
            "prob_b2_negative": round(float(np.mean(concave)), 4),
            "turn_event_ci95": [round(turn_lo, 4), round(turn_hi, 4)],
            "turn_in_range_share": round(turn_in_range_share, 4) if math.isfinite(turn_in_range_share) else "",
        },
        "shape": {
            "peak_bin": peak_bin,
            "prob_peak_above_last_bin": round(prob_peak_above_last, 4),
        },
    }
    return {
        "summary": summary,
        "map_rows": map_rows,
        "bin_rows": bin_rows,
        "model_rows": model_rows,
        "bin_means": bin_means,
        "q_centers": q_centers,
        "point_h": point_h,
    }


def write_csv(path: str, rows: List[Dict]) -> None:
    if not rows:
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_event_ci(results: Dict, out_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=160)
    for ax, name in zip(axes, ("5pool", "4pool")):
        res = results[name]
        q = res["q_centers"]
        point = res["point_h"]
        event_lo = np.array([r["event_ci95_lo"] for r in res["bin_rows"]], dtype=float)
        event_hi = np.array([r["event_ci95_hi"] for r in res["bin_rows"]], dtype=float)
        ax.errorbar(q, point, yerr=[point - event_lo, event_hi - point],
                    fmt="o-", ms=4.0, lw=1.4, capsize=3.0, color="#222222",
                    label="h(x) 点估计与事件层 95% CI")
        ax.set_xlabel("地图质量 Q(M)", fontsize=10.5)
        ax.set_ylabel(r"策略重要性 $\eta_S$", fontsize=10.5)
        ax.set_title(res["summary"]["label"], fontsize=11.5)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, framealpha=0.9, loc="lower left")
    fig.suptitle("局内事件层 Bootstrap：有限 T=20 对 h(x) 的影响", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="sim_v2_one_layer/results.csv")
    parser.add_argument("--q-file", default="quality_analysis/q_table.csv")
    parser.add_argument("--out-dir", default="section3_2_outputs")
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument("--bins", type=int, default=7)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()

    q = load_q(args.q_file)
    os.makedirs(args.out_dir, exist_ok=True)

    results = {}
    map_rows_all, bin_rows_all, model_rows_all = [], [], []
    for name, label, strategies, metrics_path in POOLS:
        maps, arrays = load_eval(args.results, strategies)
        if set(maps) != set(q):
            raise ValueError(f"map_id mismatch between results and Q table for {name}")
        metrics = load_metrics(metrics_path)
        eta_hat = np.array([float(metrics[m]["eta_S"]) for m in maps], dtype=float)
        vs_hat = np.array([float(metrics[m]["V_S"]) for m in maps], dtype=float)
        vu_hat = np.array([float(metrics[m]["V_U"]) for m in maps], dtype=float)
        Q = np.array([q[m] for m in maps], dtype=float)
        res = summarize_pool(
            name, label, maps, arrays, eta_hat, vs_hat, vu_hat, Q,
            args.draws, args.seed, args.bins,
        )
        results[name] = res
        map_rows_all.extend(res["map_rows"])
        bin_rows_all.extend(res["bin_rows"])
        model_rows_all.extend(res["model_rows"])

    write_csv(os.path.join(args.out_dir, "event_bootstrap_maps.csv"), map_rows_all)
    write_csv(os.path.join(args.out_dir, "event_bootstrap_bins.csv"), bin_rows_all)
    write_csv(os.path.join(args.out_dir, "event_bootstrap_models.csv"), model_rows_all)

    summary = {
        "method": (
            "within-map event bootstrap: resample each map's T event seeds with "
            "replacement; all strategies share the same resampled events"
        ),
        "scope": "finite-T uncertainty only; Q and map sample held fixed",
        "draws": args.draws,
        "seed": args.seed,
        "n_bins": args.bins,
        "pools": {name: results[name]["summary"] for name in results},
    }
    with open(os.path.join(args.out_dir, "event_bootstrap_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    plot_event_ci(results, os.path.join(args.out_dir, "fig_event_bootstrap_h.png"))
    print("wrote event_bootstrap_maps.csv, event_bootstrap_bins.csv, "
          "event_bootstrap_models.csv, event_bootstrap_summary.json, "
          "fig_event_bootstrap_h.png")


if __name__ == "__main__":
    main()
