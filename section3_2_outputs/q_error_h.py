"""Propagate Q(M) measurement error into h(x).

Primary method: nonparametric bootstrap of each map's 20 independent Q3 seed
values.  Secondary method: normal approximation Q* = Q_hat + Q_se * Z.
For every draw, maps are re-binned by Q*, h(x) is recomputed in the seven
equal-count bins, and the linear/quadratic models are refitted.

This isolates Q measurement error.  Map sampling and within-map event sampling
are held fixed; their uncertainty is handled by the other bootstrap scripts.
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
    ("5pool", "5 策略池（含固定路线）", "sim_v2_one_layer/per_map_metrics.csv"),
    ("4pool", "4 策略池（仅自适应策略）", "section3_2_outputs/per_map_metrics_pool4.csv"),
]


def read_csv(path: str) -> List[Dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_q_data(q_path: str, samples_path: str) -> Dict:
    q_rows = read_csv(q_path)
    q = {int(r["map_id"]): float(r["Q"]) for r in q_rows}

    by_map: Dict[int, List[float]] = defaultdict(list)
    for r in read_csv(samples_path):
        by_map[int(r["map_id"])].append(float(r["q3"]))

    maps = sorted(q)
    if set(maps) != set(by_map):
        raise ValueError("map_id mismatch between Q table and Q seed samples")
    S = np.array([sorted(by_map[m]) for m in maps], dtype=float)
    Q = np.array([q[m] for m in maps], dtype=float)
    q_se = S.std(axis=1, ddof=1) / math.sqrt(S.shape[1])
    return {"maps": maps, "Q": Q, "S": S, "q_se": q_se}


def bin_matrix(Qb: np.ndarray, n_bins: int) -> np.ndarray:
    """Assign each row of Qb to equal-count bins; return (B, N) bin ids."""
    n_draws, n_maps = Qb.shape
    sizes = np.full(n_bins, n_maps // n_bins, dtype=int)
    sizes[: n_maps % n_bins] += 1
    bounds = np.cumsum(sizes)[:-1]
    order = np.argsort(Qb, axis=1, kind="mergesort")
    rank = np.empty_like(order)
    rows = np.arange(n_draws)[:, None]
    rank[rows, order] = np.arange(n_maps)
    return np.searchsorted(bounds, rank, side="right")


def bootstrap_q_empirical(S: np.ndarray, n_draws: int, seed: int) -> np.ndarray:
    n_maps, n_q = S.shape
    rng = np.random.default_rng(seed)
    Qb = np.empty((n_draws, n_maps))
    for m in range(n_maps):
        idx = rng.integers(0, n_q, size=(n_draws, n_q))
        Qb[:, m] = S[m][idx].mean(axis=1)
    return Qb


def bootstrap_q_normal(
    Q: np.ndarray, q_se: np.ndarray, n_draws: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return Q[None, :] + rng.standard_normal((n_draws, len(Q))) * q_se[None, :]


def h_from_bins(eta: np.ndarray, bins: np.ndarray, n_bins: int) -> np.ndarray:
    h = np.empty((bins.shape[0], n_bins))
    for j in range(n_bins):
        mask = bins == j
        h[:, j] = (mask * eta).sum(axis=1) / mask.sum(axis=1)
    return h


def fit_models(
    eta: np.ndarray, Qb: np.ndarray, q_center: float
) -> Tuple[np.ndarray, np.ndarray]:
    n_draws = Qb.shape[0]
    beta_lin = np.empty((n_draws, 2))
    beta_quad = np.empty((n_draws, 3))
    for b in range(n_draws):
        x = Qb[b] - q_center
        Xlin = np.column_stack([np.ones(len(x)), x])
        Xquad = np.column_stack([np.ones(len(x)), x, x**2])
        beta_lin[b] = np.linalg.lstsq(Xlin, eta, rcond=None)[0]
        beta_quad[b] = np.linalg.lstsq(Xquad, eta, rcond=None)[0]
    return beta_lin, beta_quad


def safe_percentile(values: np.ndarray, qs=(2.5, 97.5)) -> Tuple[float, float]:
    vals = values[np.isfinite(values)]
    if len(vals) == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(vals, qs)
    return float(lo), float(hi)


def summarize_method(
    eta_hat: np.ndarray,
    Q: np.ndarray,
    Qb: np.ndarray,
    h_point: np.ndarray,
    q_centers: np.ndarray,
    n_bins: int,
) -> Dict:
    bins_b = bin_matrix(Qb, n_bins)
    h_b = h_from_bins(eta_hat, bins_b, n_bins)
    q_center = float(Q.mean())
    beta_lin, beta_quad = fit_models(eta_hat, Qb, q_center)

    x = Q - q_center
    Xlin = np.column_stack([np.ones(len(x)), x])
    Xquad = np.column_stack([np.ones(len(x)), x, x**2])
    full_lin = np.linalg.lstsq(Xlin, eta_hat, rcond=None)[0]
    full_quad = np.linalg.lstsq(Xquad, eta_hat, rcond=None)[0]

    h_records = []
    for j in range(n_bins):
        vals = h_b[:, j]
        lo, hi = safe_percentile(vals)
        h_records.append({
            "bin": j,
            "q_mean": round(float(q_centers[j]), 4),
            "h_point": round(float(h_point[j]), 4),
            "boot_mean": round(float(np.mean(vals)), 4),
            "boot_sd": round(float(np.std(vals, ddof=1)), 4),
            "ci95_lo": round(lo, 4),
            "ci95_hi": round(hi, 4),
            "ci_width": round(hi - lo, 4),
        })

    b2 = beta_quad[:, 2]
    b2_lo, b2_hi = safe_percentile(b2)
    concave = b2 < 0
    turn = np.full(len(b2), np.nan)
    turn[concave] = q_center - beta_quad[concave, 1] / (2 * beta_quad[concave, 2])
    turn_lo, turn_hi = safe_percentile(turn)
    turn_in_range = (turn >= Q.min()) & (turn <= Q.max())
    peak_bin = int(np.argmax(h_point))
    peak_above_last = h_b[:, peak_bin] > h_b[:, -1]
    peaks = np.argmax(h_b, axis=1)
    peak_dist = {
        str(j): round(float(np.mean(peaks == j)), 4) for j in range(n_bins)
    }
    prob_mid_peak = float(np.mean((peaks >= 2) & (peaks <= 4)))
    prob_last_lowest = float(np.mean(np.argmin(h_b, axis=1) == n_bins - 1))

    model_records = []
    for model_name, full, boot, terms in (
        ("linear", full_lin, beta_lin, ["intercept", "Q_centered"]),
        ("quadratic", full_quad, beta_quad, ["intercept", "Q_centered", "Q_centered^2"]),
    ):
        for term, est, vals in zip(terms, full, boot.T):
            lo, hi = safe_percentile(vals)
            model_records.append({
                "model": model_name,
                "term": term,
                "estimate_full": round(float(est), 4),
                "boot_mean": round(float(np.mean(vals)), 4),
                "boot_sd": round(float(np.std(vals, ddof=1)), 4),
                "ci95_lo": round(lo, 4),
                "ci95_hi": round(hi, 4),
            })

    summary = {
        "h_bins": h_records,
        "models": model_records,
        "quadratic": {
            "b2_full": round(float(full_quad[2]), 4),
            "b2_boot_mean": round(float(np.mean(b2)), 4),
            "b2_boot_sd": round(float(np.std(b2, ddof=1)), 4),
            "b2_ci95": [round(b2_lo, 4), round(b2_hi, 4)],
            "attenuation_ratio": round(float(np.mean(b2) / full_quad[2]), 4),
            "prob_b2_negative": round(float(np.mean(concave)), 4),
            "turn_ci95": [round(turn_lo, 4), round(turn_hi, 4)],
            "turn_in_range_share": round(float(np.mean(turn_in_range[concave])), 4),
        },
        "shape": {
            "peak_bin_point": peak_bin,
            "peak_bin_distribution": peak_dist,
            "prob_peak_in_middle_bins_3_to_5": round(prob_mid_peak, 4),
            "prob_peak_above_last_bin": round(float(np.mean(peak_above_last)), 4),
            "prob_last_bin_is_lowest": round(prob_last_lowest, 4),
            "prob_bin4_above_last": round(float(np.mean(h_b[:, 3] > h_b[:, -1])), 4),
            "prob_bin5_above_last": round(float(np.mean(h_b[:, 4] > h_b[:, -1])), 4),
        },
    }
    return {"summary": summary, "bins_b": bins_b, "h_b": h_b}


def load_widths(path: str) -> Dict[Tuple[str, int], float]:
    if not os.path.exists(path):
        return {}
    out = {}
    for r in read_csv(path):
        if "ci95_boot_lo" in r:
            w = float(r["ci95_boot_hi"]) - float(r["ci95_boot_lo"])
        elif "event_ci95_lo" in r:
            w = float(r["event_ci95_hi"]) - float(r["event_ci95_lo"])
        else:
            continue
        out[(r["pool"], int(r["bin"]))] = w
    return out


def write_csv(path: str, rows: List[Dict]) -> None:
    if not rows:
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_q_error(results: Dict, out_path: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.0), dpi=160)
    for col, name in enumerate(("5pool", "4pool")):
        res = results[name]
        ax = axes[0, col]
        q = np.array([r["q_mean"] for r in res["bins"]])
        h = np.array([r["h_point"] for r in res["bins"]])
        lo = np.array([r["q_emp_ci95_lo"] for r in res["bins"]])
        hi = np.array([r["q_emp_ci95_hi"] for r in res["bins"]])
        ax.errorbar(q, h, yerr=[h - lo, hi - h], fmt="o-", ms=4, lw=1.4,
                    capsize=3, color="#222222", label="h(x) + Q 误差 95% CI")
        ax.set_xlabel("地图质量 Q(M)")
        ax.set_ylabel(r"策略重要性 $\eta_S$")
        ax.set_title(res["label"])
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, frameon=False)

        ax = axes[1, col]
        x = np.arange(len(res["bins"]))
        width = 0.26
        ax.bar(x - width, [r["map_width"] for r in res["bins"]], width,
               label="地图层", color="#1f77b4", alpha=0.85)
        ax.bar(x, [r["event_width"] for r in res["bins"]], width,
               label="事件层", color="#e76f51", alpha=0.85)
        ax.bar(x + width, [r["q_emp_width"] for r in res["bins"]], width,
               label="Q 误差", color="#2a9d8f", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels([str(i + 1) for i in x])
        ax.set_xlabel("Q 等频分箱")
        ax.set_ylabel("95% CI 宽度")
        ax.set_title("三类不确定性宽度对比")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle("Q 测量误差向 h(x) 的传播", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--q-file", default="quality_analysis/q_table.csv")
    parser.add_argument("--q-samples", default="quality_analysis/q_seed_samples.csv")
    parser.add_argument("--out-dir", default="section3_2_outputs")
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument("--bins", type=int, default=7)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()

    qd = load_q_data(args.q_file, args.q_samples)
    maps, Q, S, q_se = qd["maps"], qd["Q"], qd["S"], qd["q_se"]
    n = len(maps)
    n_bins = args.bins

    bins_hat = bin_matrix(Q[None, :], n_bins)[0]
    q_centers = np.array([Q[bins_hat == j].mean() for j in range(n_bins)])
    n_maps_bin = np.array([np.sum(bins_hat == j) for j in range(n_bins)])

    Qb_emp = bootstrap_q_empirical(S, args.draws, args.seed)
    Qb_norm = bootstrap_q_normal(Q, q_se, args.draws, args.seed + 1)
    bins_emp = bin_matrix(Qb_emp, n_bins)
    bins_norm = bin_matrix(Qb_norm, n_bins)

    same_bin = bins_emp == bins_hat[None, :]
    shift = np.abs(bins_emp - bins_hat[None, :])
    q_emp_mean = Qb_emp.mean(axis=0)
    q_emp_sd = Qb_emp.std(axis=0, ddof=1)
    q_lo, q_hi = np.percentile(Qb_emp, [2.5, 97.5], axis=0)

    map_rows = []
    for i, m in enumerate(maps):
        map_rows.append({
            "map_id": m,
            "Q_hat": round(float(Q[i]), 4),
            "Q_se": round(float(q_se[i]), 4),
            "Q_boot_mean": round(float(q_emp_mean[i]), 4),
            "Q_boot_sd": round(float(q_emp_sd[i]), 4),
            "Q_q025": round(float(q_lo[i]), 4),
            "Q_q975": round(float(q_hi[i]), 4),
            "bin_hat": int(bins_hat[i]),
            "prob_same_bin": round(float(same_bin[:, i].mean()), 4),
            "mean_abs_bin_shift": round(float(shift[:, i].mean()), 4),
            "prob_shift_ge2": round(float(np.mean(shift[:, i] >= 2)), 4),
        })

    map_widths = load_widths(os.path.join(args.out_dir, "h_curve_bins.csv"))
    event_widths = load_widths(os.path.join(args.out_dir, "event_bootstrap_bins.csv"))

    all_bin_rows = []
    all_model_rows = []
    summary = {
        "method": (
            "empirical bootstrap of 20 Q3 seed values per map; "
            "normal approximation Q* = Q_hat + Q_se * Z as sensitivity"
        ),
        "scope": "Q measurement error only; eta, map sample and events held fixed",
        "draws": args.draws,
        "seed": args.seed,
        "n_bins": n_bins,
        "q_seed_samples_per_map": S.shape[1],
        "q_se_mean": round(float(np.mean(q_se)), 4),
        "q_se_max": round(float(np.max(q_se)), 4),
        "consistency_max_abs_sample_mean_minus_Q": float(np.max(np.abs(S.mean(axis=1) - Q))),
        "q_reliability": round(float(
            (np.var(Q, ddof=1) - np.mean(q_se**2)) / np.var(Q, ddof=1)
        ), 4),
        "q_bootstrap": {
            "overall_same_bin": round(float(same_bin.mean()), 4),
            "mean_abs_bin_shift": round(float(shift.mean()), 4),
            "share_shift_ge2": round(float(np.mean(shift >= 2)), 4),
            "q_boot_sd_mean": round(float(np.mean(q_emp_sd)), 4),
        },
        "pools": {},
    }

    for name, label, metrics_path in POOLS:
        metrics = {int(r["map_id"]): r for r in read_csv(metrics_path)}
        eta_hat = np.array([float(metrics[m]["eta_S"]) for m in maps], dtype=float)
        h_point = np.array([eta_hat[bins_hat == j].mean() for j in range(n_bins)])

        emp = summarize_method(eta_hat, Q, Qb_emp, h_point, q_centers, n_bins)
        nrm = summarize_method(eta_hat, Q, Qb_norm, h_point, q_centers, n_bins)

        bin_rows = []
        for j in range(n_bins):
            emp_h = emp["summary"]["h_bins"][j]
            nrm_h = nrm["summary"]["h_bins"][j]
            map_w = map_widths.get((name, j), "")
            event_w = event_widths.get((name, j), "")
            bin_rows.append({
                "pool": name,
                "bin": j,
                "q_mean": round(float(q_centers[j]), 4),
                "n_maps": int(n_maps_bin[j]),
                "h_point": round(float(h_point[j]), 4),
                "q_emp_mean": emp_h["boot_mean"],
                "q_emp_sd": emp_h["boot_sd"],
                "q_emp_ci95_lo": emp_h["ci95_lo"],
                "q_emp_ci95_hi": emp_h["ci95_hi"],
                "q_emp_width": emp_h["ci_width"],
                "q_norm_mean": nrm_h["boot_mean"],
                "q_norm_sd": nrm_h["boot_sd"],
                "q_norm_ci95_lo": nrm_h["ci95_lo"],
                "q_norm_ci95_hi": nrm_h["ci95_hi"],
                "q_norm_width": nrm_h["ci_width"],
                "map_width": round(float(map_w), 4) if map_w != "" else "",
                "event_width": round(float(event_w), 4) if event_w != "" else "",
            })
        all_bin_rows.extend(bin_rows)

        model_rows = []
        for method, res in (("empirical", emp), ("normal", nrm)):
            for rec in res["summary"]["models"]:
                row = {"pool": name, "method": method, **rec}
                model_rows.append(row)
        all_model_rows.extend(model_rows)

        summary["pools"][name] = {
            "label": label,
            "eta_hat_mean": round(float(np.mean(eta_hat)), 4),
            "point_h": [round(float(v), 4) for v in h_point],
            "empirical": emp["summary"],
            "normal": nrm["summary"],
        }

    write_csv(os.path.join(args.out_dir, "q_error_maps.csv"), map_rows)
    write_csv(os.path.join(args.out_dir, "q_error_bins.csv"), all_bin_rows)
    write_csv(os.path.join(args.out_dir, "q_error_models.csv"), all_model_rows)

    with open(os.path.join(args.out_dir, "q_error_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Add plotting fields from the combined bin rows.
    plot_results = {}
    for name, label, _ in POOLS:
        rows = [r for r in all_bin_rows if r["pool"] == name]
        plot_results[name] = {
            "label": label,
            "bins": [
                {
                    "q_mean": r["q_mean"],
                    "h_point": r["h_point"],
                    "q_emp_ci95_lo": r["q_emp_ci95_lo"],
                    "q_emp_ci95_hi": r["q_emp_ci95_hi"],
                    "q_emp_width": r["q_emp_width"],
                    "map_width": r["map_width"],
                    "event_width": r["event_width"],
                }
                for r in rows
            ],
        }
    plot_q_error(plot_results, os.path.join(args.out_dir, "fig_q_error_h.png"))

    print("wrote q_error_maps.csv, q_error_bins.csv, q_error_models.csv, "
          "q_error_summary.json, fig_q_error_h.png")


if __name__ == "__main__":
    main()
