"""Build the tier table and final seven-bin panel data for Section 3.2.

Outputs
-------
conditional_variance_tiers.csv   three Q tiers x metrics x strategy pools
conditional_variance_bins_final.csv  seven equal-count Q bins x metrics x pools
table_3_2.md                      main (5-pool) and sensitivity (4-pool) tables
section_3_2_numbers.json          compact machine-readable summary
"""

import csv
import json
import math
import os

import numpy as np
from scipy import stats

N_BINS = 7
N_BOOT = 4000
SEED = 20261208
TIERS = ["阴间图", "普通图", "天胡图"]
METRICS = ["V_S", "V_U", "eta_S", "max_mean_gap"]
POOLS = [
    ("5pool", "5 策略池（含固定路线）", "sim_v2_one_layer/per_map_metrics.csv"),
    ("4pool", "4 策略池（仅自适应策略）", "section3_2_outputs/per_map_metrics_pool4.csv"),
]


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def t_interval(values):
    v = np.asarray(values, dtype=float)
    n = len(v)
    mean = float(v.mean())
    if n < 2:
        return mean, mean, mean
    half = float(stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / math.sqrt(n))
    return mean, mean - half, mean + half


def boot_summary(values, idx):
    v = np.asarray(values, dtype=float)
    means = v[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi), float(means.std(ddof=1))


def fmt(mean, lo, hi, digits=2):
    return f"{mean:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def main():
    q_rows = read_csv("quality_analysis/q_table.csv")
    maps = [int(r["map_id"]) for r in q_rows]
    Q = np.array([float(r["Q"]) for r in q_rows])
    order = np.argsort(Q, kind="mergesort")
    groups = np.array_split(order, N_BINS)
    masks = []
    for idx in groups:
        mask = np.zeros(len(Q), dtype=bool)
        mask[idx] = True
        masks.append(mask)

    rng = np.random.default_rng(SEED)
    boot_idx_global = rng.integers(0, len(Q), size=(N_BOOT, len(Q)))

    tier_records = []
    bin_records = []
    summary = {"n_boot": N_BOOT, "seed": SEED, "n_bins": N_BINS, "pools": {}}

    for pool, label, path in POOLS:
        metrics = {int(r["map_id"]): r for r in read_csv(path)}
        pool_summary = {"label": label, "tiers": {}, "bins": {}}

        for tier in TIERS:
            sub = [metrics[m] for m in maps if metrics[m]["tier"] == tier]
            n = len(sub)
            idx = rng.integers(0, n, size=(N_BOOT, n))
            qs = [float(metrics[m]["map_quality"]) for m in maps if metrics[m]["tier"] == tier]
            tier_summary = {
                "n_maps": n,
                "q_mean": float(np.mean(qs)),
                "q_min": float(np.min(qs)),
                "q_max": float(np.max(qs)),
            }
            for metric in METRICS:
                vals = np.array([float(r[metric]) for r in sub])
                mean_t, t_lo, t_hi = t_interval(vals)
                mean_b, b_lo, b_hi, b_sd = boot_summary(vals, idx)
                tier_records.append({
                    "pool": pool,
                    "tier": tier,
                    "q_mean": round(tier_summary["q_mean"], 4),
                    "q_min": round(tier_summary["q_min"], 4),
                    "q_max": round(tier_summary["q_max"], 4),
                    "n_maps": n,
                    "metric": metric,
                    "mean": round(mean_b, 4),
                    "ci_boot_lo": round(b_lo, 4),
                    "ci_boot_hi": round(b_hi, 4),
                    "boot_sd": round(b_sd, 4),
                    "ci_t_lo": round(t_lo, 4),
                    "ci_t_hi": round(t_hi, 4),
                })
                tier_summary[metric] = {
                    "mean": round(mean_b, 4),
                    "boot_ci95": [round(b_lo, 4), round(b_hi, 4)],
                    "t_ci95": [round(t_lo, 4), round(t_hi, 4)],
                }
            pool_summary["tiers"][tier] = tier_summary

        for b, mask in enumerate(masks):
            idx_in_bin = np.where(mask)[0]
            n = len(idx_in_bin)
            bin_summary = {
                "n_maps": n,
                "q_mean": float(Q[idx_in_bin].mean()),
                "q_min": float(Q[idx_in_bin].min()),
                "q_max": float(Q[idx_in_bin].max()),
            }
            for metric in ("V_S", "V_U", "eta_S"):
                vals_global = np.array([float(metrics[m][metric]) for m in maps])
                vals = vals_global[idx_in_bin]
                vb = vals_global[boot_idx_global]
                # Rebuild the per-draw bin mean with the original bin mask.
                mask_b = mask[boot_idx_global]
                counts = mask_b.sum(axis=1)
                means = (vb * mask_b).sum(axis=1) / counts
                lo, hi = np.percentile(means, [2.5, 97.5])
                mean_t, t_lo, t_hi = t_interval(vals)
                bin_records.append({
                    "pool": pool,
                    "bin": b,
                    "q_mean": round(bin_summary["q_mean"], 4),
                    "q_min": round(bin_summary["q_min"], 4),
                    "q_max": round(bin_summary["q_max"], 4),
                    "n_maps": n,
                    "metric": metric,
                    "mean": round(float(vals.mean()), 4),
                    "ci_boot_lo": round(float(lo), 4),
                    "ci_boot_hi": round(float(hi), 4),
                    "boot_sd": round(float(means.std(ddof=1)), 4),
                    "ci_t_lo": round(t_lo, 4),
                    "ci_t_hi": round(t_hi, 4),
                })
                bin_summary[metric] = {
                    "mean": round(float(vals.mean()), 4),
                    "boot_ci95": [round(float(lo), 4), round(float(hi), 4)],
                    "t_ci95": [round(t_lo, 4), round(t_hi, 4)],
                }
            pool_summary["bins"][b] = bin_summary

        summary["pools"][pool] = pool_summary

    with open("section3_2_outputs/conditional_variance_tiers.csv", "w",
              encoding="utf-8-sig", newline="") as f:
        fields = ["pool", "tier", "q_mean", "q_min", "q_max", "n_maps", "metric",
                  "mean", "ci_boot_lo", "ci_boot_hi", "boot_sd", "ci_t_lo", "ci_t_hi"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(tier_records)

    with open("section3_2_outputs/conditional_variance_bins_final.csv", "w",
              encoding="utf-8-sig", newline="") as f:
        fields = ["pool", "bin", "q_mean", "q_min", "q_max", "n_maps", "metric",
                  "mean", "ci_boot_lo", "ci_boot_hi", "boot_sd", "ci_t_lo", "ci_t_hi"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(bin_records)

    with open("section3_2_outputs/section_3_2_numbers.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    def table_rows(pool):
        rows = []
        for tier in TIERS:
            t = summary["pools"][pool]["tiers"][tier]
            rows.append(
                "| {tier} | {qmin:.2f}–{qmax:.2f} | {n} | {vs} | {vu} | {eta} | {gap} |".format(
                    tier=tier,
                    qmin=t["q_min"], qmax=t["q_max"], n=t["n_maps"],
                    vs=fmt(t["V_S"]["mean"], *t["V_S"]["boot_ci95"], 2),
                    vu=fmt(t["V_U"]["mean"], *t["V_U"]["boot_ci95"], 2),
                    eta=fmt(t["eta_S"]["mean"], *t["eta_S"]["boot_ci95"], 3),
                    gap=fmt(t["max_mean_gap"]["mean"], *t["max_mean_gap"]["boot_ci95"], 2),
                )
            )
        return rows

    header = ("| 地图档 | Q 范围 | 地图数 | \\(V_S\\) | \\(V_U\\) | \\(\\eta_S\\) | \\(\\Delta_{\\max}\\) |\n"
              "|---|---|---:|---:|---:|---:|---:|")
    with open("section3_2_outputs/table_3_2.md", "w", encoding="utf-8") as f:
        f.write("**表 3-2a　5 策略池：三档地图上的条件方差与策略重要性**\n\n")
        f.write("均值 [95% 地图层 bootstrap 区间]。\n\n")
        f.write(header + "\n")
        f.write("\n".join(table_rows("5pool")) + "\n\n")
        f.write("**表 3-2b　4 策略池（敏感性）**\n\n")
        f.write(header + "\n")
        f.write("\n".join(table_rows("4pool")) + "\n")

    print("wrote conditional_variance_tiers.csv, conditional_variance_bins_final.csv, "
          "table_3_2.md, section_3_2_numbers.json")


if __name__ == "__main__":
    main()
