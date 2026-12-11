"""Preview tri-panel Figure 3-1: B's panels (a)(b) plus C's variance panel (c).

Reads B's committed outputs (conditional_means.csv, reversal_tests.csv, q_table.csv)
and C's per_map_metrics.csv, assigns maps to the same equal-count Q bins as
quality_analysis.py, and writes:
  - conditional_variance_bins.csv  (tidy interface table for section 3.2)
  - quality_curves3_preview.png    (tri-panel preview; panel (c) is not final)

Panel (c) numbers are an interface preview and remain C's responsibility.
"""

import argparse
import csv
import io
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from quality_analysis import rank_groups, t_interval, color_of, label_of, short_of  # noqa: E402


def read_csv(path):
    return list(csv.DictReader(io.open(path, encoding="utf-8-sig")))


def bin_variance_metrics(q_rows, metric_rows, n_bins):
    q_by_id = {int(r["map_id"]): float(r["Q"]) for r in q_rows}
    met_by_id = {int(r["map_id"]): r for r in metric_rows}
    missing = set(q_by_id) - set(met_by_id)
    if missing:
        raise SystemExit(f"per_map_metrics missing {len(missing)} map_id, e.g. {sorted(missing)[:5]}")
    map_ids = [int(r["map_id"]) for r in q_rows]
    Q = np.array([q_by_id[m] for m in map_ids])
    groups = rank_groups(Q, n_bins)

    records = []
    for b, idx in enumerate(groups):
        q = Q[idx]
        met = [met_by_id[map_ids[i]] for i in idx]
        rec = {
            "bin": b,
            "q_mean": float(np.mean(q)),
            "q_min": float(np.min(q)),
            "q_max": float(np.max(q)),
            "n_maps": int(len(idx)),
        }
        for metric in ("V_S", "V_U", "eta_S"):
            vals = np.array([float(m[metric]) for m in met if m[metric] != ""])
            mean, half = t_interval(vals)
            records.append({**rec, "metric": metric, "mean": mean, "ci95": half})
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality-dir", default="quality_out_v2")
    ap.add_argument("--metrics", default="repo_latest/sim_v2_one_layer/per_map_metrics.csv")
    ap.add_argument("--out-dir", default=HERE)
    ap.add_argument("--bins", type=int, default=7)
    args = ap.parse_args()

    q_rows = read_csv(os.path.join(args.quality_dir, "q_table.csv"))
    cm = read_csv(os.path.join(args.quality_dir, "conditional_means.csv"))
    rv = read_csv(os.path.join(args.quality_dir, "reversal_tests.csv"))
    met = read_csv(args.metrics)

    var_records = bin_variance_metrics(q_rows, met, args.bins)

    os.makedirs(args.out_dir, exist_ok=True)
    out_csv = os.path.join(args.out_dir, "conditional_variance_bins.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["bin", "q_mean", "q_min", "q_max", "n_maps",
                                          "metric", "mean", "ci95"])
        w.writeheader()
        for r in var_records:
            w.writerow({**r, "q_mean": round(r["q_mean"], 4), "q_min": round(r["q_min"], 4),
                        "q_max": round(r["q_max"], 4), "mean": round(r["mean"], 4),
                        "ci95": round(r["ci95"], 4)})

    strategies = []
    for r in cm:
        if r["strategy"] not in strategies:
            strategies.append(r["strategy"])
    xs = sorted({float(r["q_mean"]) for r in cm})
    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.0), dpi=160,
                             gridspec_kw={"width_ratios": [1.1, 1.0, 1.0]})

    ax = axes[0]
    for j, s in enumerate([s for s in strategies if s != "oracle"]):
        rows = sorted([r for r in cm if r["strategy"] == s], key=lambda r: int(r["bin"]))
        ax.errorbar([float(r["q_mean"]) for r in rows], [float(r["mean"]) for r in rows],
                    yerr=[float(r["ci95"]) for r in rows], marker="o", ms=3.5, lw=1.4,
                    capsize=2.5, color=color_of(s, j), label=label_of(s))
    if "oracle" in strategies:
        rows = sorted([r for r in cm if r["strategy"] == "oracle"], key=lambda r: int(r["bin"]))
        ax.plot([float(r["q_mean"]) for r in rows], [float(r["mean"]) for r in rows],
                ls="--", lw=1.4, color="#222222", label="Oracle（上界）")
    ax.set_xlabel("地图质量 Q(M)（独立 Oracle 样本均值）")
    ax.set_ylabel("条件期望终局战力 E[R | Q]")
    ax.set_title("(a) 条件期望曲线（地图聚类 95% CI）", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, ncol=2, frameon=False)

    ax = axes[1]
    ordered = sorted(rv, key=lambda r: float(r["slope_per_luck"]))
    ypos = np.arange(len(ordered))
    focus = min(rv, key=lambda r: float(r["p_slope"]))
    focus_key = (focus["strategy_a"], focus["strategy_b"])
    for y, r in zip(ypos, ordered):
        is_focus = (r["strategy_a"], r["strategy_b"]) == focus_key
        color = "#d90368" if is_focus else "#4c72b0"
        ax.plot([float(r["slope_ci_low"]), float(r["slope_ci_high"])], [y, y],
                color=color, lw=1.3, alpha=0.85, solid_capstyle="round")
        ax.plot(float(r["slope_per_luck"]), y, marker="D" if r["sign_flip"] == "True" else "o",
                ms=4.2, color=color, zorder=3)
    ax.axvline(0.0, color="#555555", lw=1.0)
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{short_of(r['strategy_a'])} − {short_of(r['strategy_b'])}" for r in ordered],
                       fontsize=7.6)
    ax.set_ylim(-0.8, len(ordered) - 0.2)
    ax.set_xlabel("斜率：收益差随地图质量的变化（分 / 单位 luck）")
    ax.set_title("(b) 排序反转检验（95% bootstrap CI）", fontsize=10)
    ax.grid(alpha=0.25, axis="x")

    ax = axes[2]
    eta = sorted([r for r in var_records if r["metric"] == "eta_S"], key=lambda r: r["bin"])
    vs = sorted([r for r in var_records if r["metric"] == "V_S"], key=lambda r: r["bin"])
    xv = [r["q_mean"] for r in eta]
    ax.errorbar(xv, [r["mean"] for r in eta], yerr=[r["ci95"] for r in eta],
                marker="o", ms=3.5, lw=1.5, capsize=2.5, color="#2a9d8f",
                label=r"$\eta_S=V_S/(V_S+V_U)$")
    ax.set_xlabel("地图质量 Q(M)")
    ax.set_ylabel(r"策略重要性份额 $\eta_S$", color="#2a9d8f")
    ax.tick_params(axis="y", labelcolor="#2a9d8f")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax2 = ax.twinx()
    ax2.errorbar(xv, [r["mean"] for r in vs], yerr=[r["ci95"] for r in vs],
                 marker="s", ms=3.2, lw=1.2, capsize=2.2, ls="--", color="#e76f51",
                 label="V_S")
    ax2.set_ylabel("策略间方差 V_S", color="#e76f51")
    ax2.tick_params(axis="y", labelcolor="#e76f51")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="lower right", frameon=False)
    ax.set_title("(c) 条件方差与策略重要性（接口预览）", fontsize=10)

    fig.tight_layout()
    out_png = os.path.join(args.out_dir, "quality_curves3_preview.png")
    fig.savefig(out_png)
    plt.close(fig)
    print(f"saved {out_csv}")
    print(f"saved {out_png}")


if __name__ == "__main__":
    main()
