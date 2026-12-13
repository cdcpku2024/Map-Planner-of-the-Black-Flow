"""Final Figure 3-1 preview with C's completed panel (c)."""

import csv
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "PingFang SC", "Arial Unicode MS",
    "Noto Sans CJK SC", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

LABELS = {
    "oracle": "Oracle（上界）",
    "ce_conservative": "CE-稳健",
    "ce_balanced": "CE-均衡",
    "ce_aggressive": "CE-激进",
    "fixed": "固定路线",
    "greedy": "贪心",
}
SHORT = {
    "oracle": "Oracle",
    "ce_conservative": "CE-稳健",
    "ce_balanced": "CE-均衡",
    "ce_aggressive": "CE-激进",
    "fixed": "固定",
    "greedy": "贪心",
}
COLORS = {
    "oracle": "#222222",
    "ce_conservative": "#2ca02c",
    "ce_balanced": "#1f77b4",
    "ce_aggressive": "#ff7f0e",
    "fixed": "#9467bd",
    "greedy": "#8c564b",
}


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def rows_for(rows, pool, metric=None):
    out = [r for r in rows if r["pool"] == pool]
    if metric is not None:
        out = [r for r in out if r["metric"] == metric]
    return sorted(out, key=lambda r: int(r["bin"]))


def plot_panel_c(ax, bins):
    eta5 = rows_for(bins, "5pool", "eta_S")
    eta4 = rows_for(bins, "4pool", "eta_S")
    vs5 = rows_for(bins, "5pool", "V_S")

    def xy(rows, key):
        x = np.array([float(r["q_mean"]) for r in rows])
        y = np.array([float(r[key]) for r in rows])
        lo = np.array([float(r["ci_boot_lo"]) for r in rows])
        hi = np.array([float(r["ci_boot_hi"]) for r in rows])
        return x, y, lo, hi

    x, y, lo, hi = xy(eta5, "mean")
    ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o-", ms=4, lw=1.5,
                capsize=3, color="#2a9d8f", label=r"$\eta_S$，5 池")
    x4, y4, lo4, hi4 = xy(eta4, "mean")
    ax.errorbar(x4, y4, yerr=[y4 - lo4, hi4 - y4], fmt="s--", ms=3.5, lw=1.2,
                capsize=2.5, color="#6c757d", alpha=0.9, label=r"$\eta_S$，4 池")
    ax.set_xlabel("地图质量 Q(M)")
    ax.set_ylabel(r"策略重要性份额 $\eta_S$", color="#2a9d8f")
    ax.tick_params(axis="y", labelcolor="#2a9d8f")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)

    ax2 = ax.twinx()
    xv, yv, lov, hiv = xy(vs5, "mean")
    ax2.errorbar(xv, yv, yerr=[yv - lov, hiv - yv], fmt="D--", ms=3.5, lw=1.2,
                 capsize=2.5, color="#e76f51", label=r"$V_S$，5 池")
    ax2.set_ylabel(r"策略间方差 $V_S$", color="#e76f51")
    ax2.tick_params(axis="y", labelcolor="#e76f51")
    ax2.set_ylim(0, float(np.max(hiv)) * 1.12)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="lower right", frameon=False)
    ax.set_title("(c) 条件方差与策略重要性（地图层 bootstrap 95% CI）", fontsize=10)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    legacy = os.path.join(root, "quality_analysis")
    cm = read_csv(os.path.join(legacy, "conditional_means.csv"))
    rv = read_csv(os.path.join(legacy, "reversal_tests.csv"))
    bins = read_csv(os.path.join(here, "conditional_variance_bins_final.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.0), dpi=160,
                             gridspec_kw={"width_ratios": [1.1, 1.0, 1.0]})

    ax = axes[0]
    strategies = list(dict.fromkeys(r["strategy"] for r in cm))
    for s in [s for s in strategies if s != "oracle"]:
        rows = sorted([r for r in cm if r["strategy"] == s], key=lambda r: int(r["bin"]))
        ax.errorbar([float(r["q_mean"]) for r in rows], [float(r["mean"]) for r in rows],
                    yerr=[float(r["ci95"]) for r in rows], marker="o", ms=3.5, lw=1.4,
                    capsize=2.5, color=COLORS.get(s, "#17becf"), label=LABELS.get(s, s))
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
    ax.set_yticklabels([f"{SHORT.get(r['strategy_a'], r['strategy_a'])} − "
                        f"{SHORT.get(r['strategy_b'], r['strategy_b'])}"
                        for r in ordered], fontsize=7.6)
    ax.set_ylim(-0.8, len(ordered) - 0.2)
    ax.set_xlabel("斜率：收益差随地图质量的变化（分 / 单位 luck）")
    ax.set_title("(b) 排序反转检验（95% bootstrap CI）", fontsize=10)
    ax.grid(alpha=0.25, axis="x")

    plot_panel_c(axes[2], bins)

    fig.tight_layout()
    out = os.path.join(here, "quality_curves3_final.png")
    fig.savefig(out)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 5.0), dpi=160)
    plot_panel_c(ax, bins)
    fig.tight_layout()
    fig.savefig(os.path.join(here, "fig_3_1c_variance.png"))
    plt.close(fig)

    print("wrote quality_curves3_final.png, fig_3_1c_variance.png")


if __name__ == "__main__":
    main()
