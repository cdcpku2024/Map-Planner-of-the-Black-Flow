"""Generate report figures from the formal one-layer v2 outputs."""

import csv
import json
import os
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

STRATEGIES = [
    "oracle",
    "ce_conservative",
    "ce_balanced",
    "ce_aggressive",
    "fixed",
    "greedy",
]
LABELS = {
    "oracle": "Oracle-C",
    "ce_conservative": "CE-稳健",
    "ce_balanced": "CE-均衡",
    "ce_aggressive": "CE-激进",
    "fixed": "固定路线",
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
TIER_COLORS = {"阴间图": "#c44e52", "普通图": "#4c72b0", "天胡图": "#55a868"}


def _read_csv(path: str) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def figure_variance(summary: Dict, out_dir: str) -> None:
    vc = summary["variance_components"]
    names = ["地图 M", "策略 S", "交互 M×S", "局内随机 ε"]
    keys = ["sigma2_map", "sigma2_strategy", "sigma2_interaction", "sigma2_within"]
    comps = np.array([vc[k] for k in keys], dtype=float)
    shares = np.array(
        [vc["contribution"][k] for k in ("map", "strategy", "interaction", "within")],
        dtype=float,
    )
    colors = ["#4c72b0", "#dd8452", "#55a868", "#8c8c8c"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.8), dpi=160)
    y = np.arange(len(names))
    ax1.barh(y, comps, color=colors, alpha=0.9)
    ax1.set_yticks(y, names)
    ax1.invert_yaxis()
    ax1.axvline(0, color="black", linewidth=0.8)
    ax1.set_xlabel("原始方差分量估计")
    ax1.set_title("方差分量（ANOVA 原始估计）")
    ax1.grid(axis="x", alpha=0.25)
    for yi, val in zip(y, comps):
        ax1.text(val + (0.08 if val >= 0 else -0.08), yi, f"{val:.3f}",
                 va="center", ha="left" if val >= 0 else "right", fontsize=9)

    left = 0.0
    for name, share, color in zip(names, shares, colors):
        ax2.barh([0], [share], left=left, color=color, alpha=0.9, label=name)
        if share >= 0.06:
            ax2.text(left + share / 2, 0, f"{share * 100:.1f}%",
                     ha="center", va="center", color="white", fontsize=10, weight="bold")
        left += share
    ax2.set_xlim(0, 1)
    ax2.set_yticks([])
    ax2.set_xlabel("占总方差比例")
    ax2.set_title("方差贡献率")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4, fontsize=8.5)
    fig.suptitle("收益方差分解（150 图 × 20 事件 × 5 策略）", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig4_variance_decomposition.png"))
    plt.close(fig)


def figure_strategy_importance(metrics: List[Dict[str, str]], out_dir: str) -> None:
    q = np.array([float(r["map_quality"]) for r in metrics], dtype=float)
    eta = np.array([float(r["eta_S"]) if r["eta_S"] else np.nan for r in metrics])
    vs = np.array([float(r["V_S"]) for r in metrics], dtype=float)
    vu = np.array([float(r["V_U"]) for r in metrics], dtype=float)
    tiers = [r["tier"] for r in metrics]
    valid = np.isfinite(eta)
    res = stats.linregress(q[valid], eta[valid])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2), dpi=160)
    for tier in ("阴间图", "普通图", "天胡图"):
        mask = np.array([t == tier for t in tiers]) & valid
        ax1.scatter(q[mask], eta[mask], s=24, alpha=0.7,
                    color=TIER_COLORS[tier], label=tier, edgecolors="none")
    xg = np.linspace(q[valid].min(), q[valid].max(), 100)
    ax1.plot(xg, res.intercept + res.slope * xg, color="#222222",
             linewidth=2.0, linestyle="--",
             label=f"线性拟合 (r={res.rvalue:.2f}, p={res.pvalue:.3f})")
    ax1.set_xlabel("地图质量 Q(M)")
    ax1.set_ylabel("策略重要性 η_S(M)")
    ax1.set_title("地图质量与策略重要性")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.5, loc="best")

    for tier in ("阴间图", "普通图", "天胡图"):
        mask = np.array([t == tier for t in tiers])
        ax2.scatter(vs[mask], vu[mask], s=24, alpha=0.7,
                    color=TIER_COLORS[tier], label=tier, edgecolors="none")
    lim = [min(vs.min(), vu.min()), max(vs.max(), vu.max())]
    ax2.plot(lim, lim, color="#777777", linewidth=1.0, linestyle=":")
    ax2.set_xlabel("策略方差 V_S(M)")
    ax2.set_ylabel("局内方差 V_U(M)")
    ax2.set_title("策略重要性的绝对构成")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8.5, loc="best")

    fig.suptitle("逐图策略重要性（150 张地图）", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig5_strategy_importance.png"))
    plt.close(fig)


def figure_reward_cdf(rows: List[Dict[str, str]], out_dir: str) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 5.4), dpi=160)
    for s in STRATEGIES:
        vals = np.sort(np.array([float(r[s]) for r in rows], dtype=float))
        y = np.arange(1, len(vals) + 1) / len(vals)
        ax.step(vals, y, where="post", color=COLORS[s],
                linewidth=2.4 if s == "oracle" else 1.8,
                linestyle="--" if s == "oracle" else "-",
                label=LABELS[s])
    ax.set_xlabel("终局战力（暴毙记 0）")
    ax.set_ylabel("累计概率")
    ax.set_title("各策略收益的经验累积分布（3000 局/策略）")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig6_reward_cdf.png"))
    plt.close(fig)


def main() -> None:
    out_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(out_dir, "summary.json"), encoding="utf-8") as f:
        summary = json.load(f)
    rows = _read_csv(os.path.join(out_dir, "results.csv"))
    metrics = _read_csv(os.path.join(out_dir, "per_map_metrics.csv"))

    figure_variance(summary, out_dir)
    figure_strategy_importance(metrics, out_dir)
    figure_reward_cdf(rows, out_dir)
    print("Saved fig4_variance_decomposition.png, "
          "fig5_strategy_importance.png, fig6_reward_cdf.png")


if __name__ == "__main__":
    main()
