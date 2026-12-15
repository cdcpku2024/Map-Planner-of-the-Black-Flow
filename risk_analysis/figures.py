"""Figures for the one-layer experiment's risk and robustness section."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np


# Match the strategy colors in the group's existing single-layer figures.
COLORS = {
    "ce_conservative": "#2ca02c",
    "ce_balanced": "#1f77b4",
    "ce_aggressive": "#ff7f0e",
    "fixed": "#9467bd",
    "greedy": "#8c564b",
}
NEUTRAL = "#36475a"
MUTED = "#596675"
GRID = "#dce3ea"
STYLE = {
    "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#b4bfca",
    "axes.labelcolor": NEUTRAL,
    "text.color": "#1f2d3d",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.axisbelow": True,
    "savefig.dpi": 220,
}
INTERVAL_NOTE = "误差线为整图配对重抽的 95% 百分位区间"


def save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def horizontal_interval(ax, y: float, lo: float | None, hi: float | None, color: str) -> None:
    if lo is not None and hi is not None:
        ax.hlines(y, lo, hi, color=color, alpha=0.65, linewidth=1.8)
        ax.plot([lo, hi], [y, y], "|", color=color, alpha=0.65, markersize=6)


def plot_risk_return(path: Path, rows: list[dict], pairs: list[dict], summary: dict) -> None:
    fig, (ax, contrasts) = plt.subplots(1, 2, figsize=(12.7, 4.7), layout="constrained",
                                      gridspec_kw={"width_ratios": [1.15, 1]})
    ax.set_title("(a) 平均收益与下尾表现", pad=10)
    offsets = {"ce_conservative": (-8, 11), "ce_balanced": (0, 15), "ce_aggressive": (8, -10),
               "fixed": (7, 11), "greedy": (-8, -12)}
    for row in rows:
        strategy = row["strategy"]
        x, y = row["mean"], row["cvar_10"]
        color = COLORS[strategy]
        horizontal_interval(ax, y, row["mean_t_lo"], row["mean_t_hi"], color)
        ax.vlines(x, row["cvar_10_lo"], row["cvar_10_hi"], color=color, alpha=0.65, linewidth=1.8)
        ax.plot([x, x], [row["cvar_10_lo"], row["cvar_10_hi"]], "_", color=color, alpha=0.65)
        ax.scatter(x, y, s=66, color=color, edgecolor="white", linewidth=0.8, zorder=4)
        dx, dy = offsets[strategy]
        align = "center" if dx == 0 else ("left" if dx > 0 else "right")
        ax.annotate(row["label"], (x, y), xytext=(dx, dy), textcoords="offset points",
                    ha=align, va="center", color=NEUTRAL, fontsize=10, zorder=5,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 0.8})
    ax.set(xlabel="平均终局战力", ylabel="最差 10% 对局的平均战力")
    ax.grid(color=GRID)
    ax.margins(x=0.19, y=0.09)

    lookup = {(r["strategy_b"], r["group"], r["metric"]): r for r in pairs}
    topics = [("overall", "mean_diff", "总体均分差"), ("bad_q3", "mean_diff", "阴间图均分差"),
              ("overall", "cvar_10_diff", "下尾均值差")]
    labels = {r["strategy"]: r["label"] for r in rows}
    contrasts.set_title("(b) CE-稳健减去两种对照策略", pad=10)
    contrasts.axvline(0, color="#748397", linewidth=1.0)
    for strategy, offset, marker in (("ce_balanced", -0.15, "o"), ("greedy", 0.15, "D")):
        color = COLORS[strategy]
        for i, (group, key, _) in enumerate(topics):
            result = lookup[strategy, group, key]
            ci = "t_ci" if key == "mean_diff" else "ci"
            y = i + offset
            horizontal_interval(contrasts, y, result[f"{ci}_low"], result[f"{ci}_high"], color)
            contrasts.scatter(result["estimate"], y, s=40, marker=marker, color=color, zorder=3,
                              label=labels[strategy] if i == 0 else None)
    contrasts.set_yticks(range(len(topics)), [label for _, _, label in topics])
    contrasts.set_ylim(len(topics) - 0.48, -0.98)
    contrasts.grid(axis="x", color=GRID)
    contrasts.margins(x=0.11)
    contrasts.set_xlabel("配对差（战力分）")
    contrasts.legend(loc="upper center", frameon=False, ncols=2, fontsize=10)
    fig.supxlabel(f"{summary['map_count']} 张图 × 每图 {summary['events_per_map']} 个事件"
                  "   ·   95% 区间采用地图级 t 法（均分）和整图 bootstrap（下尾）",
                  fontsize=9.5, color=MUTED)
    save(fig, path)


def plot_cdf(path: Path, scores: np.ndarray, pmf: np.ndarray, rows: list[dict], n_games: int) -> None:
    fig, (full, tail) = plt.subplots(1, 2, figsize=(11.0, 4.7), layout="constrained")
    fig.suptitle(f"终局战力的经验累积分布（每种策略 {n_games:,} 局）", fontsize=15, fontweight="bold")
    styles = ["solid", (0, (6, 2)), (0, (3, 2)), (0, (7, 2, 1, 2)), (0, (1, 1.5))]
    x = np.r_[-1, scores, scores[-1] + 1]
    for row, mass, style in zip(rows, pmf, styles):
        color = COLORS[row["strategy"]]
        y = np.r_[0, np.cumsum(mass), 1]
        for ax in (full, tail):
            ax.step(x, y, where="post", color=color, linewidth=2.1, linestyle=style, label=row["label"])
    for ax in (full, tail):
        ax.set_xlabel("终局战力（失败记 0）")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(color=GRID)
    full.set(title="全部收益", ylabel="收益不超过横轴值的比例", xlim=(-0.3, scores[-1] + 0.3), ylim=(0, 1.025))
    tail_right = min(scores[-1] + 0.3, max(1.3, max(row["q10"] for row in rows) + 1.3))
    tail_top = max(0.22, min(0.58, max(row["failure_rate"] for row in rows) + 0.07))
    tail.set(title="下尾放大", xlim=(-0.3, tail_right), ylim=(0, tail_top))
    tail.axhline(0.10, color=NEUTRAL, linewidth=1.0, alpha=0.8)
    tail.text(0.985, 0.10, "10%", transform=tail.get_yaxis_transform(),
              ha="right", va="bottom", fontsize=9, color=NEUTRAL,
              bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5})
    fig.legend(handles=full.get_lines(), loc="outside lower center", ncols=len(rows), frameon=False, fontsize=10)
    save(fig, path)


def plot_bad_maps(path: Path, rows: list[dict], summary: dict) -> None:
    calibration = summary.get("calibration_sensitivity")
    panels = 3 if calibration else 2
    fig, axes = plt.subplots(1, panels, figsize=(4.3 * panels + 1, 4.9), sharey=True, layout="constrained")
    bad = summary["bad_map_groups"]["bad_q3"]
    fig.suptitle(f"总体与阴间图表现（地图质量 ≤ {bad['threshold']:.4g}）", fontsize=15, fontweight="bold")
    for ax, metric, xlabel in zip(axes[:2], ("mean", "success_rate"), ("平均终局战力", "通关率")):
        for y, row in enumerate(rows):
            color = COLORS[row["strategy"]]
            for key, offset, marker, filled in ((metric, -0.15, "o", False), (f"bad_q3_{metric}", 0.15, "D", True)):
                horizontal_interval(ax, y + offset, row[f"{key}_lo"], row[f"{key}_hi"], color)
                ax.scatter(row[key], y + offset, marker=marker, s=43, edgecolor=color,
                           facecolor=color if filled else "white", linewidth=1.4, zorder=4)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", color=GRID)
        ax.margins(x=0.12)
    axes[0].set_yticks(range(len(rows)), [row["label"] for row in rows])
    axes[0].set_ylim(len(rows) - 0.55, -0.55)
    axes[1].xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[1].set_xlim(right=1.012)
    note = INTERVAL_NOTE
    if calibration:
        axes[0].set_title("(a) 收益")
        axes[1].set_title("(b) 通关")
        ax = axes[2]
        ax.set_title("(c) 只重抽标定种子")
        ax.axvline(0, color=NEUTRAL, linewidth=1)
        for y, row in enumerate(rows):
            lo, hi = calibration["low_mean_range_95"][row["strategy"]]
            reference = row["bad_q3_mean"]
            horizontal_interval(ax, y, lo - reference, hi - reference, COLORS[row["strategy"]])
        ax.grid(axis="x", color=GRID)
        ax.margins(x=0.10)
        ax.set_xlabel("重新分组后阴间图均分的变化（分）")
        note = ("(a)(b) 为整图配对重抽的 95% 区间。"
                f"(c) 为固定评估成绩时变化量的中间 95% 范围，原阴间图平均留在该档的比例为 {calibration['original_low_retention']:.1%}。")
    marks = [Line2D([], [], linestyle="none", marker=marker, markerfacecolor=face,
                    markeredgecolor=NEUTRAL, markersize=7) for marker, face in (("o", "white"), ("D", NEUTRAL))]
    legend = fig.legend(marks, [f"全部 {summary['map_count']} 张图", f"阴间图 {bad['map_count']} 张"],
                       loc="outside lower center", ncols=2, frameon=False,
                       title=note, title_fontsize=9)
    legend.get_title().set_color(MUTED)
    save(fig, path)


def plot_decomposition(path: Path, pairs: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), sharex=True, sharey=True, layout="constrained")
    fig.suptitle("均值差分解（CE-稳健减 CE-均衡）", fontsize=15, fontweight="bold")
    lookup = {(row["group"], row["metric"]): row for row in pairs if row["strategy_b"] == "ce_balanced"}
    effects = (("success_rate_component", "通关率项", "#1f77b4"),
               ("success_mean_component", "通关均分项", "#b65c2a"),
               ("mean_diff", "均分差", NEUTRAL))
    for ax, scope, label in zip(axes, ("overall", "bad_q3"), ("总体", "阴间图")):
        n_maps = lookup[(scope, "mean_diff")]["n_maps"]
        ax.set(title=f"{label}（{n_maps} 张图）", xlabel="战力分")
        ax.axvline(0, linewidth=1.05, color="#708198")
        ax.grid(axis="x", color=GRID)
        for y, (key, _, color) in enumerate(effects):
            result = lookup[(scope, key)]
            estimate = result["estimate"]
            if estimate is None:
                ax.text(0, y, "NA", ha="center", va="center", color=MUTED)
                continue
            ax.barh(y, estimate, height=0.4, color=color, alpha=0.27)
            horizontal_interval(ax, y, result["ci_low"], result["ci_high"], color)
            ax.scatter(estimate, y, s=33, color=color, zorder=4)
            ax.annotate(f"{estimate:+.2f}", (estimate, y), xytext=(0, 11), textcoords="offset points",
                        ha="center", va="bottom", fontsize=10, color=color)
        ax.margins(x=0.13)
    axes[0].set_yticks(range(len(effects)), [label for _, label, _ in effects])
    axes[0].set_ylim(len(effects) - 0.4, -0.65)
    fig.supxlabel(INTERVAL_NOTE, fontsize=9, color=MUTED)
    save(fig, path)


def write_figures(out: Path, scores: np.ndarray, pmf: np.ndarray, rows: list[dict], pairs: list[dict], summary: dict) -> None:
    with plt.rc_context(STYLE):
        plot_risk_return(out / "fig_risk_return.png", rows, pairs, summary)
        plot_cdf(out / "fig_reward_cdf.png", scores, pmf, rows, summary["evaluation_environments"])
        plot_bad_maps(out / "fig_bad_map_performance.png", rows, summary)
        plot_decomposition(out / "fig_ce_decomposition.png", pairs)
