"""Run the one-layer v2 experiment with multiple event seeds per map.

Each map layout is fixed by map_seed; event_seed redraws encounter outcomes
and the shop shelf.  Oracle-C is solved exactly on every realized event seed.
"""

import csv
import json
import math
import os
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from config import DEFAULT_CONFIG
from env import generate_map_layout, realize_events
from policies import run_episode, solve_oracle_c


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
    "oracle": "Oracle-C（全信息精确）",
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


def _agg(vals: np.ndarray) -> Dict[str, float]:
    mean = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    ci = 1.96 * sd / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
    alive = vals[vals > 0]
    sorted_vals = np.sort(vals)
    k = max(1, int(math.ceil(0.05 * len(sorted_vals))))
    cvar95 = float(np.mean(sorted_vals[:k]))
    return {
        "mean": round(mean, 3),
        "std": round(sd, 3),
        "ci95": round(ci, 3),
        "fail_rate": round(float(np.mean(vals == 0)), 4),
        "alive_mean": round(float(np.mean(alive)), 3) if len(alive) else 0.0,
        "cvar95": round(cvar95, 3),
    }


def run_batch(
    n_maps: int = 100,
    n_event_seeds: int = 5,
    cfg=DEFAULT_CONFIG,
    map_seed_offset: int = 1000,
) -> List[Dict]:
    rows: List[Dict] = []
    t0 = time.time()
    violations = 0

    for i in range(n_maps):
        layout = generate_map_layout(map_seed_offset + i, cfg)
        map_rows: List[Dict] = []
        for e in range(n_event_seeds):
            m = realize_events(layout, e, cfg)
            o_val = solve_oracle_c(m, cfg)
            row = {
                "map_id": i,
                "map_seed": map_seed_offset + i,
                "event_seed": e,
                "oracle": o_val,
            }
            for s in STRATEGIES:
                if s == "oracle":
                    continue
                row[s] = run_episode(m, s, cfg)[0]

            max_partial = max(row[s] for s in STRATEGIES if s != "oracle")
            if max_partial > o_val:
                violations += 1
                row["oracle_violation"] = 1
            else:
                row["oracle_violation"] = 0
            map_rows.append(row)

        q_m = float(np.mean([r["oracle"] for r in map_rows]))
        for r in map_rows:
            r["map_quality"] = round(q_m, 4)
            r["event_luck"] = round(r["oracle"] - q_m, 4)
        rows.extend(map_rows)

        if (i + 1) % 10 == 0:
            print(f"[{i + 1}/{n_maps}] maps, elapsed {time.time() - t0:.1f}s", flush=True)

    if violations:
        print(f"WARNING: {violations} event instances had a policy above Oracle-C; check the DP.")
    else:
        print("Oracle-C upper-bound check: no violations.")

    assign_tiers(rows)
    return rows


def assign_tiers(rows: List[Dict]) -> None:
    """Tiers are based on map quality Q(M), not on event-level luck."""
    q_vals = np.array([r["map_quality"] for r in rows], dtype=float)
    unique_q = np.array(sorted(set(q_vals)))
    q25, q75 = np.percentile(unique_q, [25, 75])
    for r in rows:
        q = r["map_quality"]
        if q <= q25:
            r["tier"] = "阴间图"
        elif q >= q75:
            r["tier"] = "天胡图"
        else:
            r["tier"] = "普通图"


def analyze_and_plot(
    rows: List[Dict],
    n_event_seeds: int,
    out_dir: str = ".",
    quality_label: str = "Oracle-C 均值",
) -> Dict:
    summary: Dict = {
        "n_maps": len({r["map_id"] for r in rows}),
        "n_event_seeds": n_event_seeds,
        "n_instances": len(rows),
        "strategies": {},
        "tiers": {},
        "paired_t_tests_vs_fixed": {},
        "map_quality": {},
        "event_luck": {},
    }

    fixed_vals = np.array([r["fixed"] for r in rows], dtype=float)
    oracle_vals = np.array([r["oracle"] for r in rows], dtype=float)
    fixed_mean = float(np.mean(fixed_vals))
    oracle_mean = float(np.mean(oracle_vals))

    print("\n=== 1. 总体表现（同一地图多种事件种子） ===")
    print(f"{'策略':<22} | {'均值±95%CI':<15} | {'暴毙率':<7} | {'存活均分':<8} | {'CVaR95':<8} | {'ICR':<7}")
    print("-" * 90)
    for s in STRATEGIES:
        vals = np.array([r[s] for r in rows], dtype=float)
        agg = _agg(vals)
        icr = (agg["mean"] - fixed_mean) / (oracle_mean - fixed_mean) if oracle_mean > fixed_mean else 0.0
        summary["strategies"][s] = {**agg, "icr": round(icr, 4)}
        print(
            f"{LABELS[s]:<20} | {agg['mean']:5.2f} ± {agg['ci95']:4.2f} | "
            f"{agg['fail_rate'] * 100:5.1f}% | {agg['alive_mean']:8.2f} | "
            f"{agg['cvar95']:8.2f} | {icr * 100:5.1f}%"
        )

    print("\n=== 2. 相对固定路线的配对 t 检验 ===")
    for s in STRATEGIES:
        if s == "fixed":
            continue
        vals = np.array([r[s] for r in rows], dtype=float)
        diff = vals - fixed_vals
        t_stat, p_val = stats.ttest_rel(vals, fixed_vals)
        summary["paired_t_tests_vs_fixed"][s] = {
            "mean_diff": round(float(np.mean(diff)), 3),
            "t_stat": round(float(t_stat), 3),
            "p_value": float(p_val),
        }
        print(f"  {LABELS[s]:<16}: 均差 {np.mean(diff):+6.3f}, t = {t_stat:6.3f}, p = {p_val:.3e}")

    print("\n=== 3. 三档地图（按 Q(M) 分层） ===")
    tier_names = ["阴间图", "普通图", "天胡图"]
    for tier in tier_names:
        sub = [r for r in rows if r["tier"] == tier]
        summary["tiers"][tier] = {"count": len(sub)}
        print(f"\n[{tier}] (n={len(sub)})")
        for s in STRATEGIES:
            vals = np.array([r[s] for r in sub], dtype=float)
            agg = _agg(vals)
            summary["tiers"][tier][s] = agg
            print(
                f"  {LABELS[s]:<20}: 均分 {agg['mean']:5.2f} ± {agg['ci95']:4.2f} | "
                f"暴毙率 {agg['fail_rate'] * 100:5.1f}% | CVaR95 {agg['cvar95']:6.2f}"
            )

    # Map-level quality and event-level luck.
    map_q = np.array([r["map_quality"] for r in rows], dtype=float)
    ev_luck = np.array([r["event_luck"] for r in rows], dtype=float)
    summary["map_quality"] = {
        "mean": round(float(np.mean(map_q)), 3),
        "std": round(float(np.std(map_q, ddof=1)), 3),
        "min": round(float(np.min(map_q)), 3),
        "max": round(float(np.max(map_q)), 3),
    }
    summary["event_luck"] = {
        "mean": round(float(np.mean(ev_luck)), 3),
        "std": round(float(np.std(ev_luck, ddof=1)), 3),
        "min": round(float(np.min(ev_luck)), 3),
        "max": round(float(np.max(ev_luck)), 3),
    }

    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Figure 1: strategy reward vs map quality Q(M), one point per map.
    fig, ax = plt.subplots(figsize=(9.2, 5.8), dpi=150)
    map_ids = sorted({r["map_id"] for r in rows})
    q_by_map = {
        mid: float(np.mean([r["map_quality"] for r in rows if r["map_id"] == mid]))
        for mid in map_ids
    }
    x_q = np.array([q_by_map[mid] for mid in map_ids], dtype=float)
    x_grid = np.linspace(x_q.min(), x_q.max(), 100)
    for s in STRATEGIES:
        y = np.array([
            np.mean([r[s] for r in rows if r["map_id"] == mid]) for mid in map_ids
        ], dtype=float)
        if s in ("oracle", "ce_balanced", "greedy"):
            ax.scatter(x_q + np.random.normal(0, 0.04, len(x_q)), y, alpha=0.25, s=14, color=COLORS[s])
        res = stats.linregress(x_q, y)
        ax.plot(
            x_grid,
            res.intercept + res.slope * x_grid,
            color=COLORS[s],
            linewidth=2.6 if s in ("oracle", "ce_balanced") else 1.8,
            linestyle="--" if s == "oracle" else "-",
            label=f"{LABELS[s]} (r={res.rvalue:.2f}, β={res.slope:.2f})",
        )

    ax.set_xlabel(f"地图质量 Q(M) = 该图多个事件种子的{quality_label}", fontsize=11)
    ax.set_ylabel("终局战力（暴毙记 0）", fontsize=11)
    ax.set_title("策略收益对地图质量的依赖（一层 v2）", fontsize=13)
    ax.legend(fontsize=8.3, loc="upper left", framealpha=0.92)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig1_luck_regression.png"))
    plt.close(fig)

    # Figure 2: tier breakdown.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)
    x = np.arange(len(tier_names))
    width = 0.13
    for idx, s in enumerate(STRATEGIES):
        offset = (idx - (len(STRATEGIES) - 1) / 2) * width
        fails = [summary["tiers"][t][s]["fail_rate"] * 100 for t in tier_names]
        means = [summary["tiers"][t][s]["mean"] for t in tier_names]
        cis = [summary["tiers"][t][s]["ci95"] for t in tier_names]
        ax1.bar(x + offset, fails, width, label=LABELS[s], color=COLORS[s], alpha=0.88)
        ax2.bar(x + offset, means, width, yerr=cis, capsize=2.2, label=LABELS[s], color=COLORS[s], alpha=0.88)

    for ax in (ax1, ax2):
        ax.set_xticks(x)
        ax.set_xticklabels(tier_names, fontsize=10.5)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    ax1.set_ylabel("暴毙率 (%)", fontsize=11)
    ax1.set_title("三档地图下的暴毙率", fontsize=12)
    ax2.set_ylabel("平均终局战力（含 95% CI）", fontsize=11)
    ax2.set_title("三档地图下的平均终局战力", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig2_tier_breakdown.png"))
    plt.close(fig)

    # Figure 3: risk-return scatter.
    fig, ax = plt.subplots(figsize=(7.6, 5.4), dpi=150)
    for s in STRATEGIES:
        st = summary["strategies"][s]
        ax.scatter(st["fail_rate"] * 100, st["mean"], s=90, color=COLORS[s], label=LABELS[s])
        ax.errorbar(
            st["fail_rate"] * 100, st["mean"], yerr=st["ci95"],
            fmt="none", ecolor=COLORS[s], capsize=3, alpha=0.8,
        )
        ax.annotate(LABELS[s], (st["fail_rate"] * 100, st["mean"]),
                    textcoords="offset points", xytext=(6, 5), fontsize=8.5)
    ax.set_xlabel("暴毙率 (%)", fontsize=11)
    ax.set_ylabel("平均终局战力", fontsize=11)
    ax.set_title("风险-收益权衡（一层 v2）", fontsize=12)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig3_risk_return.png"))
    plt.close(fig)

    return summary


if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))
    n_maps = 100
    n_event_seeds = 5
    print(f"=== 一层 v2：{n_maps} 张地图 × {n_event_seeds} 个事件种子 ===")
    rows = run_batch(n_maps=n_maps, n_event_seeds=n_event_seeds)

    csv_path = os.path.join(out_dir, "results.csv")
    fieldnames = [
        "map_id", "map_seed", "event_seed", "oracle",
        "ce_conservative", "ce_balanced", "ce_aggressive", "fixed", "greedy",
        "map_quality", "event_luck", "tier", "oracle_violation",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {csv_path} ({len(rows)} instances)")

    analyze_and_plot(rows, n_event_seeds=n_event_seeds, out_dir=out_dir)
