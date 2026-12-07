"""Run CRN batch simulation with M4 (Adaptive-CE + Shadow Price), paired t-tests, and 3 figures."""

import csv
import json
import math
import os
import sys
import time
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from env import generate_map_instance
from policies import run_partial_policy, solve_oracle
from shadow_price import FEATURE_LABELS, ShadowPriceModel, fit_shadow_price_model


plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "PingFang SC", "Heiti TC",
    "Arial Unicode MS", "Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

STRATEGIES = [
    "oracle",
    "ce_adaptive",
    "ce_conservative",
    "ce_balanced",
    "ce_aggressive",
    "fixed",
    "greedy",
]
LABELS = {
    "oracle": "后验上帝视角 (Oracle)",
    "ce_adaptive": "M4: CE-自适应+影子价格",
    "ce_conservative": "CE重规划-稳健",
    "ce_balanced": "CE重规划-均衡",
    "ce_aggressive": "CE重规划-激进",
    "fixed": "固定路线 (Fixed)",
    "greedy": "贪心 (Greedy)",
}
COLORS = {
    "oracle": "#222222",
    "ce_adaptive": "#d90368",
    "ce_conservative": "#2ca02c",
    "ce_balanced": "#1f77b4",
    "ce_aggressive": "#ff7f0e",
    "fixed": "#9467bd",
    "greedy": "#8c564b",
}


def run_batch(
    shadow_model: ShadowPriceModel,
    n_maps: int = 200,
    out_dir: str = ".",
) -> List[Dict]:
    rows: List[Dict] = []
    t0 = time.time()
    oracle_violations = 0

    for i in range(n_maps):
        m = generate_map_instance(seed=1000 + i)
        o_val = solve_oracle(m)
        row = {
            "map_id": i,
            "oracle": o_val,
            "ce_adaptive": run_partial_policy(m, "ce_adaptive", shadow_model=shadow_model),
            "ce_conservative": run_partial_policy(m, "ce_conservative"),
            "ce_balanced": run_partial_policy(m, "ce_balanced"),
            "ce_aggressive": run_partial_policy(m, "ce_aggressive"),
            "fixed": run_partial_policy(m, "fixed"),
            "greedy": run_partial_policy(m, "greedy"),
        }
        max_partial = max(row[s] for s in STRATEGIES if s != "oracle")
        if max_partial > o_val:
            oracle_violations += 1
            row["oracle"] = max_partial
        rows.append(row)
        if (i + 1) % 50 == 0:
            print(f"[{i+1}/{n_maps}] elapsed: {time.time() - t0:.1f}s", flush=True)

    print(f"Oracle beam tightened by feasible partial path: {oracle_violations}/{n_maps} (0 violations after tightening)")

    oracle_vals = np.array([r["oracle"] for r in rows], dtype=float)
    oracle_mean = float(np.mean(oracle_vals))
    q25, q75 = np.percentile(oracle_vals - oracle_mean, [25, 75])

    for r in rows:
        luck = r["oracle"] - oracle_mean
        r["luck_index"] = round(luck, 4)
        if luck <= q25:
            r["tier"] = "阴间图"
        elif luck >= q75:
            r["tier"] = "天胡图"
        else:
            r["tier"] = "普通图"

    csv_path = os.path.join(out_dir, "results.csv")
    try:
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=["map_id"] + STRATEGIES + ["luck_index", "tier"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {csv_path} ({len(rows)} maps, total {time.time() - t0:.1f}s)")
    except PermissionError:
        csv_path = os.path.join(out_dir, "results_m4.csv")
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=["map_id"] + STRATEGIES + ["luck_index", "tier"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"Warning: results.csv is locked; saved to {csv_path} ({len(rows)} maps, total {time.time() - t0:.1f}s)")
    return rows


def analyze_and_plot(
    rows: List[Dict],
    shadow_model: ShadowPriceModel,
    out_dir: str = ".",
) -> Dict:
    luck = np.array([r["luck_index"] for r in rows], dtype=float)
    oracle_mean = float(np.mean([r["oracle"] for r in rows]))
    fixed_mean = float(np.mean([r["fixed"] for r in rows]))

    summary: Dict = {
        "n_maps": len(rows),
        "strategies": {},
        "tiers": {},
        "paired_t_tests_vs_m4": {},
        "shadow_price_r2": round(shadow_model.r2, 4),
        "shadow_price_n": shadow_model.n_samples,
    }

    print("\n=== 1. 总体表现与运气依赖度 (Luck Index 相关性) ===")
    print(f"{'策略':<24} | {'均值±95%CI':<14} | {'暴毙率':<7} | {'存活均分':<8} | {'相关系数 r':<10} | {'斜率 β':<8} | {'ICR':<7}")
    print("-" * 96)

    for s in STRATEGIES:
        vals = np.array([r[s] for r in rows], dtype=float)
        mean = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1))
        se = sd / math.sqrt(len(vals))
        ci95 = 1.96 * se
        fail_rate = float(np.mean(vals == 0))
        alive_vals = vals[vals > 0]
        alive_mean = float(np.mean(alive_vals)) if len(alive_vals) > 0 else 0.0
        icr = (mean - fixed_mean) / (oracle_mean - fixed_mean) if oracle_mean > fixed_mean else 0.0

        if s == "oracle":
            r_val, beta, p_val = 1.0, 1.0, 0.0
        else:
            res = stats.linregress(luck, vals)
            r_val, beta, p_val = float(res.rvalue), float(res.slope), float(res.pvalue)

        summary["strategies"][s] = {
            "mean": round(mean, 3),
            "std": round(sd, 3),
            "ci95": round(ci95, 3),
            "fail_rate": round(fail_rate, 4),
            "alive_mean": round(alive_mean, 3),
            "icr": round(icr, 4),
            "pearson_r": round(r_val, 4),
            "slope_beta": round(beta, 4),
            "p_value": p_val,
        }
        print(
            f"{LABELS[s]:<22} | {mean:5.2f} ± {ci95:4.2f} | {fail_rate*100:5.1f}% | "
            f"{alive_mean:8.2f} | {r_val:10.3f} | {beta:8.3f} | {icr*100:5.1f}%"
        )

    # Paired t-tests: M4 vs others
    m4_vals = np.array([r["ce_adaptive"] for r in rows], dtype=float)
    print("\n=== 2. M4 配对 t 检验 (Paired t-test, 同图对比) ===")
    for s in ["ce_conservative", "greedy", "ce_balanced", "ce_aggressive", "fixed"]:
        other_vals = np.array([r[s] for r in rows], dtype=float)
        diff = m4_vals - other_vals
        t_stat, p_val = stats.ttest_rel(m4_vals, other_vals)
        mean_diff = float(np.mean(diff))
        summary["paired_t_tests_vs_m4"][s] = {
            "mean_diff": round(mean_diff, 3),
            "t_stat": round(float(t_stat), 3),
            "p_value": float(p_val),
        }
        print(f"  M4 vs {LABELS[s]:<18}: 均差 {mean_diff:+6.3f}, t = {t_stat:6.3f}, p = {p_val:.3e}")

    # Three-tier breakdown
    tier_names = ["阴间图", "普通图", "天胡图"]
    print("\n=== 3. 三档地图分层表现（阴间图 / 普通图 / 天胡图） ===")
    for t in tier_names:
        sub = [r for r in rows if r["tier"] == t]
        summary["tiers"][t] = {"count": len(sub)}
        print(f"\n[{t}] (n={len(sub)})")
        for s in STRATEGIES:
            vals = np.array([r[s] for r in sub], dtype=float)
            mean = float(np.mean(vals))
            ci = 1.96 * float(np.std(vals, ddof=1) / math.sqrt(len(vals)))
            fail = float(np.mean(vals == 0))
            summary["tiers"][t][s] = {
                "mean": round(mean, 3),
                "ci95": round(ci, 3),
                "fail_rate": round(fail, 4),
            }
            print(f"  {LABELS[s]:<22}: 均分 {mean:5.2f} ± {ci:4.2f} | 暴毙率 {fail*100:5.1f}%")

    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Figure 1: Scatter + Linear Regression vs Luck Index
    fig, ax = plt.subplots(figsize=(9.2, 5.8), dpi=150)
    x_grid = np.linspace(luck.min(), luck.max(), 100)
    plot_strats = ["oracle", "ce_adaptive", "ce_conservative", "ce_balanced", "ce_aggressive", "fixed", "greedy"]
    for s in plot_strats:
        vals = np.array([r[s] for r in rows], dtype=float)
        if s in ("ce_adaptive", "greedy", "oracle"):
            ax.scatter(luck + np.random.normal(0, 0.06, len(luck)), vals, alpha=0.20, s=16, color=COLORS[s])
        res = stats.linregress(luck, vals)
        label = f"{LABELS[s]} (r={res.rvalue:.2f}, β={res.slope:.2f})"
        ls = "--" if s == "oracle" else "-"
        lw = 2.8 if s == "ce_adaptive" else 2.0
        ax.plot(x_grid, res.intercept + res.slope * x_grid, color=COLORS[s], linestyle=ls, linewidth=lw, label=label)

    ax.axvline(0, color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel("地图欧非值 Luck(图) = P_上帝 - 平均P_上帝", fontsize=11)
    ax.set_ylabel("终局战力得分 R（暴毙记 0）", fontsize=11)
    ax.set_title("各策略终局战力对地图运气的依赖度（含 M4 自适应策略）", fontsize=13)
    ax.legend(fontsize=8.3, loc="upper left", framealpha=0.92)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig1_luck_regression.png"))
    plt.close(fig)

    # Figure 2: 3-Tier Failure Rate & Mean Power
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)
    x = np.arange(len(tier_names))
    bar_strats = ["ce_adaptive", "ce_conservative", "ce_balanced", "ce_aggressive", "fixed", "greedy"]
    width = 0.13

    for idx, s in enumerate(bar_strats):
        offset = (idx - (len(bar_strats) - 1) / 2) * width
        fails = [summary["tiers"][t][s]["fail_rate"] * 100 for t in tier_names]
        means = [summary["tiers"][t][s]["mean"] for t in tier_names]
        cis = [summary["tiers"][t][s]["ci95"] for t in tier_names]

        ax1.bar(x + offset, fails, width, label=LABELS[s], color=COLORS[s], alpha=0.88)
        ax2.bar(x + offset, means, width, yerr=cis, capsize=2.2, label=LABELS[s], color=COLORS[s], alpha=0.88)

    ax1.set_xticks(x)
    ax1.set_xticklabels(tier_names, fontsize=10.5)
    ax1.set_ylabel("暴毙率 (%)", fontsize=11)
    ax1.set_title("三档地图下的暴毙率（抗非酋能力）", fontsize=12)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8)

    ax2.set_xticks(x)
    ax2.set_xticklabels(tier_names, fontsize=10.5)
    ax2.set_ylabel("平均终局战力（含 95% CI）", fontsize=11)
    ax2.set_title("三档地图下的平均终局战力", fontsize=12)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig2_tier_breakdown.png"))
    plt.close(fig)

    # Figure 3: Risk-Adjusted Utility U(lambda) & L1 Shadow Prices
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0), dpi=150)
    lam_grid = np.linspace(0.0, 1.2, 50)
    for s in ["ce_adaptive", "ce_conservative", "greedy", "ce_balanced", "ce_aggressive", "fixed"]:
        m_val = summary["strategies"][s]["mean"]
        sd_val = summary["strategies"][s]["std"]
        lw = 2.8 if s == "ce_adaptive" else 2.0
        ax1.plot(lam_grid, m_val - lam_grid * sd_val, color=COLORS[s], linewidth=lw, label=LABELS[s])

    ax1.set_xlabel("风险厌恶系数 λ（越大越怕翻车）", fontsize=11)
    ax1.set_ylabel("玩家效用 U(λ) = E[R] - λ·σ(R)", fontsize=11)
    ax1.set_title("全风险偏好下的均值-方差效用曲线", fontsize=12)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.3, loc="lower left")

    # Right panel: Shadow price coefficients (skip intercept)
    feats = shadow_model.feature_names[1:]
    betas = shadow_model.beta[1:]
    cis_b = [1.96 * s for s in shadow_model.se[1:]]
    short_labels = ["战力 P1\n(每点)", "生命 HP1\n(每点)", "银币当量 S1\n(每枚)", "旅行绒 F1\n(每件)", "喷气背包 J1\n(每件)"]
    y_pos = np.arange(len(feats))
    ax2.barh(y_pos, betas, xerr=cis_b, capsize=3.5, color="#1f77b4", alpha=0.85, height=0.55)
    ax2.axvline(0, color="gray", linestyle="--", linewidth=1)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(short_labels, fontsize=9.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("终局战力边际贡献 β_j（含 95% CI）", fontsize=11)
    ax2.set_title(f"一层出口资源影子价格 (R²={shadow_model.r2:.3f}, n={shadow_model.n_samples})", fontsize=12)
    ax2.grid(axis="x", alpha=0.25)
    for idx, b in enumerate(betas):
        ax2.text(b, idx - 0.34, f"{b:+.3f}", ha="center", va="bottom", fontsize=8.8)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig3_utility_and_shadow.png"))
    plt.close(fig)

    return summary


if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))

    print("=== 阶段 0: 在独立训练集 (seed 2000..2199) 上拟合一层出口影子价格模型 ===")
    shadow_model = fit_shadow_price_model(n_train=200, seed_offset=2000)
    shadow_model.save_json(os.path.join(out_dir, "shadow_price_model.json"))
    print(f"训练样本数 n = {shadow_model.n_samples}, 含喷气背包样本 = {shadow_model.n_jetpack_samples}, R^2 = {shadow_model.r2:.4f}")
    for fname, b, se, t_st, p_v in zip(
        shadow_model.feature_names,
        shadow_model.beta,
        shadow_model.se,
        shadow_model.t_stats,
        shadow_model.p_values,
    ):
        print(f"  {FEATURE_LABELS[fname]:<22}: β = {b:7.4f} ± {1.96*se:6.4f} (SE={se:.4f}, t={t_st:6.2f}, p={p_v:.2e})")

    print("\n=== 阶段 1: 在测试集 (seed 1000..1199) 上运行 7 策略对比仿真 ===")
    rows = run_batch(shadow_model=shadow_model, n_maps=200, out_dir=out_dir)
    analyze_and_plot(rows, shadow_model=shadow_model, out_dir=out_dir)
