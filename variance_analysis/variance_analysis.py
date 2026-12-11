"""Section 2 (#1): Orthogonal Variance Decomposition and CRN Inference.

Reads sim_v2_one_layer/results.csv and produces:
  - variance_components.csv   (CRN-Orth and RE-ANOVA for 5-pool and 4-pool)
  - pairwise_crn_tests.csv    (10 strategy pairs with CRN paired t, VR, Holm/BH)
  - variance_summary.json     (complete point estimates + 4000x map-cluster CIs)
  - table_variance.md         (Table 2-1 formatted for §2)
  - fig_2_1_variance_crn.png  (Figure 2-1 dual-panel plot)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

# Allow running both as `python variance_analysis/variance_analysis.py` and from inside the folder.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from shared_inference import (  # noqa: E402
    DEFAULT_BOOT_DRAWS,
    DEFAULT_SEED,
    load_balanced_results,
    map_cluster_bootstrap,
    pairwise_strategy_tests,
)

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "PingFang SC", "Heiti TC",
    "Arial Unicode MS", "Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

POOL_5 = ["ce_conservative", "ce_balanced", "ce_aggressive", "fixed", "greedy"]
POOL_4 = ["ce_conservative", "ce_balanced", "ce_aggressive", "greedy"]

SHORT = {
    "ce_conservative": "CE-稳健",
    "ce_balanced": "CE-均衡",
    "ce_aggressive": "CE-激进",
    "fixed": "固定",
    "greedy": "贪心",
}


def compute_crn_orth_components(Y: np.ndarray) -> Dict[str, float]:
    """Fixed equal-weight strategy pool + CRN covariance-adjusted orthogonal decomposition.

    Y has shape (N_maps, T_events, K_strategies).
    """
    n_maps, n_events, k_strats = Y.shape
    cell = Y.mean(axis=1)                   # (N, K)
    map_mean = cell.mean(axis=1)            # (N,)
    strat_mean = cell.mean(axis=0)          # (K,)
    grand = float(strat_mean.mean())

    centered = Y - cell[:, None, :]         # (N, T, K)
    avg_cov = np.einsum("ntj,ntk->jk", centered, centered) / (n_maps * (n_events - 1))

    tr_sigma = float(np.trace(avg_cov))
    sum_sigma = float(np.sum(avg_cov))
    avg_diag = tr_sigma / k_strats
    avg_offdiag = (sum_sigma - tr_sigma) / (k_strats * (k_strats - 1))

    ss_ms = n_events * float(np.sum((cell - map_mean[:, None] - strat_mean[None, :] + grand) ** 2))
    var_map_m = float(np.sum((map_mean - grand) ** 2) / (n_maps - 1))
    var_strat_pop = float(np.sum((strat_mean - grand) ** 2) / k_strats)

    s2_eps = avg_diag
    s2_m = var_map_m - (sum_sigma / (k_strats * k_strats)) / n_events
    s2_ms = (ss_ms / (n_events * (n_maps - 1) * k_strats)) - (tr_sigma - sum_sigma / k_strats) / (k_strats * n_events)
    s2_s = var_strat_pop - ss_ms / (n_events * n_maps * (n_maps - 1) * k_strats)

    comp_sum = s2_m + s2_s + s2_ms + s2_eps
    obs_var = float(np.var(Y, ddof=1))

    share_m = s2_m / comp_sum
    share_s = s2_s / comp_sum
    share_ms = s2_ms / comp_sum
    share_eps = s2_eps / comp_sum

    # Average pairwise within-map correlation across strategy pairs
    stds = np.sqrt(np.diag(avg_cov))
    denom = np.outer(stds, stds)
    corr_mat = np.divide(avg_cov, denom, out=np.zeros_like(avg_cov), where=denom > 0)
    off_mask = ~np.eye(k_strats, dtype=bool)
    avg_corr = float(corr_mat[off_mask].mean())

    return {
        "sigma2_map": float(s2_m),
        "sigma2_strategy": float(s2_s),
        "sigma2_interaction": float(s2_ms),
        "sigma2_within": float(s2_eps),
        "component_sum": float(comp_sum),
        "obs_var": float(obs_var),
        "share_map": float(share_m),
        "share_strategy": float(share_s),
        "share_interaction": float(share_ms),
        "share_within": float(share_eps),
        "share_broad_luck": float(share_m + share_eps),
        "share_broad_strategy": float(share_s + share_ms),
        "interaction_to_strategy_ratio": float(s2_ms / s2_s) if abs(s2_s) > 1e-12 else float("nan"),
        "avg_diag_cov": float(avg_diag),
        "avg_offdiag_cov": float(avg_offdiag),
        "avg_within_corr": float(avg_corr),
    }


def compute_re_anova_components(Y: np.ndarray) -> Dict[str, float]:
    """Balanced two-way random-effects ANOVA (matches sim_v2_one_layer/run_parallel.py)."""
    n_maps, n_events, k_strats = Y.shape
    grand = float(Y.mean())
    cell = Y.mean(axis=1)
    map_mean = cell.mean(axis=1)
    strat_mean = cell.mean(axis=0)

    ms_e = float(Y.var(axis=1, ddof=1).mean())
    ss_ab = float(n_events * np.sum((cell - map_mean[:, None] - strat_mean[None, :] + grand) ** 2))
    ms_ab = ss_ab / ((n_maps - 1) * (k_strats - 1))
    ms_a = float(n_events * k_strats * np.sum((map_mean - grand) ** 2) / (n_maps - 1))
    ms_b = float(n_events * n_maps * np.sum((strat_mean - grand) ** 2) / (k_strats - 1))

    s2_eps = ms_e
    s2_ms = (ms_ab - ms_e) / n_events
    s2_m = (ms_a - ms_ab) / (n_events * k_strats)
    s2_s = (ms_b - ms_ab) / (n_events * n_maps)
    comp_sum = s2_m + s2_s + s2_ms + s2_eps
    obs_var = float(np.var(Y, ddof=1))

    return {
        "sigma2_map": float(s2_m),
        "sigma2_strategy": float(s2_s),
        "sigma2_interaction": float(s2_ms),
        "sigma2_within": float(s2_eps),
        "component_sum": float(comp_sum),
        "obs_var": float(obs_var),
        "share_map": float(s2_m / comp_sum),
        "share_strategy": float(s2_s / comp_sum),
        "share_interaction": float(s2_ms / comp_sum),
        "share_within": float(s2_eps / comp_sum),
        "share_broad_luck": float((s2_m + s2_eps) / comp_sum),
        "share_broad_strategy": float((s2_s + s2_ms) / comp_sum),
        "ms_a": float(ms_a),
        "ms_b": float(ms_b),
        "ms_ab": float(ms_ab),
        "ms_e": float(ms_e),
    }


def _round_metrics(metrics: Dict[str, Dict[str, float]], digits: int = 4) -> Dict[str, Dict[str, float]]:
    out = {}
    for k, v in metrics.items():
        out[k] = {
            sub_k: (round(float(sub_v), digits) if np.isfinite(sub_v) else None)
            for sub_k, sub_v in v.items()
        }
    return out


def _fmt_val_ci(m: Dict[str, float], scale: float = 1.0, digits: int = 2, suffix: str = "") -> str:
    est = m["estimate"] * scale
    lo = m["ci_low"] * scale
    hi = m["ci_high"] * scale
    return f"{est:.{digits}f}{suffix} [{lo:.{digits}f}, {hi:.{digits}f}]"


def _write_table_md(
    out_path: str,
    boot5_crn: Dict[str, Dict[str, float]],
    boot4_crn: Dict[str, Dict[str, float]],
    boot5_re: Dict[str, Dict[str, float]],
) -> None:
    rows = [
        ("地图先天构型 $M$", "sigma2_map", "share_map"),
        ("策略选择 $S$", "sigma2_strategy", "share_strategy"),
        ("地图×策略交互 $M\\times S$", "sigma2_interaction", "share_interaction"),
        ("局内随机事件 $\\varepsilon$", "sigma2_within", "share_within"),
    ]
    lines = [
        "| 方差来源 | 5 策略池分量 [95% CI] | 5 策略池占比 [95% CI] | 4 自适应池分量 [95% CI] | 4 自适应池占比 [95% CI] |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, comp_k, share_k in rows:
        lines.append(
            f"| {label} | "
            f"{_fmt_val_ci(boot5_crn[comp_k], 1.0, 2)} | "
            f"{_fmt_val_ci(boot5_crn[share_k], 100.0, 1, '%')} | "
            f"{_fmt_val_ci(boot4_crn[comp_k], 1.0, 2)} | "
            f"{_fmt_val_ci(boot4_crn[share_k], 100.0, 1, '%')} |"
        )
    lines.append(
        f"| **广义运气 ($M+\\varepsilon$)** | — | "
        f"**{_fmt_val_ci(boot5_crn['share_broad_luck'], 100.0, 1, '%')}** | — | "
        f"**{_fmt_val_ci(boot4_crn['share_broad_luck'], 100.0, 1, '%')}** |"
    )
    lines.append(
        f"| **广义策略 ($S+M\\times S$)** | — | "
        f"**{_fmt_val_ci(boot5_crn['share_broad_strategy'], 100.0, 1, '%')}** | — | "
        f"**{_fmt_val_ci(boot4_crn['share_broad_strategy'], 100.0, 1, '%')}** |"
    )
    lines.append(
        f"| 分量之和 / 观测总方差 | "
        f"`{boot5_crn['component_sum']['estimate']:.4f}` / `{boot5_crn['obs_var']['estimate']:.4f}` | 100.0% | "
        f"`{boot4_crn['component_sum']['estimate']:.4f}` / `{boot4_crn['obs_var']['estimate']:.4f}` | 100.0% |"
    )
    lines.append("")
    lines.append(
        f"> 注：采用固定策略池与 CRN 组内协方差修正正交估计量（`CRN-Orth`），表内各方差占比均以对应策略池的四项无偏分量之和"
        f"（5 策略池 `{boot5_crn['component_sum']['estimate']:.4f}`、4 自适应池 `{boot4_crn['component_sum']['estimate']:.4f}`）为分母归一化，"
        f"而非按观测样本方差（`{boot5_crn['obs_var']['estimate']:.4f}` / `{boot4_crn['obs_var']['estimate']:.4f}`）；95% 区间由 4,000 次整图聚类 Bootstrap 给出。"
        f"作为对照，仓库 `sim_v2_one_layer/summary.json` 的双因素随机效应 `RE-ANOVA` 在 5 策略池下的占比为 "
        f"{boot5_re['share_map']['estimate']*100:.1f}% / {boot5_re['share_strategy']['estimate']*100:.1f}% / "
        f"{boot5_re['share_interaction']['estimate']*100:.1f}% / {boot5_re['share_within']['estimate']*100:.1f}%（分量和 `{boot5_re['component_sum']['estimate']:.4f}`）。"
    )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _plot_figure_2_1(
    out_path: str,
    boot5_crn: Dict[str, Dict[str, float]],
    boot4_crn: Dict[str, Dict[str, float]],
    pair_rows: List[Dict],
) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 5.5), dpi=180,
        gridspec_kw={"width_ratios": [1.0, 1.12]},
    )

    # Panel (a): Grouped variance shares with 95% cluster bootstrap CIs
    comp_keys = ["share_map", "share_strategy", "share_interaction", "share_within"]
    comp_labels = ["地图 M\n(先天构型)", "策略 S\n(平均差距)", "交互 M×S\n(因图制宜)", "局内随机 ε\n(事件抽签)"]
    x = np.arange(len(comp_keys))
    w = 0.35

    y5 = np.array([boot5_crn[k]["estimate"] * 100.0 for k in comp_keys])
    e5_lo = np.array([(boot5_crn[k]["estimate"] - boot5_crn[k]["ci_low"]) * 100.0 for k in comp_keys])
    e5_hi = np.array([(boot5_crn[k]["ci_high"] - boot5_crn[k]["estimate"]) * 100.0 for k in comp_keys])

    y4 = np.array([boot4_crn[k]["estimate"] * 100.0 for k in comp_keys])
    e4_lo = np.array([(boot4_crn[k]["estimate"] - boot4_crn[k]["ci_low"]) * 100.0 for k in comp_keys])
    e4_hi = np.array([(boot4_crn[k]["ci_high"] - boot4_crn[k]["estimate"]) * 100.0 for k in comp_keys])

    b1 = ax1.bar(x - w / 2, y5, width=w, color="#4c72b0", alpha=0.9, label="全 5 策略池（含固定路线）")
    b2 = ax1.bar(x + w / 2, y4, width=w, color="#dd8452", alpha=0.9, label="4 自适应池（剔除固定路线）")
    ax1.errorbar(x - w / 2, y5, yerr=[e5_lo, e5_hi], fmt="none", ecolor="#222222", elinewidth=1.2, capsize=3)
    ax1.errorbar(x + w / 2, y4, yerr=[e4_lo, e4_hi], fmt="none", ecolor="#222222", elinewidth=1.2, capsize=3)

    for xi, val, hi in zip(x - w / 2, y5, e5_hi):
        ax1.text(xi, val + hi + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.3, color="#2b4570", weight="bold")
    for xi, val, hi in zip(x + w / 2, y4, e4_hi):
        ax1.text(xi, val + hi + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.3, color="#9e4d20", weight="bold")

    ax1.set_xticks(x, comp_labels, fontsize=9)
    ax1.set_ylabel("占总方差比例（%）")
    ax1.set_ylim(0, 62)
    ax1.set_title("(a) CRN 修正正交方差分解（95% 地图聚类 Bootstrap CI）", fontsize=10.5)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8.3, loc="upper left", frameon=False)

    luck5 = boot5_crn["share_broad_luck"]["estimate"] * 100.0
    strat5 = boot5_crn["share_broad_strategy"]["estimate"] * 100.0
    luck4 = boot4_crn["share_broad_luck"]["estimate"] * 100.0
    strat4 = boot4_crn["share_broad_strategy"]["estimate"] * 100.0
    ax1.text(
        0.98, 0.96,
        f"5 池：广义运气 {luck5:.1f}% vs 策略 {strat5:.1f}%\n"
        f"4 池：广义运气 {luck4:.1f}% vs 策略 {strat4:.1f}%\n"
        f"4 池交互/主效应 = {boot4_crn['interaction_to_strategy_ratio']['estimate']:.2f}×",
        transform=ax1.transAxes, ha="right", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7f7f7", edgecolor="#cccccc", alpha=0.9),
    )

    # Panel (b): Forest plot of 10 CRN paired comparisons
    ordered = sorted(pair_rows, key=lambda r: r["mean_diff"])
    ypos = np.arange(len(ordered))
    for y, r in zip(ypos, ordered):
        sig = r["sig_holm_05"]
        col = "#2b6cb0" if sig else "#d90368"
        ax2.plot([r["t_ci_low"], r["t_ci_high"]], [y, y], color=col, lw=1.6, alpha=0.9, solid_capstyle="round")
        ax2.plot(
            r["mean_diff"], y,
            marker="o" if sig else "s",
            ms=4.8,
            color=col,
            mfc=col if sig else "white",
            mew=1.4,
            zorder=3,
        )
        vr_pct = r["var_reduction"] * 100.0
        sig_tag = "Holm p<0.05" if sig else f"ns (p_holm={r['p_t_holm']:.2f})"
        ax2.text(
            4.25, y, f"VR {vr_pct:.0f}% | {sig_tag}",
            va="center", ha="left", fontsize=7.6, color=col if not sig else "#333333",
        )

    ax2.axvline(0.0, color="#444444", lw=1.0, ls="--")
    ax2.set_yticks(ypos)
    ax2.set_yticklabels([f"{SHORT[r['strategy_a']]} − {SHORT[r['strategy_b']]}" for r in ordered], fontsize=8.5)
    ax2.set_xlim(-3.3, 7.1)
    ax2.set_ylim(-0.7, len(ordered) - 0.3)
    ax2.set_xlabel("地图级配对均值差 E[R_a − R_b]（逐对未校正 95% CRN 配对 CI）")
    ax2.set_title("(b) 10 对策略 CRN 配对检验与方差缩减率 (VR)", fontsize=10.5)
    ax2.grid(axis="x", alpha=0.25)

    handles = [
        Line2D([], [], marker="o", ls="none", color="#2b6cb0", ms=4.8, label="Holm 校正显著 (p<0.05)"),
        Line2D([], [], marker="s", ls="none", color="#d90368", mfc="white", mew=1.4, ms=4.8, label="不显著 (CE-稳健 vs 贪心)"),
    ]
    ax2.legend(handles=handles, fontsize=7.8, loc="upper left", frameon=False)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_analysis(results_path: str, out_dir: str, n_boot: int = DEFAULT_BOOT_DRAWS, seed: int = DEFAULT_SEED) -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    map_ids, _, Y5 = load_balanced_results(results_path, strategy_cols=POOL_5)
    _, _, Y4 = load_balanced_results(results_path, strategy_cols=POOL_4)

    n_maps, n_events, _ = Y5.shape
    rng = np.random.default_rng(seed)
    shared_idx = rng.integers(0, n_maps, size=(n_boot, n_maps))

    boot5_crn = map_cluster_bootstrap(Y5, compute_crn_orth_components, n_boot=n_boot, seed=seed, idx=shared_idx)["metrics"]
    boot4_crn = map_cluster_bootstrap(Y4, compute_crn_orth_components, n_boot=n_boot, seed=seed, idx=shared_idx)["metrics"]
    boot5_re = map_cluster_bootstrap(Y5, compute_re_anova_components, n_boot=n_boot, seed=seed, idx=shared_idx)["metrics"]
    boot4_re = map_cluster_bootstrap(Y4, compute_re_anova_components, n_boot=n_boot, seed=seed, idx=shared_idx)["metrics"]

    pair_rows = pairwise_strategy_tests(Y5, POOL_5, n_boot=n_boot, seed=seed)

    # Save variance_components.csv
    comp_csv = os.path.join(out_dir, "variance_components.csv")
    with open(comp_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["pool", "method", "metric", "estimate", "se", "ci_low", "ci_high"],
        )
        writer.writeheader()
        for pool_name, method_name, metrics in [
            ("5_strategies", "CRN-Orth", boot5_crn),
            ("4_adaptive", "CRN-Orth", boot4_crn),
            ("5_strategies", "RE-ANOVA", boot5_re),
            ("4_adaptive", "RE-ANOVA", boot4_re),
        ]:
            for k, v in metrics.items():
                writer.writerow({
                    "pool": pool_name,
                    "method": method_name,
                    "metric": k,
                    "estimate": round(v["estimate"], 6) if np.isfinite(v["estimate"]) else "",
                    "se": round(v["se"], 6) if np.isfinite(v["se"]) else "",
                    "ci_low": round(v["ci_low"], 6) if np.isfinite(v["ci_low"]) else "",
                    "ci_high": round(v["ci_high"], 6) if np.isfinite(v["ci_high"]) else "",
                })

    # Save pairwise_crn_tests.csv
    pair_csv = os.path.join(out_dir, "pairwise_crn_tests.csv")
    pair_fields = [
        "strategy_a", "strategy_b", "n_maps", "mean_diff", "se_paired", "se_unpaired",
        "var_reduction", "effective_sample_multiplier", "t_stat", "df", "p_t",
        "p_t_holm", "p_t_bh", "t_ci_low", "t_ci_high", "boot_ci_low", "boot_ci_high",
        "p_boot", "p_boot_holm", "p_boot_bh", "sig_holm_05",
    ]
    with open(pair_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=pair_fields)
        writer.writeheader()
        for r in pair_rows:
            out_r = {}
            for k in pair_fields:
                val = r[k]
                if isinstance(val, float):
                    out_r[k] = round(val, 6) if (abs(val) >= 1e-4 or val == 0.0) else float(f"{val:.4e}")
                else:
                    out_r[k] = val
            writer.writerow(out_r)

    summary = {
        "meta": {
            "results_path": os.path.basename(results_path),
            "n_maps": int(n_maps),
            "n_events": int(n_events),
            "n_instances": int(n_maps * n_events),
            "pool_5": POOL_5,
            "pool_4": POOL_4,
            "bootstrap_draws": int(n_boot),
            "seed": int(seed),
        },
        "pool_5_crn_orth": _round_metrics(boot5_crn),
        "pool_4_crn_orth": _round_metrics(boot4_crn),
        "pool_5_re_anova": _round_metrics(boot5_re),
        "pool_4_re_anova": _round_metrics(boot4_re),
        "pairwise_crn_tests": [
            {
                k: (round(v, 6) if isinstance(v, float) and (abs(v) >= 1e-4 or v == 0.0) else v)
                for k, v in r.items()
            }
            for r in pair_rows
        ],
    }
    with open(os.path.join(out_dir, "variance_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    _write_table_md(os.path.join(out_dir, "table_variance.md"), boot5_crn, boot4_crn, boot5_re)
    _plot_figure_2_1(os.path.join(out_dir, "fig_2_1_variance_crn.png"), boot5_crn, boot4_crn, pair_rows)

    print(f"Completed variance analysis on {n_maps} maps x {n_events} events (boot={n_boot}, seed={seed}).")
    print(f"5-pool CRN-Orth shares: M={boot5_crn['share_map']['estimate']*100:.2f}%, "
          f"S={boot5_crn['share_strategy']['estimate']*100:.2f}%, "
          f"MS={boot5_crn['share_interaction']['estimate']*100:.2f}%, "
          f"eps={boot5_crn['share_within']['estimate']*100:.2f}%")
    print(f"4-pool CRN-Orth shares: M={boot4_crn['share_map']['estimate']*100:.2f}%, "
          f"S={boot4_crn['share_strategy']['estimate']*100:.2f}%, "
          f"MS={boot4_crn['share_interaction']['estimate']*100:.2f}%, "
          f"eps={boot4_crn['share_within']['estimate']*100:.2f}%")
    return summary


def main() -> None:
    default_results = os.path.join(os.path.dirname(_THIS_DIR), "sim_v2_one_layer", "results.csv")
    ap = argparse.ArgumentParser(description="Section 2 variance decomposition and CRN inference")
    ap.add_argument("--results", default=default_results, help="Path to sim_v2_one_layer/results.csv")
    ap.add_argument("--out-dir", default=_THIS_DIR, help="Output directory")
    ap.add_argument("--bootstrap", type=int, default=DEFAULT_BOOT_DRAWS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()
    run_analysis(args.results, args.out_dir, n_boot=args.bootstrap, seed=args.seed)


if __name__ == "__main__":
    main()
