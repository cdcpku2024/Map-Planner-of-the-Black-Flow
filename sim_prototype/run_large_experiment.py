"""Large-scale two-layer random simulation (21,000 games) & 4 statistical themes analysis."""

import concurrent.futures
import csv
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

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
from shadow_price import ShadowPriceModel, fit_shadow_price_model


plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "PingFang SC", "Heiti TC",
    "Arial Unicode MS", "Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

ALL_STRATEGIES = [
    "oracle",
    "ce_adaptive",
    "ce_conservative",
    "ce_balanced",
    "ce_aggressive",
    "greedy",
    "fixed",
]
BLIND_6 = ["ce_adaptive", "ce_conservative", "ce_balanced", "ce_aggressive", "greedy", "fixed"]
RATIONAL_5 = ["ce_adaptive", "ce_conservative", "ce_balanced", "ce_aggressive", "greedy"]

LABELS = {
    "oracle": "后验上帝视角 (Oracle)",
    "ce_adaptive": "M4: CE-自适应+影子价格",
    "ce_conservative": "CE-稳健",
    "ce_balanced": "CE-均衡",
    "ce_aggressive": "CE-激进",
    "greedy": "贪心 (Greedy)",
    "fixed": "固定路线 (Fixed)",
}
COLORS = {
    "oracle": "#222222",
    "ce_adaptive": "#d90368",
    "ce_conservative": "#2ca02c",
    "ce_balanced": "#1f77b4",
    "ce_aggressive": "#ff7f0e",
    "greedy": "#8c564b",
    "fixed": "#9467bd",
}


def _eval_single_instance(args: Tuple[int, int, Dict]) -> Dict:
    """Worker function for ProcessPoolExecutor."""
    map_id, rep_id, sm_dict = args
    sm = ShadowPriceModel(**sm_dict)
    map_seed = 1000 + map_id
    event_seed = map_seed * 100 + rep_id
    m = generate_map_instance(seed=map_seed, event_seed=event_seed)

    o_val = solve_oracle(m)
    res = {
        "map_id": map_id,
        "rep_id": rep_id,
        "oracle": o_val,
        "ce_adaptive": run_partial_policy(m, "ce_adaptive", shadow_model=sm),
        "ce_conservative": run_partial_policy(m, "ce_conservative"),
        "ce_balanced": run_partial_policy(m, "ce_balanced"),
        "ce_aggressive": run_partial_policy(m, "ce_aggressive"),
        "greedy": run_partial_policy(m, "greedy"),
        "fixed": run_partial_policy(m, "fixed"),
    }
    max_p = max(res[s] for s in BLIND_6)
    res["oracle_tightened"] = 1 if max_p > o_val else 0
    if max_p > o_val:
        res["oracle"] = max_p
    return res


def two_way_anova_decomp(R: np.ndarray) -> Dict:
    """
    Orthogonal two-way ANOVA with K replications.
    R shape: (M maps, S strategies, K replications).
    """
    M, S, K = R.shape
    N = M * S * K
    grand_mean = float(np.mean(R))
    map_means = np.mean(R, axis=(1, 2), keepdims=True)
    strat_means = np.mean(R, axis=(0, 2), keepdims=True)
    cell_means = np.mean(R, axis=2, keepdims=True)

    ss_total = float(np.sum((R - grand_mean) ** 2))
    ss_map = float(S * K * np.sum((map_means - grand_mean) ** 2))
    ss_strat = float(M * K * np.sum((strat_means - grand_mean) ** 2))
    ss_inter = float(K * np.sum((cell_means - map_means - strat_means + grand_mean) ** 2))
    ss_event = float(np.sum((R - cell_means) ** 2))

    # Strict orthogonal identity assertion
    assert abs((ss_map + ss_strat + ss_inter + ss_event) - ss_total) < 1e-5, (
        f"ANOVA identity failed: {ss_map+ss_strat+ss_inter+ss_event} vs {ss_total}"
    )

    df_map = M - 1
    df_strat = S - 1
    df_inter = (M - 1) * (S - 1)
    df_event = M * S * (K - 1)
    df_total = N - 1

    ms_map = ss_map / df_map
    ms_strat = ss_strat / df_strat
    ms_inter = ss_inter / df_inter
    ms_event = ss_event / df_event

    f_map = ms_map / ms_event
    f_strat = ms_strat / ms_event
    f_inter = ms_inter / ms_event

    p_map = float(stats.f.sf(f_map, df_map, df_event))
    p_strat = float(stats.f.sf(f_strat, df_strat, df_event))
    p_inter = float(stats.f.sf(f_inter, df_inter, df_event))

    eta_map = ss_map / ss_total
    eta_strat = ss_strat / ss_total
    eta_inter = ss_inter / ss_total
    eta_event = ss_event / ss_total

    return {
        "M": M, "S": S, "K": K, "N": N,
        "ss_total": round(ss_total, 2),
        "components": {
            "map": {"ss": round(ss_map, 2), "df": df_map, "ms": round(ms_map, 3), "f": round(f_map, 2), "p": p_map, "eta2": round(eta_map, 5)},
            "strategy": {"ss": round(ss_strat, 2), "df": df_strat, "ms": round(ms_strat, 3), "f": round(f_strat, 2), "p": p_strat, "eta2": round(eta_strat, 5)},
            "interaction": {"ss": round(ss_inter, 2), "df": df_inter, "ms": round(ms_inter, 3), "f": round(f_inter, 2), "p": p_inter, "eta2": round(eta_inter, 5)},
            "event": {"ss": round(ss_event, 2), "df": df_event, "ms": round(ms_event, 3), "eta2": round(eta_event, 5)},
        },
        "generalized_luck_eta2": round(eta_map + eta_event, 5),
        "generalized_strategy_eta2": round(eta_strat + eta_inter, 5),
    }


def run_large_pipeline(M: int = 600, K: int = 5, out_dir: str = HERE) -> Dict:
    t_start = time.time()

    # Stage 0: Fit shadow price model on independent training maps (seed 5000..5299)
    print("=== 阶段 0: 在独立训练集 (seed 5000..5299, N=300) 上拟合影子价格模型 ===")
    sm = fit_shadow_price_model(n_train=300, seed_offset=5000)
    sm.save_json(os.path.join(out_dir, "shadow_price_model.json"))
    sm_dict = {
        "feature_names": sm.feature_names,
        "beta": sm.beta,
        "se": sm.se,
        "t_stats": sm.t_stats,
        "p_values": sm.p_values,
        "r2": sm.r2,
        "n_samples": sm.n_samples,
        "n_jetpack_samples": sm.n_jetpack_samples,
        "eff_weights": sm.eff_weights,
    }
    print(f"训练样本 n={sm.n_samples}, R^2={sm.r2:.4f}, P1={sm.beta[1]:.3f}, HP1={sm.beta[2]:.3f}, S1={sm.beta[3]:.3f}")

    # Stage 1: Parallel simulation over M x K = 3,000 instances (21,000 games)
    workers = min(12, os.cpu_count() or 4)
    print(f"\n=== 阶段 1: 多进程并行仿真 ({workers} workers, {M} maps × {K} reps = {M*K} 实例, {M*K*7} 局) ===")
    tasks = [(i, k, sm_dict) for i in range(M) for k in range(K)]
    t_sim = time.time()
    results: List[Dict] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for idx, res in enumerate(ex.map(_eval_single_instance, tasks, chunksize=15), 1):
            results.append(res)
            if idx % 600 == 0:
                print(f"  已完成 {idx}/{M*K} 实例 ({time.time() - t_sim:.1f}s)", flush=True)

    tightened = sum(r["oracle_tightened"] for r in results)
    print(f"并行仿真完成！总耗时 {time.time() - t_sim:.1f}s, Oracle 紧致化修正: {tightened}/{M*K}")

    # Build 3D arrays: shape (M, len(ALL_STRATEGIES), K)
    results.sort(key=lambda r: (r["map_id"], r["rep_id"]))
    csv_large = os.path.join(out_dir, "large_results.csv")
    with open(csv_large, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["map_id", "rep_id"] + ALL_STRATEGIES)
        w.writeheader()
        for r in results:
            w.writerow({k: r[k] for k in ["map_id", "rep_id"] + ALL_STRATEGIES})

    data_all = np.zeros((M, len(ALL_STRATEGIES), K), dtype=float)
    for r in results:
        i, k = r["map_id"], r["rep_id"]
        for j, s in enumerate(ALL_STRATEGIES):
            data_all[i, j, k] = float(r[s])

    # Congenital map quality Q_i = mean over K reps of Oracle
    Q = np.mean(data_all[:, 0, :], axis=1)  # shape (M,)
    Q_mean = float(np.mean(Q))
    Luck = Q - Q_mean

    # Map-level summary CSV
    csv_map = os.path.join(out_dir, "map_level_summary.csv")
    with open(csv_map, "w", newline="", encoding="utf-8-sig") as f:
        fields = ["map_id", "Q_oracle", "luck_index"] + [f"mean_{s}" for s in BLIND_6]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i in range(M):
            row = {"map_id": i, "Q_oracle": round(float(Q[i]), 3), "luck_index": round(float(Luck[i]), 4)}
            for j, s in enumerate(BLIND_6, start=1):
                row[f"mean_{s}"] = round(float(np.mean(data_all[i, j, :])), 3)
            w.writerow(row)

    # Overall benchmark summary
    overall = {}
    print("\n=== 大规模基准汇总 (21,000 局 = 3,000 实例 × 7 策略) ===")
    for j, s in enumerate(ALL_STRATEGIES):
        flat = data_all[:, j, :].ravel()
        mean = float(np.mean(flat))
        sd = float(np.std(flat, ddof=1))
        ci95 = 1.96 * sd / math.sqrt(len(flat))
        fail = float(np.mean(flat == 0))
        alive_m = float(np.mean(flat[flat > 0])) if np.any(flat > 0) else 0.0
        overall[s] = {
            "mean": round(mean, 3), "std": round(sd, 3), "ci95": round(ci95, 3),
            "fail_rate": round(fail, 4), "alive_mean": round(alive_m, 3),
        }
        print(f"  {LABELS[s]:<22}: 均值 {mean:5.2f} ± {ci95:4.2f} | 暴毙率 {fail*100:5.2f}% | 存活均分 {alive_m:5.2f}")

    # -----------------------------------------------------------------------
    # Theme 1: Orthogonal Two-Way ANOVA
    # -----------------------------------------------------------------------
    R_blind6 = data_all[:, 1:7, :]      # (600, 6, 5) -> 18,000 games
    R_rat5 = data_all[:, 1:6, :]        # (600, 5, 5) -> 15,000 games
    t1_6 = two_way_anova_decomp(R_blind6)
    t1_5 = two_way_anova_decomp(R_rat5)
    print("\n=== 专题 1: 双因素重复试验正交方差分解 ===")
    for name, res in [("全谱系6策略池 (18,000局)", t1_6), ("理性5策略池 (15,000局)", t1_5)]:
        c = res["components"]
        print(
            f"  [{name}] 地图={c['map']['eta2']*100:.2f}%, 策略={c['strategy']['eta2']*100:.2f}%, "
            f"交互={c['interaction']['eta2']*100:.2f}%, 局内事件={c['event']['eta2']*100:.2f}% | "
            f"广义运气={res['generalized_luck_eta2']*100:.2f}% vs 广义策略={res['generalized_strategy_eta2']*100:.2f}%"
        )

    # -----------------------------------------------------------------------
    # Theme 2: Map Quality vs Return & Reversal
    # -----------------------------------------------------------------------
    n_bins = 7
    order = np.argsort(Q, kind="mergesort")
    bin_indices = np.array_split(order, n_bins)
    bin_labels = ["极阴间", "较阴间", "偏弱", "普通", "偏强", "较天胡", "极天胡"]
    t2_bins = []
    for b_idx, idxs in enumerate(bin_indices):
        q_bin = Q[idxs]
        b_info = {
            "bin": b_idx,
            "label": bin_labels[b_idx],
            "n_maps": int(len(idxs)),
            "q_mean": round(float(np.mean(q_bin)), 3),
            "q_min": round(float(np.min(q_bin)), 2),
            "q_max": round(float(np.max(q_bin)), 2),
            "strategies": {},
        }
        for j, s in enumerate(ALL_STRATEGIES):
            vals = data_all[idxs, j, :].ravel()
            m_v = float(np.mean(vals))
            ci_v = 1.96 * float(np.std(vals, ddof=1)) / math.sqrt(len(vals))
            surv_v = float(np.mean(vals > 0))
            b_info["strategies"][s] = {
                "mean": round(m_v, 3),
                "ci95": round(ci_v, 3),
                "survival_rate": round(surv_v, 4),
            }
        t2_bins.append(b_info)

    # Quadratic regression on map-level means vs Luck_i
    t2_poly = {}
    X_poly = np.column_stack([np.ones(M), Luck, Luck ** 2])
    for j, s in enumerate(BLIND_6, start=1):
        y_m = np.mean(data_all[:, j, :], axis=1)
        beta_p, _, _, _ = np.linalg.lstsq(X_poly, y_m, rcond=None)
        resid = y_m - X_poly @ beta_p
        sigma2 = float(np.sum(resid ** 2)) / (M - 3)
        cov_b = sigma2 * np.linalg.pinv(X_poly.T @ X_poly)
        se_b = np.sqrt(np.diag(cov_b))
        t_b2 = float(beta_p[2] / se_b[2])
        p_b2 = float(2.0 * stats.t.sf(abs(t_b2), df=M - 3))
        t2_poly[s] = {
            "a0": round(float(beta_p[0]), 4),
            "b1_linear": round(float(beta_p[1]), 4),
            "b2_quad": round(float(beta_p[2]), 4),
            "p_quad": p_b2,
        }

    # Check crossovers on bin curves and linear regressions
    reversals = []
    for s1 in BLIND_6:
        for s2 in BLIND_6:
            if s1 >= s2:
                continue
            diffs = [b["strategies"][s1]["mean"] - b["strategies"][s2]["mean"] for b in t2_bins]
            if min(diffs) < 0 < max(diffs):
                reversals.append({"pair": f"{s1} vs {s2}", "bin_diffs": [round(d, 2) for d in diffs]})

    print("\n=== 专题 2: 地图质量分箱收益与优劣反转 ===")
    for b in t2_bins:
        print(
            f"  [{b['label']}] Q={b['q_mean']:5.2f} (n={b['n_maps']}): "
            f"M4={b['strategies']['ce_adaptive']['mean']:5.2f}, "
            f"稳健={b['strategies']['ce_conservative']['mean']:5.2f}, "
            f"贪心={b['strategies']['greedy']['mean']:5.2f}, "
            f"均衡={b['strategies']['ce_balanced']['mean']:5.2f}"
        )
    print(f"  检测到分箱曲线交叉反转对: {[r['pair'] for r in reversals]}")

    # -----------------------------------------------------------------------
    # Theme 3: Map Quality vs Strategy Importance (Conditional Variance)
    # -----------------------------------------------------------------------
    def compute_per_map_importance(R_sub: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # R_sub shape: (M, S, K)
        _, S_sub, K_sub = R_sub.shape
        cell_m = np.mean(R_sub, axis=2)          # (M, S)
        map_m = np.mean(cell_m, axis=1, keepdims=True)
        ss_strat_i = K_sub * np.sum((cell_m - map_m) ** 2, axis=1)
        ss_event_i = np.sum((R_sub - cell_m[:, :, None]) ** 2, axis=(1, 2))
        tot_i = ss_strat_i + ss_event_i
        eta_i = np.where(tot_i > 1e-12, ss_strat_i / tot_i, 0.0)
        sd_strat_i = np.std(cell_m, axis=1, ddof=1)
        range_i = np.max(cell_m, axis=1) - np.min(cell_m, axis=1)
        sd_event_i = np.sqrt(ss_event_i / (S_sub * (K_sub - 1)))
        return eta_i, sd_strat_i, range_i, sd_event_i

    eta6, sd_s6, rng6, sd_e6 = compute_per_map_importance(R_blind6)
    eta5, sd_s5, rng5, sd_e5 = compute_per_map_importance(R_rat5)

    t3_bins = []
    print("\n=== 专题 3: 地图质量 vs 策略重要性 (单图条件方差分解) ===")
    for b_idx, idxs in enumerate(bin_indices):
        def m_ci(arr):
            sub = arr[idxs]
            return round(float(np.mean(sub)), 4), round(1.96 * float(np.std(sub, ddof=1)) / math.sqrt(len(sub)), 4)

        e6_m, e6_ci = m_ci(eta6)
        e5_m, e5_ci = m_ci(eta5)
        ss6_m, ss6_ci = m_ci(sd_s6)
        se6_m, se6_ci = m_ci(sd_e6)
        rg6_m, _ = m_ci(rng6)
        ss5_m, ss5_ci = m_ci(sd_s5)
        se5_m, _ = m_ci(sd_e5)

        t3_bins.append({
            "bin": b_idx, "label": bin_labels[b_idx], "q_mean": round(float(np.mean(Q[idxs])), 3),
            "pool6": {"eta_strat": e6_m, "eta_ci": e6_ci, "sd_strat": ss6_m, "sd_strat_ci": ss6_ci, "sd_event": se6_m, "sd_event_ci": se6_ci, "range_strat": rg6_m},
            "pool5": {"eta_strat": e5_m, "eta_ci": e5_ci, "sd_strat": ss5_m, "sd_strat_ci": ss5_ci, "sd_event": se5_m},
        })
        print(
            f"  [{bin_labels[b_idx]}] Q={np.mean(Q[idxs]):5.2f} | "
            f"6池η²={e6_m*100:5.1f}% (σ_strat={ss6_m:4.2f}, σ_event={se6_m:4.2f}) | "
            f"5理性池η²={e5_m*100:5.1f}% (σ_strat={ss5_m:4.2f}, σ_event={se5_m:4.2f})"
        )

    # -----------------------------------------------------------------------
    # Theme 4: Luck Reversal Probability, LLN, CLT & Sample Size n*
    # -----------------------------------------------------------------------
    idx_map = {s: j for j, s in enumerate(ALL_STRATEGIES)}
    pairs = [
        ("ce_adaptive", "fixed", "M4 vs 固定路线 (高手 vs 萌新)"),
        ("ce_adaptive", "greedy", "M4 vs 贪心 (自适应 vs 近视)"),
        ("ce_adaptive", "ce_conservative", "M4 vs CE-稳健 (自适应 vs 静态风控)"),
    ]
    n_grid = [1, 2, 3, 5, 10, 15, 20, 30, 50, 80, 100, 150]
    rng_boot = np.random.default_rng(42)
    t4_results = {}

    print("\n=== 专题 4: 运气逆转概率与可靠鉴别局数 (LLN & CLT) ===")
    for s_strong, s_weak, p_title in pairs:
        a_flat = data_all[:, idx_map[s_strong], :].ravel()
        b_flat = data_all[:, idx_map[s_weak], :].ravel()
        mu_d = float(np.mean(a_flat) - np.mean(b_flat))

        # Scenario A: Independent single-queue games (draw independent map/rep for A and B)
        sd_ind = float(math.sqrt(np.var(a_flat, ddof=1) + np.var(b_flat, ddof=1)))
        # Empirical independent 1-game reversal via all-pairs or large sample (N_boot=50000)
        ia = rng_boot.integers(0, len(a_flat), size=50000)
        ib = rng_boot.integers(0, len(b_flat), size=50000)
        d_ind_emp = a_flat[ia] - b_flat[ib]
        rev1_ind = float(np.mean(d_ind_emp < 0))
        tie1_ind = float(np.mean(d_ind_emp == 0))

        # Scenario B: Paired CRN games (same map & same event seed)
        d_pair = a_flat - b_flat
        sd_pair = float(np.std(d_pair, ddof=1))
        rev1_pair = float(np.mean(d_pair < 0))
        tie1_pair = float(np.mean(d_pair == 0))

        def clt_and_boot(sd_val: float, is_paired: bool) -> Dict:
            clt_curve = []
            boot_curve = []
            for n in n_grid:
                p_clt = float(stats.norm.cdf(-math.sqrt(n) * mu_d / sd_val))
                clt_curve.append(round(p_clt, 5))
                if is_paired:
                    idx_b = rng_boot.integers(0, len(d_pair), size=(4000, n))
                    means_b = np.mean(d_pair[idx_b], axis=1)
                else:
                    idx_a = rng_boot.integers(0, len(a_flat), size=(4000, n))
                    idx_b = rng_boot.integers(0, len(b_flat), size=(4000, n))
                    means_b = np.mean(a_flat[idx_a], axis=1) - np.mean(b_flat[idx_b], axis=1)
                boot_curve.append(round(float(np.mean(means_b < 0)), 5))
            n_95 = int(math.ceil((1.6449 * sd_val / mu_d) ** 2))
            n_pow80 = int(math.ceil(((1.6449 + 0.8416) * sd_val / mu_d) ** 2))
            n_pow90 = int(math.ceil(((1.9600 + 1.2816) * sd_val / mu_d) ** 2))
            return {
                "sd_diff": round(sd_val, 3),
                "clt_curve": clt_curve,
                "boot_curve": boot_curve,
                "n_95_no_reversal": n_95,
                "n_one_sided_80_power": n_pow80,
                "n_two_sided_90_power": n_pow90,
            }

        ind_res = clt_and_boot(sd_ind, False)
        pair_res = clt_and_boot(sd_pair, True)
        t4_results[f"{s_strong}_vs_{s_weak}"] = {
            "title": p_title,
            "mu_diff": round(mu_d, 4),
            "n_grid": n_grid,
            "independent": {"rev1": round(rev1_ind, 4), "tie1": round(tie1_ind, 4), **ind_res},
            "paired_crn": {"rev1": round(rev1_pair, 4), "tie1": round(tie1_pair, 4), **pair_res},
        }
        print(
            f"  [{p_title}] μ_D={mu_d:+.3f} | "
            f"异图单排: σ_D={sd_ind:.2f}, 单局逆转={rev1_ind*100:.1f}%, n_95%={ind_res['n_95_no_reversal']}, n_90%功效={ind_res['n_two_sided_90_power']} | "
            f"同图CRN: σ_D={sd_pair:.2f}, 单局逆转={rev1_pair*100:.1f}%, n_95%={pair_res['n_95_no_reversal']}, n_90%功效={pair_res['n_two_sided_90_power']}"
        )

    themes_summary = {
        "meta": {"M_maps": M, "K_reps": K, "total_games": M * K * len(ALL_STRATEGIES), "oracle_tightened": tightened},
        "overall": overall,
        "theme1_anova": {"pool6": t1_6, "pool5": t1_5},
        "theme2_quality_return": {"bins": t2_bins, "poly_reg": t2_poly, "reversals": reversals},
        "theme3_strategy_importance": {"bins": t3_bins},
        "theme4_luck_reversal": t4_results,
    }
    with open(os.path.join(out_dir, "themes_summary.json"), "w", encoding="utf-8") as f:
        json.dump(themes_summary, f, ensure_ascii=False, indent=2)

    # -----------------------------------------------------------------------
    # Stage 3: Plot 4 High-Resolution Figures
    # -----------------------------------------------------------------------
    _plot_theme1(t1_6, t1_5, out_dir)
    _plot_theme2(t2_bins, out_dir)
    _plot_theme3(t3_bins, out_dir)
    _plot_theme4(data_all, idx_map, t4_results, out_dir)
    print(f"\n全部计算与 4 张高清图绘制完成！总耗时: {time.time() - t_start:.1f}s")
    return themes_summary


def _plot_theme1(t1_6: Dict, t1_5: Dict, out_dir: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2), dpi=150)
    keys = ["map", "strategy", "interaction", "event"]
    k_labels = ["地图先天构型\n(Map)", "策略选择\n(Strategy)", "地图×策略交互\n(Interaction)", "局内随机事件\n(Event)"]
    x = np.arange(len(keys))
    w = 0.34
    v6 = [t1_6["components"][k]["eta2"] * 100 for k in keys]
    v5 = [t1_5["components"][k]["eta2"] * 100 for k in keys]

    b1 = ax1.bar(x - w / 2, v6, w, label="全谱系 6 策略池 (含 Fixed, 18,000局)", color="#1f77b4", alpha=0.88)
    b2 = ax1.bar(x + w / 2, v5, w, label="理性 5 策略池 (不含 Fixed, 15,000局)", color="#d90368", alpha=0.88)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.8)

    ax1.set_xticks(x)
    ax1.set_xticklabels(k_labels, fontsize=9.5)
    ax1.set_ylabel("方差贡献率 η² (%)", fontsize=11)
    ax1.set_title("专题 1：全方差正交分解（四来源贡献率）", fontsize=12)
    ax1.set_ylim(0, max(max(v6), max(v5)) * 1.18)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8.5, loc="upper left")

    # Right panel: Generalized Luck vs Generalized Strategy stacked comparison
    cats = ["全谱系 6 策略池\n(含盲目固定路线)", "理性 5 策略池\n(高手/常规策略间)"]
    luck_vals = [t1_6["generalized_luck_eta2"] * 100, t1_5["generalized_luck_eta2"] * 100]
    strat_vals = [t1_6["generalized_strategy_eta2"] * 100, t1_5["generalized_strategy_eta2"] * 100]
    cx = np.arange(len(cats))
    ax2.bar(cx, luck_vals, 0.48, label="广义运气因素 (地图 + 局内事件)", color="#ff9f1c", alpha=0.9)
    ax2.bar(cx, strat_vals, 0.48, bottom=luck_vals, label="广义策略因素 (策略主效应 + 交互)", color="#2ec4b6", alpha=0.9)
    for i in range(len(cats)):
        ax2.text(i, luck_vals[i] / 2, f"运气总贡献\n{luck_vals[i]:.1f}%", ha="center", va="center", fontsize=10, fontweight="bold", color="#222")
        ax2.text(i, luck_vals[i] + strat_vals[i] / 2, f"策略总贡献\n{strat_vals[i]:.1f}%", ha="center", va="center", fontsize=10, fontweight="bold", color="#111")

    ax2.set_xticks(cx)
    ax2.set_xticklabels(cats, fontsize=10)
    ax2.set_ylabel("累计方差占比 (%)", fontsize=11)
    ax2.set_title("广义运气 vs 广义策略：到底拼运气还是拼技术？", fontsize=12)
    ax2.set_ylim(0, 108)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8.8, loc="upper right")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "theme1_variance_decomp.png"))
    plt.close(fig)


def _plot_theme2(t2_bins: List[Dict], out_dir: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=150)
    qs = [b["q_mean"] for b in t2_bins]

    for s in ALL_STRATEGIES:
        means = [b["strategies"][s]["mean"] for b in t2_bins]
        cis = [b["strategies"][s]["ci95"] for b in t2_bins]
        survs = [b["strategies"][s]["survival_rate"] * 100 for b in t2_bins]
        ls = "--" if s == "oracle" else "-"
        lw = 2.8 if s == "ce_adaptive" else 2.0
        ax1.plot(qs, means, marker="o", markersize=4.5, linestyle=ls, linewidth=lw, color=COLORS[s], label=LABELS[s])
        ax1.fill_between(qs, np.array(means) - np.array(cis), np.array(means) + np.array(cis), color=COLORS[s], alpha=0.10)
        if s != "oracle":
            ax2.plot(qs, survs, marker="s", markersize=4.2, linewidth=lw, color=COLORS[s], label=LABELS[s])

    ax1.set_xlabel("地图先天质量 Q = 平均 P_上帝（左阴间 → 右天胡）", fontsize=10.5)
    ax1.set_ylabel("条件期望终局战力 E[R | Q]（含 95% CI）", fontsize=10.5)
    ax1.set_title("专题 2：地图质量与各策略条件期望收益曲线", fontsize=12)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.0, loc="upper left")

    ax2.set_xlabel("地图先天质量 Q = 平均 P_上帝（左阴间 → 右天胡）", fontsize=10.5)
    ax2.set_ylabel("条件通关存活率 (%)", fontsize=10.5)
    ax2.set_title("各策略在不同地图质量下的存活率爬升曲线", fontsize=12)
    ax2.set_ylim(45, 102)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8.0, loc="lower right")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "theme2_quality_vs_return.png"))
    plt.close(fig)


def _plot_theme3(t3_bins: List[Dict], out_dir: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=150)
    qs = [b["q_mean"] for b in t3_bins]

    eta6 = [b["pool6"]["eta_strat"] * 100 for b in t3_bins]
    eta6_ci = [b["pool6"]["eta_ci"] * 100 for b in t3_bins]
    eta5 = [b["pool5"]["eta_strat"] * 100 for b in t3_bins]
    eta5_ci = [b["pool5"]["eta_ci"] * 100 for b in t3_bins]

    ax1.errorbar(qs, eta6, yerr=eta6_ci, marker="o", capsize=3, linewidth=2.4, color="#1f77b4", label="全谱系 6 策略池 η²_Strat(Q)")
    ax1.errorbar(qs, eta5, yerr=eta5_ci, marker="s", capsize=3, linewidth=2.4, color="#d90368", label="理性 5 策略池 η²_Strat(Q)")
    ax1.set_xlabel("地图先天质量 Q（左阴间 → 右天胡）", fontsize=10.5)
    ax1.set_ylabel("单图策略方差贡献率 η²_Strat (%)", fontsize=10.5)
    ax1.set_title("专题 3：哪类地图最考验玩家策略能力？", fontsize=12)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.8, loc="best")

    sd_s6 = [b["pool6"]["sd_strat"] for b in t3_bins]
    sd_s5 = [b["pool5"]["sd_strat"] for b in t3_bins]
    sd_e6 = [b["pool6"]["sd_event"] for b in t3_bins]
    ax2.plot(qs, sd_s6, marker="o", linewidth=2.3, color="#1f77b4", label="策略间标准差 σ_Strat (6策略)")
    ax2.plot(qs, sd_s5, marker="s", linewidth=2.3, color="#d90368", label="策略间标准差 σ_Strat (5理性策略)")
    ax2.plot(qs, sd_e6, marker="^", linestyle="--", linewidth=2.2, color="#ff7f0e", label="局内事件波动 σ_Event")
    ax2.set_xlabel("地图先天质量 Q（左阴间 → 右天胡）", fontsize=10.5)
    ax2.set_ylabel("条件标准差（战力点）", fontsize=10.5)
    ax2.set_title("策略区分度 σ_Strat vs 事件噪音 σ_Event 消长曲线", fontsize=12)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8.5, loc="best")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "theme3_strategy_importance.png"))
    plt.close(fig)


def _plot_theme4(data_all: np.ndarray, idx_map: Dict[str, int], t4_results: Dict, out_dir: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=150)

    # Left panel: Single-game paired score difference histograms
    m4_flat = data_all[:, idx_map["ce_adaptive"], :].ravel()
    gr_flat = data_all[:, idx_map["greedy"], :].ravel()
    fx_flat = data_all[:, idx_map["fixed"], :].ravel()

    d_gr = m4_flat - gr_flat
    d_fx = m4_flat - fx_flat
    bins = np.arange(-16.5, 19.5, 1.0)
    ax1.hist(d_gr, bins=bins, density=True, alpha=0.55, color="#8c564b", label=f"M4 - Greedy (同图单局逆转 {np.mean(d_gr<0)*100:.1f}%)")
    ax1.hist(d_fx, bins=bins, density=True, alpha=0.40, color="#9467bd", label=f"M4 - Fixed (同图单局逆转 {np.mean(d_fx<0)*100:.1f}%)")
    ax1.axvline(0, color="#d90368", linestyle="--", linewidth=1.8, label="胜负分界线 D=0 (左侧为弱策略逆转)")
    ax1.set_xlabel("单局同图收益差 D = R_强 - R_弱", fontsize=10.5)
    ax1.set_ylabel("概率密度", fontsize=10.5)
    ax1.set_title("专题 4：单局收益差分布与弱策略逆转区 (D < 0)", fontsize=12)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.2, loc="upper left")

    # Right panel: CLT & Bootstrap reversal decay vs n
    pair_specs = [
        ("ce_adaptive_vs_fixed", "independent", "#9467bd", "--", "M4 vs Fixed (异图单排)"),
        ("ce_adaptive_vs_fixed", "paired_crn", "#9467bd", "-", "M4 vs Fixed (同图CRN)"),
        ("ce_adaptive_vs_greedy", "independent", "#8c564b", "--", "M4 vs Greedy (异图单排)"),
        ("ce_adaptive_vs_greedy", "paired_crn", "#8c564b", "-", "M4 vs Greedy (同图CRN)"),
        ("ce_adaptive_vs_ce_conservative", "paired_crn", "#2ca02c", "-", "M4 vs CE-稳健 (同图CRN)"),
    ]
    for pkey, scen, col, ls, lab in pair_specs:
        info = t4_results[pkey]
        ng = info["n_grid"]
        clt_y = np.array(info[scen]["clt_curve"]) * 100
        boot_y = np.array(info[scen]["boot_curve"]) * 100
        ax2.plot(ng, clt_y, color=col, linestyle=ls, linewidth=2.0, label=f"{lab} [n95={info[scen]['n_95_no_reversal']}]")
        ax2.scatter(ng, boot_y, color=col, s=18, alpha=0.75)

    ax2.axhline(5.0, color="red", linestyle=":", linewidth=1.5, label="5% 逆转警戒线 (95% 可靠胜出)")
    ax2.set_xlabel("测试游戏局数 n（点为 Bootstrap 实测，线为 CLT 理论）", fontsize=10.5)
    ax2.set_ylabel("弱策略反超概率 P(平均R_弱 > 平均R_强) (%)", fontsize=10.5)
    ax2.set_title("大数定律与 CLT：多少局才能可靠区分策略优劣？", fontsize=12)
    ax2.set_xlim(0, 120)
    ax2.set_ylim(-1, 52)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=7.8, loc="upper right")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "theme4_luck_reversal_clt.png"))
    plt.close(fig)


if __name__ == "__main__":
    run_large_pipeline(M=600, K=5, out_dir=HERE)
