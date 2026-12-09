"""Map quality Q(M), conditional expectation curves, and strategy-order reversal.

Reads a balanced strategy-evaluation table (wide or long format) and a table of
independent Oracle samples. Builds Q(M) as the mean Oracle score over samples,
so Q is a map-level quantity, then

  * writes the shared map-quality table (map_id, Q, luck, tier) for downstream use;
  * estimates f_s(x) = E[R_s | Q = x] on equal-count quality bins with
    map-clustered 95% confidence intervals;
  * tests, for every pair of strategies, whether the quality gap
    E[R_a - R_b | Q] changes with Q (reversal), using an OLS slope on all maps
    plus a bottom-quartile vs top-quartile contrast with a cluster bootstrap,
    both Holm-corrected across pairs.

Maps are the independent sampling unit: every interval and test resamples whole
maps, never individual games.
"""

import argparse
import csv
import json
import math
import os

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "PingFang SC", "Heiti TC",
    "Arial Unicode MS", "Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

LABELS = {
    "oracle": "后验上帝视角 (Oracle)",
    "ce_adaptive": "M4: CE-自适应+影子价格",
    "ce_conservative": "CE-稳健",
    "ce_balanced": "CE-均衡",
    "ce_aggressive": "CE-激进",
    "greedy": "贪心 (Greedy)",
    "fixed": "固定路线 (Fixed)",
}
SHORT = {
    "oracle": "Oracle",
    "ce_adaptive": "M4",
    "ce_conservative": "CE-稳健",
    "ce_balanced": "CE-均衡",
    "ce_aggressive": "CE-激进",
    "greedy": "贪心",
    "fixed": "固定",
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
FALLBACK_COLORS = ["#17becf", "#bcbd22", "#7f7f7f", "#e377c2"]
BIN_LABELS_7 = ["极阴间", "较阴间", "偏弱", "普通", "偏强", "较天胡", "极天胡"]
TIER_LABELS = ["阴间图", "普通图", "天胡图"]


def label_of(s):
    return LABELS.get(s, s)


def short_of(s):
    return SHORT.get(s, s)


def color_of(s, index):
    return COLORS.get(s, FALLBACK_COLORS[index % len(FALLBACK_COLORS)])


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------

def read_eval_table(path, rep_col="rep_id", strategy_cols=None):
    """Return (maps, strategies, Y) with Y shaped (M, S, T)."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f))
    if strategy_cols is None and ("strategy_id" in header or "strategy" in header):
        return _read_long(path)
    return _read_wide(path, rep_col, strategy_cols)


def _read_wide(path, rep_col="rep_id", strategy_cols=None):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if strategy_cols is None:
        strategies = [c for c in rows[0] if c not in ("map_id", rep_col)]
    else:
        strategies = [s.strip() for s in strategy_cols if s.strip()]
        missing = [s for s in strategies if s not in rows[0]]
        if missing:
            raise ValueError(f"strategy columns not in table: {missing}")
    if rep_col not in rows[0]:
        raise ValueError(f"rep column '{rep_col}' not in table")
    maps = sorted({int(r["map_id"]) for r in rows})
    reps = sorted({int(r[rep_col]) for r in rows})
    m_index = {m: i for i, m in enumerate(maps)}
    r_index = {r: k for k, r in enumerate(reps)}
    Y = np.full((len(maps), len(strategies), len(reps)), np.nan)
    for row in rows:
        i = m_index[int(row["map_id"])]
        k = r_index[int(row[rep_col])]
        for j, s in enumerate(strategies):
            Y[i, j, k] = float(row[s])
    if np.isnan(Y).any():
        raise ValueError("evaluation table is not balanced")
    return maps, strategies, Y


def _read_long(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    strategy_col = "strategy_id" if "strategy_id" in rows[0] else "strategy"
    reward_col = "reward" if "reward" in rows[0] else "score"
    rep_col = "rep_id" if "rep_id" in rows[0] else "event_seed"
    strategies = list(dict.fromkeys(r[strategy_col] for r in rows))
    maps = sorted({int(r["map_id"]) for r in rows})
    reps = sorted({str(r[rep_col]) for r in rows})
    m_index = {m: i for i, m in enumerate(maps)}
    r_index = {r: k for k, r in enumerate(reps)}
    s_index = {s: j for j, s in enumerate(strategies)}
    Y = np.full((len(maps), len(strategies), len(reps)), np.nan)
    for row in rows:
        Y[m_index[int(row["map_id"])], s_index[row[strategy_col]], r_index[row[rep_col]]] = float(row[reward_col])
    if np.isnan(Y).any():
        raise ValueError("evaluation table is not balanced")
    return maps, strategies, Y


def read_oracle_samples(path):
    samples = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            m = int(row["map_id"])
            samples.setdefault(m, []).append(float(row["oracle"]))
    return samples


def read_q_file(path):
    """Per-map Q summary: map_id, Q (or Q_mean), optional q_se/n_oracle/tier."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"empty Q file: {path}")
    header = rows[0].keys()
    lower = {c.lower(): c for c in header}
    q_col = "Q" if "Q" in header else lower.get("q_mean")
    if q_col is None:
        raise ValueError(f"Q file needs a Q or Q_mean column, got {list(header)}")
    se_col = lower.get("q_se")
    n_col = lower.get("n_oracle")
    tier_col = lower.get("tier")
    out = {}
    for row in rows:
        rec = {"Q": float(row[q_col])}
        if se_col and row.get(se_col, "") != "":
            rec["se"] = float(row[se_col])
        if n_col and row.get(n_col, "") != "":
            rec["n"] = int(float(row[n_col]))
        if tier_col and row.get(tier_col, "") != "":
            rec["tier"] = row[tier_col].strip()
        out[int(row["map_id"])] = rec
    return out


# ---------------------------------------------------------------------------
# Estimation helpers
# ---------------------------------------------------------------------------

def rank_groups(Q, k):
    """Split map indices into k equal-count groups by increasing Q."""
    order = np.argsort(Q, kind="mergesort")
    return np.array_split(order, k)


def t_interval(values):
    n = len(values)
    mean = float(np.mean(values))
    if n < 2:
        return mean, 0.0
    half = float(stats.t.ppf(0.975, n - 1) * np.std(values, ddof=1) / math.sqrt(n))
    return mean, half


def holm(p_values):
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def ols_slope(x, y):
    xm, ym = x.mean(), y.mean()
    sxx = float(((x - xm) ** 2).sum())
    slope = float(((x - xm) * (y - ym)).sum() / sxx)
    intercept = float(ym - slope * xm)
    resid = y - (intercept + slope * x)
    sigma2 = float(resid @ resid) / (len(x) - 2)
    se = math.sqrt(sigma2 / sxx)
    t_stat = slope / se if se > 0 else 0.0
    p_value = float(2.0 * stats.t.sf(abs(t_stat), len(x) - 2))
    return intercept, slope, se, t_stat, p_value


def bootstrap_setup(Q, n_boot, seed):
    """Cluster bootstrap over maps; quartile split recomputed inside each draw."""
    rng = np.random.default_rng(seed)
    M = len(Q)
    idx = rng.integers(0, M, size=(n_boot, M))
    Qb = Q[idx]
    order = np.argsort(Qb, axis=1, kind="mergesort")
    n_side = max(1, int(round(0.25 * M)))
    low = np.zeros((n_boot, M), dtype=float)
    high = np.zeros((n_boot, M), dtype=float)
    rows = np.arange(n_boot)[:, None]
    low[rows, order[:, :n_side]] = 1.0
    high[rows, order[:, -n_side:]] = 1.0
    return idx, low, high, n_side


def bootstrap_slope(L, D, idx):
    Lb = L[idx]
    Db = D[idx]
    Lm = Lb.mean(axis=1, keepdims=True)
    Dm = Db.mean(axis=1, keepdims=True)
    num = ((Lb - Lm) * (Db - Dm)).sum(axis=1)
    den = ((Lb - Lm) ** 2).sum(axis=1)
    return num / den


def bootstrap_contrast(D, idx, low, high, n_side):
    # masks live on resampled positions, so D must be resampled the same way
    Db = D[idx]
    d_low = (low * Db).sum(axis=1) / n_side
    d_high = (high * Db).sum(axis=1) / n_side
    return d_low - d_high


def percentile_ci(values, level=0.95):
    lo = (1.0 - level) / 2.0
    return float(np.quantile(values, lo)), float(np.quantile(values, 1.0 - lo))


def boot_p_value(values):
    return float(min(1.0, 2.0 * min(np.mean(values <= 0), np.mean(values >= 0))))


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def analyse(results_path, oracle_path, out_dir, n_bins, n_boot, seed, focus_pair,
            q_file=None, rep_col="rep_id", strategy_cols=None):
    os.makedirs(out_dir, exist_ok=True)
    maps, strategies, Y = read_eval_table(results_path, rep_col, strategy_cols)
    M, S, T = Y.shape
    map_means = Y.mean(axis=2)  # (M, S)

    oracle_col = strategies.index("oracle") if "oracle" in strategies else None
    q_se = None
    q_tiers = None
    if q_file:
        qtab = read_q_file(q_file)
        missing = [m for m in maps if m not in qtab]
        if missing:
            raise ValueError(f"Q file missing {len(missing)} maps, first: {missing[:5]}")
        Q = np.array([qtab[m]["Q"] for m in maps], dtype=float)
        q_source = os.path.basename(q_file)
        n_oracle = np.array([qtab[m].get("n", 1) for m in maps], dtype=int)
        if all("se" in qtab[m] for m in maps):
            q_se = np.array([qtab[m]["se"] for m in maps], dtype=float)
        if all("tier" in qtab[m] for m in maps):
            q_tiers = [qtab[m]["tier"] for m in maps]
    elif oracle_path:
        samples = read_oracle_samples(oracle_path)
        missing = [m for m in maps if m not in samples]
        if missing:
            raise ValueError(f"oracle samples missing for {len(missing)} maps, first: {missing[:5]}")
        Q = np.array([np.mean(samples[m]) for m in maps], dtype=float)
        q_source = os.path.basename(oracle_path)
        n_oracle = np.array([len(samples[m]) for m in maps])
    elif oracle_col is not None:
        Q = map_means[:, oracle_col]
        q_source = "in-sample oracle column"
        n_oracle = np.full(M, T)
        print("warning: no independent Oracle samples given; Q uses the evaluation draws")
    else:
        raise ValueError("need --q-file, --oracle-samples or an oracle column")

    luck = Q - Q.mean()

    # ---- shared map table -------------------------------------------------
    percentile = np.empty(M)
    order = np.argsort(Q, kind="mergesort")
    percentile[order] = np.arange(M) / max(1, M - 1)
    if q_tiers is not None:
        tier_labels = list(q_tiers)
    else:
        tier = np.empty(M, dtype=int)
        for t, idxs in enumerate(np.array_split(order, 3)):
            tier[idxs] = t
        tier_labels = [TIER_LABELS[t] for t in tier]
    with open(os.path.join(out_dir, "q_table.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["map_id", "Q", "luck", "q_percentile", "tier", "n_oracle"])
        for i, m in enumerate(maps):
            w.writerow([m, round(float(Q[i]), 4), round(float(luck[i]), 4),
                        round(float(percentile[i]), 4), tier_labels[i], int(n_oracle[i])])

    # ---- conditional means on equal-count bins ---------------------------
    bins = rank_groups(Q, n_bins)
    bin_labels = BIN_LABELS_7 if n_bins == 7 else [f"档{k + 1}" for k in range(n_bins)]
    bin_records = []
    for k, idxs in enumerate(bins):
        rec = {
            "bin": k,
            "label": bin_labels[k],
            "n_maps": int(len(idxs)),
            "q_mean": float(Q[idxs].mean()),
            "q_min": float(Q[idxs].min()),
            "q_max": float(Q[idxs].max()),
            "strategies": {},
        }
        for j, s in enumerate(strategies):
            mean, half = t_interval(map_means[idxs, j])
            games = Y[idxs, j, :].ravel()
            rec["strategies"][s] = {
                "mean": round(mean, 3),
                "ci95": round(half, 3),
                "survival_rate": round(float(np.mean(games > 0)), 4),
                "n_games": int(games.size),
            }
        bin_records.append(rec)

    with open(os.path.join(out_dir, "conditional_means.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["bin", "label", "q_mean", "q_min", "q_max", "n_maps",
                    "strategy", "mean", "ci95", "survival_rate", "n_games"])
        for rec in bin_records:
            for s in strategies:
                st = rec["strategies"][s]
                w.writerow([rec["bin"], rec["label"], round(rec["q_mean"], 3),
                            round(rec["q_min"], 3), round(rec["q_max"], 3), rec["n_maps"],
                            s, st["mean"], st["ci95"], st["survival_rate"], st["n_games"]])

    # ---- three-tier summary (file tiers when given, else equal tertiles) --
    if q_tiers is not None:
        tier_groups = []
        for lab in TIER_LABELS:
            idxs = np.array([i for i in range(M) if q_tiers[i] == lab], dtype=int)
            if len(idxs):
                tier_groups.append((lab, idxs))
        known = {i for _, idxs in tier_groups for i in idxs}
        rest = np.array([i for i in range(M) if i not in known], dtype=int)
        if len(rest):
            tier_groups.append(("其他", rest))
    else:
        tier_groups = [(TIER_LABELS[t], idxs) for t, idxs in enumerate(np.array_split(order, 3))]

    tier_records = []
    for t, (lab, idxs) in enumerate(tier_groups):
        rec = {
            "tier": t,
            "label": lab,
            "n_maps": int(len(idxs)),
            "q_mean": float(Q[idxs].mean()),
            "q_min": float(Q[idxs].min()),
            "q_max": float(Q[idxs].max()),
            "strategies": {},
        }
        for j, s in enumerate(strategies):
            mean, half = t_interval(map_means[idxs, j])
            games = Y[idxs, j, :].ravel()
            rec["strategies"][s] = {
                "mean": round(mean, 3),
                "ci95": round(half, 3),
                "survival_rate": round(float(np.mean(games > 0)), 4),
                "n_games": int(games.size),
            }
        tier_records.append(rec)

    with open(os.path.join(out_dir, "conditional_means_tiers.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["tier", "label", "q_mean", "q_min", "q_max", "n_maps",
                    "strategy", "mean", "ci95", "survival_rate", "n_games"])
        for rec in tier_records:
            for s in strategies:
                st = rec["strategies"][s]
                w.writerow([rec["tier"], rec["label"], round(rec["q_mean"], 3),
                            round(rec["q_min"], 3), round(rec["q_max"], 3), rec["n_maps"],
                            s, st["mean"], st["ci95"], st["survival_rate"], st["n_games"]])

    # ---- pairwise reversal tests -----------------------------------------
    pool = [s for s in strategies if s != "oracle"]
    idx_boot, low_mask, high_mask, n_side = bootstrap_setup(Q, n_boot, seed)
    order_q = np.argsort(Q, kind="mergesort")
    low_point = np.zeros(M, dtype=bool)
    high_point = np.zeros(M, dtype=bool)
    low_point[order_q[:n_side]] = True
    high_point[order_q[-n_side:]] = True

    rows = []
    for a_i, a in enumerate(pool):
        for b in pool[a_i + 1:]:
            ja, jb = strategies.index(a), strategies.index(b)
            D = map_means[:, ja] - map_means[:, jb]
            intercept, slope, se, t_stat, p_slope = ols_slope(luck, D)
            crossing = -intercept / slope if slope != 0 else float("nan")
            d_low = float(D[low_point].mean())
            d_high = float(D[high_point].mean())
            contrast = d_low - d_high

            slope_boot = bootstrap_slope(luck, D, idx_boot)
            contrast_boot = bootstrap_contrast(D, idx_boot, low_mask, high_mask, n_side)
            slope_ci = percentile_ci(slope_boot)
            contrast_ci = percentile_ci(contrast_boot)
            p_contrast = boot_p_value(contrast_boot)

            rows.append({
                "a": a,
                "b": b,
                "slope": slope,
                "slope_se": se,
                "slope_ci_low": slope_ci[0],
                "slope_ci_high": slope_ci[1],
                "p_slope": p_slope,
                "cross_luck": crossing,
                "cross_in_range": bool(np.isfinite(crossing) and luck.min() <= crossing <= luck.max()),
                "d_low": d_low,
                "d_high": d_high,
                "contrast": contrast,
                "contrast_ci_low": contrast_ci[0],
                "contrast_ci_high": contrast_ci[1],
                "p_contrast": p_contrast,
                "flip": bool(d_low * d_high < 0),
            })

    p_slope_holm = holm([r["p_slope"] for r in rows])
    p_contrast_holm = holm([r["p_contrast"] for r in rows])
    for r, ps, pc in zip(rows, p_slope_holm, p_contrast_holm):
        r["p_slope_holm"] = float(ps)
        r["p_contrast_holm"] = float(pc)

    rows.sort(key=lambda r: r["p_slope_holm"])
    with open(os.path.join(out_dir, "reversal_tests.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["strategy_a", "strategy_b", "slope_per_luck", "slope_ci_low", "slope_ci_high",
                    "p_slope", "p_slope_holm", "cross_luck", "cross_in_range",
                    "d_low_quartile", "d_high_quartile", "contrast", "contrast_ci_low",
                    "contrast_ci_high", "p_contrast", "p_contrast_holm", "sign_flip"])
        for r in rows:
            w.writerow([r["a"], r["b"], round(r["slope"], 4), round(r["slope_ci_low"], 4),
                        round(r["slope_ci_high"], 4), round(r["p_slope"], 5), round(r["p_slope_holm"], 5),
                        round(r["cross_luck"], 3) if np.isfinite(r["cross_luck"]) else "",
                        r["cross_in_range"], round(r["d_low"], 3), round(r["d_high"], 3),
                        round(r["contrast"], 3), round(r["contrast_ci_low"], 3),
                        round(r["contrast_ci_high"], 3), round(r["p_contrast"], 5),
                        round(r["p_contrast_holm"], 5), r["flip"]])

    # ---- focus pair for the right-hand panel -----------------------------
    if focus_pair:
        fa, fb = [x.strip() for x in focus_pair.split(",")]
        focus = next(r for r in rows if r["a"] == fa and r["b"] == fb)
    else:
        focus = rows[0]

    # ---- report table -----------------------------------------------------
    pool_for_table = pool
    lines = ["| 质量档 | Q 均值 | 地图数 | " + " | ".join(short_of(s) for s in pool_for_table) + " |",
             "|---|---:|---:|" + "---:|" * len(pool_for_table)]
    for rec in bin_records:
        cells = [f"{rec['strategies'][s]['mean']:.2f} ± {rec['strategies'][s]['ci95']:.2f}"
                 for s in pool_for_table]
        lines.append(f"| {rec['label']} | {rec['q_mean']:.2f} | {rec['n_maps']} | " + " | ".join(cells) + " |")
    with open(os.path.join(out_dir, "table_quality.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    lines_t = ["| 地图档 | Q 范围 | 地图数 | " + " | ".join(short_of(s) for s in pool_for_table) + " |",
               "|---|---|---:|" + "---:|" * len(pool_for_table)]
    for rec in tier_records:
        cells = [f"{rec['strategies'][s]['mean']:.2f} ± {rec['strategies'][s]['ci95']:.2f}"
                 for s in pool_for_table]
        lines_t.append(f"| {rec['label']} | {rec['q_min']:.2f}–{rec['q_max']:.2f} | {rec['n_maps']} | "
                       + " | ".join(cells) + " |")
    with open(os.path.join(out_dir, "table_tiers.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines_t) + "\n")

    # ---- figure -----------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.4), dpi=160,
                             gridspec_kw={"width_ratios": [1.1, 1.0]})
    ax = axes[0]
    xs = [rec["q_mean"] for rec in bin_records]
    for j, s in enumerate(pool):
        ys = [rec["strategies"][s]["mean"] for rec in bin_records]
        es = [rec["strategies"][s]["ci95"] for rec in bin_records]
        ax.errorbar(xs, ys, yerr=es, marker="o", ms=3.5, lw=1.4, capsize=2.5,
                    color=color_of(s, j), label=label_of(s))
    if "oracle" in strategies:
        oracle_means = [rec["strategies"]["oracle"]["mean"] for rec in bin_records]
        ax.plot(xs, oracle_means, ls="--", lw=1.4, color="#222222", label="Oracle（上界）")
    ax.set_xlabel("地图质量 Q(M)（独立 Oracle 样本均值）")
    ax.set_ylabel("条件期望终局战力 E[R | Q]")
    ax.set_title("(a) 条件期望曲线（误差棒为地图聚类 95% CI）", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, ncol=2, frameon=False)

    ax = axes[1]
    ordered = sorted(rows, key=lambda r: r["slope"])
    ypos = np.arange(len(ordered))
    focus_key = (focus["a"], focus["b"])
    for y, r in zip(ypos, ordered):
        is_focus = (r["a"], r["b"]) == focus_key
        color = "#d90368" if is_focus else "#4c72b0"
        ax.plot([r["slope_ci_low"], r["slope_ci_high"]], [y, y],
                color=color, lw=1.3, alpha=0.85, solid_capstyle="round")
        ax.plot(r["slope"], y, marker="D" if r["flip"] else "o", ms=4.2,
                color=color, zorder=3)
    ax.axvline(0.0, color="#555555", lw=1.0)
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{short_of(r['a'])} − {short_of(r['b'])}" for r in ordered],
                       fontsize=7.6)
    ax.set_ylim(-0.8, len(ordered) - 0.2)
    ax.set_xlabel("斜率：收益差随地图质量的变化（分 / 单位 luck）")
    ax.set_title(f"(b) {len(ordered)} 对策略的排序反转检验（95% bootstrap CI）", fontsize=10)
    ax.grid(alpha=0.25, axis="x")
    from matplotlib.lines import Line2D
    handles = [
        Line2D([], [], marker="o", ls="none", color="#4c72b0", ms=4.2, label="斜率点估计"),
        Line2D([], [], marker="D", ls="none", color="#4c72b0", ms=4.2, label="四分位档符号翻转"),
        Line2D([], [], marker="o", ls="none", color="#d90368", ms=4.2, label="重点对照对"),
    ]
    ax.legend(handles=handles, fontsize=7.2, loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "quality_curves.png"))
    plt.close(fig)

    # ---- summary ----------------------------------------------------------
    summary = {
        "meta": {
            "results": os.path.basename(results_path),
            "q_source": q_source,
            "maps": int(M),
            "reps": int(T),
            "strategies": strategies,
            "bins": n_bins,
            "bootstrap_draws": n_boot,
            "seed": seed,
        },
        "quality": {
            "mean": round(float(Q.mean()), 4),
            "sd": round(float(Q.std(ddof=1)), 4),
            "min": round(float(Q.min()), 3),
            "max": round(float(Q.max()), 3),
            "corr_with_in_sample_oracle": (
                round(float(np.corrcoef(Q, map_means[:, oracle_col])[0, 1]), 4)
                if oracle_col is not None else None
            ),
        },
        "bins": bin_records,
        "tiers": tier_records,
        "focus_pair": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in focus.items()},
        "reversals": [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in rows],
    }
    if q_se is not None:
        between = float(Q.var(ddof=1))
        mean_se2 = float(np.mean(q_se ** 2))
        summary["quality"].update({
            "q_se_mean": round(float(np.mean(q_se)), 4),
            "reliability": round(max(0.0, 1.0 - mean_se2 / between), 4) if between > 0 else None,
        })
    with open(os.path.join(out_dir, "quality_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # ---- console report ---------------------------------------------------
    print(f"maps={M}, reps={T}, strategies={len(strategies)}, Q in [{Q.min():.2f}, {Q.max():.2f}]")
    if summary["quality"]["corr_with_in_sample_oracle"] is not None:
        print(f"corr(Q_independent, Q_in_sample) = {summary['quality']['corr_with_in_sample_oracle']:.3f}")
    print(f"focus pair: {focus['a']} vs {focus['b']}, slope={focus['slope']:+.3f} "
          f"CI=({focus['slope_ci_low']:+.3f}, {focus['slope_ci_high']:+.3f}), "
          f"p={focus['p_slope']:.4f}, Holm={focus['p_slope_holm']:.4f}")
    flips = [r for r in rows if r["flip"]]
    print(f"sign flips: {len(flips)} / {len(rows)} pairs")
    for r in rows[:5]:
        print(f"  {r['a']:<16} vs {r['b']:<16} slope={r['slope']:+.3f} "
              f"p_holm={r['p_slope_holm']:.3f} flip={r['flip']}")
    return summary


def main():
    ap = argparse.ArgumentParser(description="Q(M), conditional means and reversal tests")
    ap.add_argument("--results", required=True, help="wide (map_id, rep, strategies...) or long table")
    ap.add_argument("--oracle-samples", default=None, help="map_id, sample_id, oracle")
    ap.add_argument("--q-file", default=None, help="per-map Q summary: map_id, Q (or Q_mean), optional q_se/n_oracle/tier")
    ap.add_argument("--rep-col", default="rep_id", help="replicate column of the wide table (default rep_id)")
    ap.add_argument("--strategy-cols", default=None, help="comma-separated reward columns; default all non-id columns")
    ap.add_argument("--out-dir", default="quality_out")
    ap.add_argument("--bins", type=int, default=7)
    ap.add_argument("--bootstrap", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--focus-pair", default=None, help='e.g. "ce_conservative,greedy"')
    args = ap.parse_args()

    strategy_cols = args.strategy_cols.split(",") if args.strategy_cols else None
    analyse(args.results, args.oracle_samples, args.out_dir, args.bins,
            args.bootstrap, args.seed, args.focus_pair,
            q_file=args.q_file, rep_col=args.rep_col, strategy_cols=strategy_cols)


if __name__ == "__main__":
    main()
