"""Q 测量噪声下的 7 档稳定性：按 Q_mean ± Q_se 的正态近似做整图重抽样。

逐种子的 20 次 Oracle 求解未落盘（重跑约 30 min），故此处用正态近似：
Q*_m = Q_mean_m + Q_se_m * Z_m,  Z ~ N(0,1) 独立。
"""
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
SIM = next((p for p in (os.path.join(BASE, "repo_latest", "sim_v2_one_layer"),
                        os.path.join(BASE, "sim_v2_one_layer"))
            if os.path.exists(os.path.join(p, "map_quality.csv"))), None)
if SIM is None:
    raise SystemExit("map_quality.csv not found under repo_latest/ or the repo root")
QUALITY = os.path.join(SIM, "map_quality.csv")
OUT = os.path.join(HERE, "q_stability.json")

N_BINS = 7
N_DRAWS = 4000
SEED = 20261208


def load_quality():
    q, se = {}, {}
    with open(QUALITY, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            m = int(row["map_id"])
            q[m] = float(row["Q_mean"])
            se[m] = float(row["Q_se"])
    return q, se


def bin_ids(Q):
    order = np.argsort(Q, kind="mergesort")
    sizes = np.full(N_BINS, len(Q) // N_BINS)
    sizes[: len(Q) % N_BINS] += 1
    bounds = np.cumsum(sizes)[:-1]
    rank = np.empty(len(Q), dtype=int)
    rank[order] = np.arange(len(Q))
    return np.searchsorted(bounds, rank, side="right"), bounds


def main():
    qtab, setab = load_quality()
    ids = sorted(qtab)
    Q0 = np.array([qtab[m] for m in ids], dtype=float)
    se = np.array([setab[m] for m in ids], dtype=float)
    bins0, bounds = bin_ids(Q0)

    rng = np.random.default_rng(SEED)
    z = rng.standard_normal(size=(N_DRAWS, len(ids)))
    Qb = Q0[None, :] + se[None, :] * z
    order = np.argsort(Qb, axis=1, kind="mergesort")
    rank = np.empty_like(order)
    rows = np.arange(N_DRAWS)[:, None]
    rank[rows, order] = np.arange(len(ids))
    bins_b = np.searchsorted(bounds, rank, side="right")

    same = bins_b == bins0[None, :]
    stay_low = same[:, bins0 == 0].mean(axis=1)
    stay_high = same[:, bins0 == N_BINS - 1].mean(axis=1)

    def jaccard(k):
        orig = bins0 == k
        inter = (bins_b[:, orig] == k).sum(axis=1)
        union = orig.sum() + (bins_b == k).sum(axis=1) - inter
        return inter / union

    j_low = jaccard(0)
    j_high = jaccard(N_BINS - 1)
    shift = np.abs(bins_b - bins0[None, :])
    edge_q = [float(Q0[np.argsort(Q0, kind="mergesort")][b]) for b in bounds]

    res = {
        "method": "Q* = Q_mean + Q_se * N(0,1), independent per map (normal approximation)",
        "seed": SEED,
        "n_draws": N_DRAWS,
        "n_maps": len(ids),
        "q_se_mean": round(float(se.mean()), 4),
        "q_se_max": round(float(se.max()), 4),
        "bin_sizes": [int((bins0 == k).sum()) for k in range(N_BINS)],
        "bin_boundaries_q": [round(v, 4) for v in edge_q],
        "overall_same_bin": round(float(same.mean()), 4),
        "per_bin_stay": [round(float(same[:, bins0 == k].mean()), 4) for k in range(N_BINS)],
        "stay_low_bin": round(float(stay_low.mean()), 4),
        "stay_low_ci95": [round(float(np.quantile(stay_low, 0.025)), 4),
                          round(float(np.quantile(stay_low, 0.975)), 4)],
        "stay_high_bin": round(float(stay_high.mean()), 4),
        "stay_high_ci95": [round(float(np.quantile(stay_high, 0.025)), 4),
                           round(float(np.quantile(stay_high, 0.975)), 4)],
        "jaccard_low": round(float(j_low.mean()), 4),
        "jaccard_low_ci95": [round(float(np.quantile(j_low, 0.025)), 4),
                             round(float(np.quantile(j_low, 0.975)), 4)],
        "jaccard_high": round(float(j_high.mean()), 4),
        "jaccard_high_ci95": [round(float(np.quantile(j_high, 0.025)), 4),
                              round(float(np.quantile(j_high, 0.975)), 4)],
        "mean_abs_bin_shift": round(float(shift.mean()), 4),
        "share_shift_ge2": round(float((shift >= 2).mean()), 4),
        "random_baseline_same_bin": round(
            float(sum(float((bins0 == k).mean()) ** 2 for k in range(N_BINS))), 4),
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
