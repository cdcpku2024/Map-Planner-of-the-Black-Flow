"""非参数版 Q 分箱稳定性：重跑逐种子 Oracle top-3 值，再整体重抽样。

与 q_stability.py 的区别只在 Q* 的生成方式：
  q_stability.py    Q* = Q_mean + Q_se * N(0,1)（正态近似）
  本脚本            Q* 为 20 个逐种子 Q3 值的经验分布中重抽 20 个取均值

逐种子值与正式实验同源：map_seed 1000-1149 各用事件种子 20-39 求解
solve_oracle_kbest(k=3)，每种子取前 3 条路线均值，再对 20 个种子取平均。
求解完成后先与 map_quality.csv 的 Q_mean/Q_sd 对账，再做 4000 次重抽样。

输出（写在本脚本旁）：
  q_seed_samples.csv    150 x 20 的逐种子 Q3 值
  q_stability_raw.json  与 q_stability.json 同结构的稳定性统计
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import csv
import json
import math
import multiprocessing as mp
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
SIM = next((p for p in (os.path.join(BASE, "repo_latest", "sim_v2_one_layer"),
                        os.path.join(BASE, "sim_v2_one_layer"))
            if os.path.exists(os.path.join(p, "map_quality.csv"))), None)
if SIM is None:
    raise SystemExit("map_quality.csv not found under repo_latest/ or the repo root")
sys.path.insert(0, SIM)
sys.path.insert(0, HERE)

from env import generate_map_layout, realize_events  # noqa: E402
from policies import solve_oracle_kbest  # noqa: E402
from q_stability import N_BINS, N_DRAWS, SEED, bin_ids, load_quality  # noqa: E402

N_MAPS = 150
N_Q = 20
TOP_K = 3
OFFSET = 1000
EVAL_EVENTS = 20  # Q seeds start at 20, same as run_parallel.py
SAMPLES_CSV = os.path.join(HERE, "q_seed_samples.csv")
RAW_JSON = os.path.join(HERE, "q_stability_raw.json")
PARAM_JSON = os.path.join(HERE, "q_stability.json")


def _one_map(map_id):
    layout = generate_map_layout(OFFSET + map_id)
    vals = []
    for k in range(N_Q):
        m = realize_events(layout, EVAL_EVENTS + k)
        v = solve_oracle_kbest(m, k=TOP_K)
        if not v:
            v = [0]
        vals.append(float(np.mean(v)))
    return map_id, vals


def compute_samples(force=False):
    if os.path.exists(SAMPLES_CSV) and not force:
        rows = list(csv.DictReader(open(SAMPLES_CSV, encoding="utf-8-sig")))
        if len(rows) == N_MAPS * N_Q:
            print(f"reuse {SAMPLES_CSV} ({len(rows)} rows)", flush=True)
            return
    tasks = list(range(N_MAPS))
    t0 = time.time()
    done_vals = {}
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=20, maxtasksperchild=25) as pool:
        for done, (mid, vals) in enumerate(pool.imap_unordered(_one_map, tasks, chunksize=1), 1):
            done_vals[mid] = vals
            if done % 5 == 0 or done == N_MAPS:
                elapsed = time.time() - t0
                eta = elapsed / done * (N_MAPS - done)
                print(f"[{done}/{N_MAPS}] maps, elapsed {elapsed:.0f}s, eta {eta:.0f}s",
                      flush=True)
    with open(SAMPLES_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["map_id", "map_seed", "q_seed", "q3"])
        for mid in range(N_MAPS):
            for k, v in enumerate(done_vals[mid]):
                w.writerow([mid, OFFSET + mid, EVAL_EVENTS + k, f"{v:.6f}"])
    print(f"saved {SAMPLES_CSV}", flush=True)


def check_against_map_quality(S):
    qtab, _ = load_quality()
    ids = sorted(qtab)
    qref = np.array([qtab[m] for m in ids])
    mean = S.mean(axis=1)
    sd = S.std(axis=1, ddof=1)
    print(f"consistency: max |mean-Q_mean| = {np.abs(mean - qref).max():.2e}", flush=True)
    return float(np.abs(mean - qref).max())


def resample(S):
    qtab, _ = load_quality()
    ids = sorted(qtab)
    Q0 = np.array([qtab[m] for m in ids])
    bins0, bounds = bin_ids(Q0)

    rng = np.random.default_rng(SEED)
    Qb = np.empty((N_DRAWS, len(ids)))
    for m in range(len(ids)):
        idx = rng.integers(0, N_Q, size=(N_DRAWS, N_Q))
        Qb[:, m] = S[m][idx].mean(axis=1)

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
        "method": "nonparametric: resample 20 of the 20 per-seed Q3 values with "
                  "replacement per map, 4000 draws",
        "seed": SEED,
        "n_draws": N_DRAWS,
        "n_maps": len(ids),
        "q_se_mean": round(float(S.std(axis=1, ddof=1).mean() / math.sqrt(N_Q)), 4),
        "q_se_max": round(float((S.std(axis=1, ddof=1) / math.sqrt(N_Q)).max()), 4),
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
    if os.path.exists(PARAM_JSON):
        par = json.load(open(PARAM_JSON, encoding="utf-8"))
        res["compare_parametric"] = {
            k: {"normal": par[k], "nonparametric": res[k]}
            for k in ("overall_same_bin", "per_bin_stay", "stay_low_bin",
                      "stay_high_bin", "jaccard_low", "jaccard_high",
                      "mean_abs_bin_shift", "share_shift_ge2")
        }
    return res


def main():
    force = "--force" in sys.argv
    compute_samples(force=force)
    rows = list(csv.DictReader(open(SAMPLES_CSV, encoding="utf-8-sig")))
    S = np.zeros((N_MAPS, N_Q))
    for r in rows:
        S[int(r["map_id"]), int(r["q_seed"]) - EVAL_EVENTS] = float(r["q3"])
    check_against_map_quality(S)
    res = resample(S)
    with open(RAW_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    print(f"saved {RAW_JSON}", flush=True)


if __name__ == "__main__":
    main()
