"""Recompute per-map variance metrics for the 4-adaptive-strategy pool.

Reads sim_v2_one_layer/results.csv, excludes the fixed baseline, and writes
per_map_metrics_pool4.csv with the same schema as the 5-strategy file.
"""

import argparse
import csv
import math
import os
from collections import defaultdict

import numpy as np

POOL4 = ["ce_conservative", "ce_balanced", "ce_aggressive", "greedy"]


def read_results(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def compute_pool4(results_path):
    rows = read_results(results_path)
    by_map = defaultdict(list)
    for row in rows:
        by_map[int(row["map_id"])].append(row)

    k = len(POOL4)
    h_mat = np.eye(k) - np.ones((k, k)) / k
    out = []

    for mid in sorted(by_map):
        mr = sorted(by_map[mid], key=lambda r: int(r["event_seed"]))
        y = np.array([[float(r[s]) for s in POOL4] for r in mr], dtype=float)
        t = y.shape[0]
        if t < 2:
            raise ValueError(f"map {mid} has fewer than 2 event seeds")

        q_values = {float(r["map_quality"]) for r in mr}
        q_se_values = {float(r["q_se"]) for r in mr}
        tiers = {r["tier"].strip() for r in mr}
        if len(q_values) != 1 or len(q_se_values) != 1 or len(tiers) != 1:
            raise ValueError(f"map {mid} has inconsistent q/q_se/tier across rows")

        mu = y.mean(axis=0)
        cov = np.cov(y, rowvar=False, ddof=1)
        v_s = float((mu @ h_mat @ mu) / k - np.trace(h_mat @ cov) / (k * t))
        v_u = float(y.var(axis=0, ddof=1).mean())
        denom = v_s + v_u
        eta = v_s / denom if denom > 0 else float("nan")
        gap = float(mu.max() - mu.min())

        out.append({
            "map_id": mid,
            "map_seed": int(mr[0]["map_seed"]),
            "map_quality": round(float(mr[0]["map_quality"]), 4),
            "q_se": round(float(mr[0]["q_se"]), 4),
            "V_S": round(v_s, 4),
            "V_U": round(v_u, 4),
            "eta_S": round(eta, 4) if not math.isnan(eta) else "",
            "max_mean_gap": round(gap, 4),
            "tier": mr[0]["tier"].strip(),
        })
    return out


def write_csv(rows, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fields = ["map_id", "map_seed", "map_quality", "q_se",
              "V_S", "V_U", "eta_S", "max_mean_gap", "tier"]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description="Recompute 4-pool per-map metrics")
    ap.add_argument("--results", default="sim_v2_one_layer/results.csv")
    ap.add_argument("--out", default="section3_2_outputs/per_map_metrics_pool4.csv")
    args = ap.parse_args()

    rows = compute_pool4(args.results)
    write_csv(rows, args.out)
    print(f"wrote {len(rows)} maps to {args.out}")


if __name__ == "__main__":
    main()
