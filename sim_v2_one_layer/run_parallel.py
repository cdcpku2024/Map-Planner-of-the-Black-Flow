"""Parallel batch experiment for the one-layer v2 model.

Design: N maps x T evaluation event seeds x 5 strategies, plus an independent
Oracle-only event block of Q seeds per map used to estimate map quality Q(M).
This keeps the Q(M) estimate independent of the event seeds on which the
strategies are evaluated, as required by the module-II regression.

Outputs (written next to this script):
    results.csv            one row per (map, evaluation event seed)
    map_quality.csv        one row per map (Q estimate and its error)
    per_map_strategy.csv   one row per (map, strategy) aggregate
    per_map_metrics.csv    per-map V_S, V_U, eta_S and tier
    summary.json            strategy/tier aggregates, regressions, variance
    fig1..fig3             existing figures from analyze_and_plot
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import json
import math
import multiprocessing as mp
import time
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats

from env import generate_map_layout, realize_events
from policies import run_episode, solve_oracle_c, solve_oracle_kbest
from run_experiment import STRATEGIES, analyze_and_plot, assign_tiers

STRATEGY_NAMES = [s for s in STRATEGIES if s != "oracle"]


def _run_one_map(task: Tuple[int, int, int, int, int]) -> Dict:
    map_id, map_seed, n_events, n_q, top_k = task
    layout = generate_map_layout(map_seed)

    # Independent Oracle-only sample for Q(M). The same solve supplies both
    # the best-route value (for event luck) and the top-k mean (map quality).
    q_vals = []
    q1_vals = []
    for k in range(n_q):
        m = realize_events(layout, n_events + k)
        vals = solve_oracle_kbest(m, k=top_k)
        if not vals:
            vals = [0]
        q_vals.append(float(np.mean(vals)))
        q1_vals.append(float(vals[0]))
    q_mean = float(np.mean(q_vals))
    q1_mean = float(np.mean(q1_vals))
    q_sd = float(np.std(q_vals, ddof=1)) if len(q_vals) > 1 else 0.0
    q_se = q_sd / math.sqrt(len(q_vals)) if q_vals else 0.0

    rows: List[Dict] = []
    violations = 0
    for e in range(n_events):
        m = realize_events(layout, e)
        oracle_val = solve_oracle_c(m)
        row = {
            "map_id": map_id,
            "map_seed": map_seed,
            "event_seed": e,
            "oracle": oracle_val,
        }
        partial = []
        for s in STRATEGY_NAMES:
            reward, alive = run_episode(m, s)
            row[s] = reward
            row[f"success_{s}"] = int(alive)
            partial.append(reward)
        row["oracle_violation"] = int(max(partial) > oracle_val)
        violations += row["oracle_violation"]
        rows.append(row)

    return {
        "map_id": map_id,
        "map_seed": map_seed,
        "q_mean": q_mean,
        "q1_mean": q1_mean,
        "q_sd": q_sd,
        "q_se": q_se,
        "n_q": len(q_vals),
        "top_k": top_k,
        "violations": violations,
        "rows": rows,
    }


def _collect_matrix(rows: List[Dict], n_events: int) -> Tuple[List[int], np.ndarray]:
    """Return map_ids and an (N, T, K) reward array ordered by strategy list."""
    map_ids = sorted({r["map_id"] for r in rows})
    arr = np.empty((len(map_ids), n_events, len(STRATEGY_NAMES)), dtype=float)
    by_key = {(r["map_id"], r["event_seed"]): r for r in rows}
    for i, mid in enumerate(map_ids):
        for k in range(n_events):
            r = by_key[(mid, k)]
            arr[i, k, :] = [r[s] for s in STRATEGY_NAMES]
    return map_ids, arr


def _variance_components(y: np.ndarray, n_events: int) -> Dict:
    """Balanced two-way random-effects ANOVA (map x strategy) estimates.

    Raw estimates can be negative in finite samples; they are reported as-is.
    """
    n_maps, n_events, n_strats = y.shape
    grand = float(y.mean())
    cell = y.mean(axis=1)                    # (N, K)
    map_mean = y.mean(axis=(1, 2))           # (N,)
    strat_mean = y.mean(axis=(0, 1))         # (K,)
    ms_e = float(y.var(axis=1, ddof=1).mean())

    ss_ab = n_events * np.sum(
        (cell - map_mean[:, None] - strat_mean[None, :] + grand) ** 2
    )
    ms_ab = ss_ab / ((n_maps - 1) * (n_strats - 1))
    ms_a = n_events * n_strats * np.sum((map_mean - grand) ** 2) / (n_maps - 1)
    ms_b = n_events * n_maps * np.sum((strat_mean - grand) ** 2) / (n_strats - 1)

    s2_eps = ms_e
    s2_ms = (ms_ab - ms_e) / n_events
    s2_m = (ms_a - ms_ab) / (n_events * n_strats)
    s2_s = (ms_b - ms_ab) / (n_events * n_maps)
    comps = np.array([s2_m, s2_s, s2_ms, s2_eps])
    total = float(comps.sum())
    return {
        "method": "balanced two-way random-effects ANOVA; raw estimates",
        "n_maps": n_maps,
        "n_events": n_events,
        "n_strategies": n_strats,
        "sigma2_map": round(float(s2_m), 4),
        "sigma2_strategy": round(float(s2_s), 4),
        "sigma2_interaction": round(float(s2_ms), 4),
        "sigma2_within": round(float(s2_eps), 4),
        "variance_observed": round(float(y.var(ddof=1)), 4),
        "component_sum": round(total, 4),
        "contribution": {
            "map": round(float(s2_m / total), 4) if total > 0 else None,
            "strategy": round(float(s2_s / total), 4) if total > 0 else None,
            "interaction": round(float(s2_ms / total), 4) if total > 0 else None,
            "within": round(float(s2_eps / total), 4) if total > 0 else None,
        },
    }


def _per_map_metrics(
    rows: List[Dict], n_events: int
) -> Tuple[List[Dict], List[Dict]]:
    """Plan 5.1 bias-corrected V_S(m), V_U(m), eta_S(m) and aggregates."""
    by_map: Dict[int, List[Dict]] = {}
    for r in rows:
        by_map.setdefault(r["map_id"], []).append(r)

    strategy_rows: List[Dict] = []
    metric_rows: List[Dict] = []
    k = len(STRATEGY_NAMES)
    h_mat = np.eye(k) - np.ones((k, k)) / k

    for mid in sorted(by_map):
        mr = sorted(by_map[mid], key=lambda r: r["event_seed"])
        y = np.array([[r[s] for s in STRATEGY_NAMES] for r in mr], dtype=float)
        mu = y.mean(axis=0)
        cov = np.cov(y, rowvar=False, ddof=1)
        v_s = float((mu @ h_mat @ mu) / k - np.trace(h_mat @ cov) / (k * n_events))
        v_u = float(y.var(axis=0, ddof=1).mean())
        denom = v_s + v_u
        eta = v_s / denom if denom > 0 else float("nan")

        for j, s in enumerate(STRATEGY_NAMES):
            col = y[:, j]
            strategy_rows.append({
                "map_id": mid,
                "map_seed": mr[0]["map_seed"],
                "strategy": s,
                "mean": round(float(col.mean()), 4),
                "sd": round(float(col.std(ddof=1)), 4),
                "fail_rate": round(float(np.mean(col == 0)), 4),
                "n": len(col),
                "map_quality": mr[0]["map_quality"],
                "tier": mr[0]["tier"],
            })

        metric_rows.append({
            "map_id": mid,
            "map_seed": mr[0]["map_seed"],
            "map_quality": mr[0]["map_quality"],
            "q_se": mr[0]["q_se"],
            "V_S": round(v_s, 4),
            "V_U": round(v_u, 4),
            "eta_S": round(eta, 4) if not math.isnan(eta) else "",
            "max_mean_gap": round(float(mu.max() - mu.min()), 4),
            "tier": mr[0]["tier"],
        })
    return strategy_rows, metric_rows


def _regressions(y: np.ndarray, q: np.ndarray) -> Dict:
    out = {}
    for j, s in enumerate(STRATEGY_NAMES):
        yj = y[:, :, j].mean(axis=1)
        res = stats.linregress(q, yj)
        out[s] = {
            "intercept": round(float(res.intercept), 4),
            "slope": round(float(res.slope), 4),
            "r": round(float(res.rvalue), 4),
            "r2": round(float(res.rvalue ** 2), 4),
            "p_value": float(res.pvalue),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--maps", type=int, default=150)
    parser.add_argument("--events", type=int, default=20)
    parser.add_argument("--q-seeds", type=int, default=20)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--offset", type=int, default=1000)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--out-dir", type=str, default="")
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    out_dir = (
        os.path.abspath(args.out_dir)
        if args.out_dir
        else os.path.dirname(os.path.abspath(__file__))
    )
    os.makedirs(out_dir, exist_ok=True)
    total_runs = args.maps * args.events * len(STRATEGY_NAMES)
    print(
        f"design: {args.maps} maps x {args.events} events x "
        f"{len(STRATEGY_NAMES)} strategies = {total_runs} policy runs; "
        f"Oracle: {args.maps * args.events} eval + "
        f"{args.maps * args.q_seeds} top-{args.top_k} Q; "
        f"{args.workers} worker processes",
        flush=True,
    )

    tasks = [
        (i, args.offset + i, args.events, args.q_seeds, args.top_k)
        for i in range(args.maps)
    ]
    t0 = time.time()
    rows: List[Dict] = []
    map_info: Dict[int, Dict] = {}
    violations = 0

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers, maxtasksperchild=1) as pool:
        for done, info in enumerate(pool.imap_unordered(_run_one_map, tasks, chunksize=1), 1):
            map_info[info["map_id"]] = info
            rows.extend(info["rows"])
            violations += info["violations"]
            if done % 10 == 0 or done == args.maps:
                elapsed = time.time() - t0
                eta = elapsed / done * (args.maps - done)
                print(
                    f"[{done}/{args.maps}] maps, elapsed {elapsed:.0f}s, "
                    f"eta {eta:.0f}s",
                    flush=True,
                )

    for mid, info in map_info.items():
        for r in info["rows"]:
            r["map_quality"] = round(info["q_mean"], 4)
            r["map_quality_q1"] = round(info["q1_mean"], 4)
            r["q_se"] = round(info["q_se"], 4)
            # Event luck stays defined against the best-route map baseline,
            # so a top-k map-quality definition does not shift it.
            r["event_luck"] = round(r["oracle"] - info["q1_mean"], 4)

    assign_tiers(rows)
    if violations:
        print(f"WARNING: {violations} instances above Oracle-C", flush=True)
    else:
        print("Oracle-C upper-bound check: no violations.", flush=True)

    tier_of = {r["map_id"]: r["tier"] for r in rows}
    tier_map_counts = {
        tier: sum(1 for mid in map_info if tier_of[mid] == tier)
        for tier in ("阴间图", "普通图", "天胡图")
    }

    # Instance-level table.
    fieldnames = ["map_id", "map_seed", "event_seed", "oracle"]
    fieldnames += STRATEGY_NAMES
    fieldnames += [f"success_{s}" for s in STRATEGY_NAMES]
    fieldnames += [
        "map_quality", "map_quality_q1", "q_se", "event_luck", "tier",
        "oracle_violation",
    ]
    csv_path = os.path.join(out_dir, "results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {csv_path} ({len(rows)} rows)", flush=True)

    # Map-level quality table.
    q_csv = os.path.join(out_dir, "map_quality.csv")
    with open(q_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([
            "map_id", "map_seed", "top_k", "Q_mean", "Q1_mean", "Q_sd",
            "Q_se", "n_oracle", "tier",
        ])
        for mid in sorted(map_info):
            info = map_info[mid]
            w.writerow([
                mid, info["map_seed"], info["top_k"], round(info["q_mean"], 4),
                round(info["q1_mean"], 4), round(info["q_sd"], 4),
                round(info["q_se"], 4), info["n_q"], tier_of[mid],
            ])
    print(f"Saved {q_csv}", flush=True)

    # Per-map strategy aggregates and per-map strategy-importance metrics.
    strategy_rows, metric_rows = _per_map_metrics(rows, args.events)
    sp_csv = os.path.join(out_dir, "per_map_strategy.csv")
    with open(sp_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(strategy_rows[0].keys()))
        w.writeheader()
        w.writerows(strategy_rows)
    pm_csv = os.path.join(out_dir, "per_map_metrics.csv")
    with open(pm_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(metric_rows[0].keys()))
        w.writeheader()
        w.writerows(metric_rows)
    print(f"Saved {sp_csv}, {pm_csv}", flush=True)

    map_ids, y = _collect_matrix(rows, args.events)
    q_vec = np.array([map_info[mid]["q_mean"] for mid in map_ids], dtype=float)
    q1_vec = np.array([map_info[mid]["q1_mean"] for mid in map_ids], dtype=float)
    q_se_vec = np.array([map_info[mid]["q_se"] for mid in map_ids], dtype=float)

    quality_label = (
        f"Oracle top-{args.top_k} 路线均值"
        if args.top_k > 1
        else "Oracle-C 均值"
    )
    summary = analyze_and_plot(
        rows, n_event_seeds=args.events, out_dir=out_dir,
        quality_label=quality_label,
    )
    summary["design"] = {
        "n_maps": args.maps,
        "n_events": args.events,
        "n_q_seeds": args.q_seeds,
        "top_k": args.top_k,
        "n_strategies": len(STRATEGY_NAMES),
        "strategies": STRATEGY_NAMES,
        "policy_runs": total_runs,
        "oracle_eval_solves": args.maps * args.events,
        "oracle_q_solves": args.maps * args.q_seeds,
        "map_seed_offset": args.offset,
        "workers": args.workers,
        "elapsed_sec": round(time.time() - t0, 1),
        "q_independent_of_eval_seeds": True,
        "event_luck_basis": "best-route Oracle mean Q1, independent of top-k Q",
        "tier_rule": "threshold grouping at q25/q75 of map-level Q; Q ties can make groups unequal",
        "tier_map_counts": tier_map_counts,
    }
    summary["map_quality"]["measurement"] = {
        "top_k": args.top_k,
        "q_mean": round(float(q_vec.mean()), 4),
        "q1_mean": round(float(q1_vec.mean()), 4),
        "q_minus_q1_mean": round(float((q_vec - q1_vec).mean()), 4),
        "q_equals_q1_maps": int(np.sum(np.isclose(q_vec, q1_vec))),
        "q_se_mean": round(float(q_se_vec.mean()), 4),
        "q_se_max": round(float(q_se_vec.max()), 4),
        "n_q_seeds": args.q_seeds,
    }
    summary["variance_components"] = _variance_components(y, args.events)
    summary["regression_on_map_quality"] = _regressions(y, q_vec)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"Saved summary.json", flush=True)


if __name__ == "__main__":
    main()
