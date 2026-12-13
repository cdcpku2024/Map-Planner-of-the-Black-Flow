"""Estimate h(x) = E[eta_S(M) | Q(M)=x] for the 5- and 4-strategy pools.

Reads the independent Oracle Q table and the per-map variance metrics, splits
maps into equal-count Q bins, reports bin means with map-cluster bootstrap
intervals, and compares constant, linear, quadratic, and local-linear fits.
"""

import argparse
import csv
import json
import math
import os
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "PingFang SC", "Arial Unicode MS",
    "Noto Sans CJK SC", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

POOLS = [
    ("5pool", "5 策略池（含固定路线）", "sim_v2_one_layer/per_map_metrics.csv"),
    ("4pool", "4 策略池（仅自适应策略）", "section3_2_outputs/per_map_metrics_pool4.csv"),
]
BIN_COLORS = "#222222"


def read_csv(path: str) -> List[Dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_pool(q_path: str, metrics_path: str) -> Dict:
    q_rows = read_csv(q_path)
    metrics = {int(r["map_id"]): r for r in read_csv(metrics_path)}
    q = {int(r["map_id"]): float(r["Q"]) for r in q_rows}
    missing = sorted(set(q) - set(metrics))
    extra = sorted(set(metrics) - set(q))
    if missing or extra:
        raise ValueError(
            f"map_id mismatch for {metrics_path}: missing={missing[:5]}, extra={extra[:5]}"
        )

    map_ids = np.array(sorted(q), dtype=int)
    Q = np.array([q[m] for m in map_ids], dtype=float)
    eta = np.array([float(metrics[m]["eta_S"]) for m in map_ids], dtype=float)
    q_se = np.array([float(metrics[m]["q_se"]) for m in map_ids], dtype=float)
    return {"map_ids": map_ids, "Q": Q, "eta": eta, "q_se": q_se}


def equal_count_groups(Q: np.ndarray, n_bins: int) -> List[np.ndarray]:
    return np.array_split(np.argsort(Q, kind="mergesort"), n_bins)


def t_interval(values: np.ndarray) -> Tuple[float, float]:
    mean = float(np.mean(values))
    if len(values) < 2:
        return mean, 0.0
    half = float(
        stats.t.ppf(0.975, len(values) - 1)
        * np.std(values, ddof=1)
        / math.sqrt(len(values))
    )
    return mean, half


def fit_ols(X: np.ndarray, y: np.ndarray) -> Dict:
    n, p = X.shape
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    sse = float(resid @ resid)
    sst = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - sse / sst if sst > 0 else 0.0
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - p) if n > p else r2
    s2 = sse / (n - p)
    cov = s2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    t_stat = beta / se
    p_value = 2.0 * stats.t.sf(np.abs(t_stat), n - p)

    hat = X @ np.linalg.solve(X.T @ X, X.T)
    lev = np.diag(hat)
    loo_resid = resid / (1.0 - lev)
    loocv_rmse = float(np.sqrt(np.mean(loo_resid**2)))

    return {
        "n_params": p,
        "beta": beta,
        "se": se,
        "p_value": p_value,
        "r2": r2,
        "adj_r2": adj_r2,
        "resid_sd": math.sqrt(s2),
        "aic": n * math.log(sse / n) + 2 * p,
        "bic": n * math.log(sse / n) + p * math.log(n),
        "loocv_rmse": loocv_rmse,
    }


def local_linear_loocv(x: np.ndarray, y: np.ndarray, bandwidth: float) -> float:
    n = len(x)
    pred = np.empty(n)
    for i in range(n):
        mask = np.arange(n) != i
        d = x[mask] - x[i]
        w = np.exp(-0.5 * (d / bandwidth) ** 2)
        X = np.column_stack([np.ones(mask.sum()), d])
        A = X.T @ (w[:, None] * X)
        try:
            beta = np.linalg.solve(A, X.T @ (w * y[mask]))
        except np.linalg.LinAlgError:
            return float("inf")
        pred[i] = beta[0]
    return float(np.sqrt(np.mean((y - pred) ** 2)))


def local_linear_fit(
    x: np.ndarray, y: np.ndarray, bandwidth: float, grid: np.ndarray
) -> np.ndarray:
    out = np.empty(len(grid))
    for j, x0 in enumerate(grid):
        d = x - x0
        w = np.exp(-0.5 * (d / bandwidth) ** 2)
        X = np.column_stack([np.ones(len(x)), d])
        A = X.T @ (w[:, None] * X)
        beta = np.linalg.solve(A, X.T @ (w * y))
        out[j] = beta[0]
    return out


def bootstrap_coefficients(
    Q: np.ndarray, eta: np.ndarray, n_draws: int, seed: int
) -> Dict:
    x = Q - Q.mean()
    Xlin = np.column_stack([np.ones(len(x)), x])
    Xquad = np.column_stack([np.ones(len(x)), x, x**2])
    rng = np.random.default_rng(seed)

    lin_boot = np.empty((n_draws, 2))
    quad_boot = np.empty((n_draws, 3))
    turn = []
    for b in range(n_draws):
        idx = rng.integers(0, len(eta), len(eta))
        lin_boot[b] = np.linalg.lstsq(Xlin[idx], eta[idx], rcond=None)[0]
        quad_boot[b] = np.linalg.lstsq(Xquad[idx], eta[idx], rcond=None)[0]
        if quad_boot[b, 2] < 0:
            turn.append(Q.mean() - quad_boot[b, 1] / (2 * quad_boot[b, 2]))

    return {
        "lin_boot": lin_boot,
        "quad_boot": quad_boot,
        "lin_ci": np.percentile(lin_boot, [2.5, 97.5], axis=0),
        "quad_ci": np.percentile(quad_boot, [2.5, 97.5], axis=0),
        "turn": np.array(turn),
        "share_concave": float(np.mean(quad_boot[:, 2] < 0)),
    }


def bootstrap_bin_means(
    eta: np.ndarray, groups: List[np.ndarray], n_draws: int, seed: int
) -> np.ndarray:
    n = len(eta)
    masks = []
    for idx in groups:
        mask = np.zeros(n, dtype=bool)
        mask[idx] = True
        masks.append(mask)

    boot = np.full((n_draws, len(groups)), np.nan)
    rng = np.random.default_rng(seed)
    for b in range(n_draws):
        idx = rng.integers(0, n, n)
        for j, mask in enumerate(masks):
            vals = eta[idx][mask[idx]]
            if len(vals):
                boot[b, j] = float(np.mean(vals))
    return boot


def assess_hypotheses(
    lin_slope_ci: Tuple[float, float],
    quad_b2_ci: Tuple[float, float],
    turn_ci: Tuple[float, float],
    turn_frac: float,
    loocv_linear: float,
    loocv_quadratic: float,
    loocv_local: float,
    p_linear: float,
    p_quadratic_F: float,
) -> Dict:
    slope_lo, slope_hi = lin_slope_ci
    b2_lo, b2_hi = quad_b2_ci
    decreasing = slope_hi < 0
    increasing = slope_lo > 0
    inverted_u = (
        b2_hi < 0
        and turn_frac >= 0.95
        and loocv_quadratic < loocv_linear
        and loocv_local < loocv_quadratic
    )
    p_values = np.array([p_linear, p_linear, p_quadratic_F], dtype=float)
    order = np.argsort(p_values)
    holm = np.empty(3)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (3 - rank) * p_values[i])
        holm[i] = min(1.0, running)
    return {
        "A_monotone_decreasing": {
            "supported": bool(decreasing),
            "p_linear": round(float(p_linear), 4),
            "slope_ci95": [round(float(slope_lo), 4), round(float(slope_hi), 4)],
        },
        "B_monotone_increasing": {
            "supported": bool(increasing),
            "p_linear": round(float(p_linear), 4),
            "slope_ci95": [round(float(slope_lo), 4), round(float(slope_hi), 4)],
        },
        "C_inverted_u": {
            "supported": bool(inverted_u and holm[2] < 0.05),
            "supported_unadjusted": bool(inverted_u),
            "strength": "weak" if inverted_u else "none",
            "quadratic_b2_ci95": [round(float(b2_lo), 4), round(float(b2_hi), 4)],
            "quadratic_F_p": round(float(p_quadratic_F), 4),
            "holm_adjusted_p": round(float(holm[2]), 4),
            "turning_point_ci95": [round(float(turn_ci[0]), 4), round(float(turn_ci[1]), 4)],
            "turn_in_range_share": round(float(turn_frac), 4),
            "loocv_rmse": {
                "linear": round(float(loocv_linear), 4),
                "quadratic": round(float(loocv_quadratic), 4),
                "local_linear": round(float(loocv_local), 4),
            },
        },
    }


def analyze_pool(
    name: str, label: str, data: Dict, n_bins: int, n_draws: int, seed: int
) -> Dict:
    Q, eta, q_se = data["Q"], data["eta"], data["q_se"]
    n = len(Q)
    x = Q - Q.mean()
    groups = equal_count_groups(Q, n_bins)

    boot_bins = bootstrap_bin_means(eta, groups, n_draws, seed + 1)
    boot_coef = bootstrap_coefficients(Q, eta, n_draws, seed + 2)

    Xconst = np.ones((n, 1))
    Xlin = np.column_stack([np.ones(n), x])
    Xquad = np.column_stack([np.ones(n), x, x**2])
    fits = {
        "constant": fit_ols(Xconst, eta),
        "linear": fit_ols(Xlin, eta),
        "quadratic": fit_ols(Xquad, eta),
    }

    bandwidths = np.round(np.arange(0.3, 2.01, 0.1), 2)
    local_scores = np.array([local_linear_loocv(Q, eta, b) for b in bandwidths])
    best_j = int(np.argmin(local_scores))
    bandwidth = float(bandwidths[best_j])
    local_loocv = float(local_scores[best_j])

    q_grid = np.linspace(Q.min(), Q.max(), 300)
    linear_curve = fits["linear"]["beta"][0] + fits["linear"]["beta"][1] * (q_grid - Q.mean())
    quad_curve = (
        fits["quadratic"]["beta"][0]
        + fits["quadratic"]["beta"][1] * (q_grid - Q.mean())
        + fits["quadratic"]["beta"][2] * (q_grid - Q.mean()) ** 2
    )
    local_curve = local_linear_fit(Q, eta, bandwidth, q_grid)

    bin_rows = []
    for j, idx in enumerate(groups):
        vals = eta[idx]
        qv = Q[idx]
        mean, half = t_interval(vals)
        bin_rows.append({
            "pool": name,
            "bin": j,
            "q_mean": round(float(qv.mean()), 4),
            "q_min": round(float(qv.min()), 4),
            "q_max": round(float(qv.max()), 4),
            "n_maps": int(len(idx)),
            "eta_mean": round(mean, 4),
            "eta_sd": round(float(np.std(vals, ddof=1)), 4),
            "eta_se": round(float(np.std(vals, ddof=1) / math.sqrt(len(vals))), 4),
            "ci95_t_lo": round(mean - half, 4),
            "ci95_t_hi": round(mean + half, 4),
            "ci95_boot_lo": round(float(np.nanpercentile(boot_bins[:, j], 2.5)), 4),
            "ci95_boot_hi": round(float(np.nanpercentile(boot_bins[:, j], 97.5)), 4),
            "eta_clip_mean": round(float(np.clip(vals, 0, 1).mean()), 4),
            "linear_fit": round(float(fits["linear"]["beta"][0] + fits["linear"]["beta"][1] * (qv.mean() - Q.mean())), 4),
            "quad_fit": round(float(
                fits["quadratic"]["beta"][0]
                + fits["quadratic"]["beta"][1] * (qv.mean() - Q.mean())
                + fits["quadratic"]["beta"][2] * (qv.mean() - Q.mean()) ** 2
            ), 4),
            "local_fit": round(float(local_linear_fit(Q, eta, bandwidth, np.array([qv.mean()]))[0]), 4),
        })

    quad_beta = fits["quadratic"]["beta"]
    turn_est = Q.mean() - quad_beta[1] / (2 * quad_beta[2])
    turn = boot_coef["turn"]
    turn_ci = np.percentile(turn, [2.5, 97.5]) if len(turn) else [float("nan"), float("nan")]
    turn_frac = float(np.mean((turn >= Q.min()) & (turn <= Q.max()))) if len(turn) else 0.0

    model_rows = []
    for model_name in ("constant", "linear", "quadratic"):
        fit = fits[model_name]
        model_rows.append({
            "pool": name,
            "model": model_name,
            "n_params": fit["n_params"],
            "r2": round(fit["r2"], 4),
            "adj_r2": round(fit["adj_r2"], 4),
            "resid_sd": round(fit["resid_sd"], 4),
            "rmse": round(math.sqrt(fit["resid_sd"] ** 2 * (n - fit["n_params"]) / n), 4),
            "aic": round(fit["aic"], 3),
            "bic": round(fit["bic"], 3),
            "loocv_rmse": round(fit["loocv_rmse"], 4),
            "bandwidth": "",
        })
    model_rows.append({
        "pool": name,
        "model": "local_linear",
        "n_params": "",
        "r2": "",
        "adj_r2": "",
        "resid_sd": "",
        "rmse": "",
        "aic": "",
        "bic": "",
        "loocv_rmse": round(local_loocv, 4),
        "bandwidth": bandwidth,
    })

    coeff_rows = []
    for model_name in ("linear", "quadratic"):
        fit = fits[model_name]
        boot_ci = boot_coef["lin_ci"] if model_name == "linear" else boot_coef["quad_ci"]
        terms = ["intercept", "Q_centered"]
        if model_name == "quadratic":
            terms.append("Q_centered^2")
        for j, term in enumerate(terms):
            coeff_rows.append({
                "pool": name,
                "model": model_name,
                "term": term,
                "estimate": round(float(fit["beta"][j]), 4),
                "se": round(float(fit["se"][j]), 4),
                "p_value": float(fit["p_value"][j]),
                "boot_ci_lo": round(float(boot_ci[0, j]), 4),
                "boot_ci_hi": round(float(boot_ci[1, j]), 4),
            })

    reliability = float((Q.var(ddof=1) - np.mean(q_se**2)) / Q.var(ddof=1))
    sse_linear = float(np.sum((eta - Xlin @ fits["linear"]["beta"]) ** 2))
    sse_quadratic = float(np.sum((eta - Xquad @ fits["quadratic"]["beta"]) ** 2))
    f_quadratic = (sse_linear - sse_quadratic) / (sse_quadratic / (n - 3))
    p_quadratic_F = float(stats.f.sf(f_quadratic, 1, n - 3))
    hypotheses = assess_hypotheses(
        (boot_coef["lin_ci"][0, 1], boot_coef["lin_ci"][1, 1]),
        (boot_coef["quad_ci"][0, 2], boot_coef["quad_ci"][1, 2]),
        (turn_ci[0], turn_ci[1]),
        turn_frac,
        fits["linear"]["loocv_rmse"],
        fits["quadratic"]["loocv_rmse"],
        local_loocv,
        float(fits["linear"]["p_value"][1]),
        p_quadratic_F,
    )

    bin_data = {
        "bins": bin_rows,
        "q_grid": q_grid,
        "linear_curve": linear_curve,
        "quad_curve": quad_curve,
        "local_curve": local_curve,
    }
    summary = {
        "label": label,
        "n_maps": n,
        "q_mean": round(float(Q.mean()), 4),
        "q_sd": round(float(Q.std(ddof=1)), 4),
        "q_min": round(float(Q.min()), 4),
        "q_max": round(float(Q.max()), 4),
        "eta_mean": round(float(eta.mean()), 4),
        "eta_sd": round(float(eta.std(ddof=1)), 4),
        "eta_min": round(float(eta.min()), 4),
        "eta_max": round(float(eta.max()), 4),
        "negative_eta_maps": int(np.sum(eta < 0)),
        "q_reliability": round(reliability, 4),
        "n_bins": n_bins,
        "bootstrap_draws": n_draws,
        "models": {row["model"]: row for row in model_rows},
        "quadratic_turning_point": {
            "estimate": round(float(turn_est), 4),
            "boot_ci95": [round(float(turn_ci[0]), 4), round(float(turn_ci[1]), 4)],
            "turn_in_range_share": round(turn_frac, 4),
            "share_concave_bootstrap": round(boot_coef["share_concave"], 4),
        },
        "hypotheses": hypotheses,
    }
    return {"summary": summary, "bin_data": bin_data, "bin_rows": bin_rows,
            "model_rows": model_rows, "coeff_rows": coeff_rows}


def write_csv(path: str, rows: List[Dict]) -> None:
    if not rows:
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_curves(results: Dict, out_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=160)
    for ax, name in zip(axes, ("5pool", "4pool")):
        res = results[name]
        summary = res["summary"]
        bin_rows = res["bin_rows"]
        data = res["bin_data"]
        Q = data["Q"] if "Q" in data else None
        if Q is not None:
            ax.scatter(Q, data["eta"], s=12, color="#999999", alpha=0.30, linewidths=0)
        q = np.array([r["q_mean"] for r in bin_rows])
        y = np.array([r["eta_mean"] for r in bin_rows])
        lo = np.array([r["ci95_boot_lo"] for r in bin_rows])
        hi = np.array([r["ci95_boot_hi"] for r in bin_rows])
        ax.errorbar(q, y, yerr=[y - lo, hi - y], fmt="o", ms=4.0, lw=1.3,
                    capsize=2.8, color=BIN_COLORS, label="7 等频分箱 h(x)")
        ax.plot(data["q_grid"], data["linear_curve"], "--", lw=1.8,
                color="#1f77b4",
                label=f"线性（LOOCV {summary['models']['linear']['loocv_rmse']:.3f}）")
        ax.plot(data["q_grid"], data["quad_curve"], "-", lw=2.1,
                color="#d62728",
                label=f"二次（LOOCV {summary['models']['quadratic']['loocv_rmse']:.3f}）")
        ax.set_xlabel("地图质量 Q(M)（独立 Oracle 样本均值）", fontsize=10.5)
        ax.set_ylabel(r"策略重要性 $\eta_S$", fontsize=10.5)
        ax.set_title(summary["label"], fontsize=11.5)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, framealpha=0.9, loc="lower left")
    fig.suptitle(r"条件策略重要性曲线 $h(x)=\mathbb{E}[\eta_S(M)\mid Q(M)=x]$",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quality-dir", default="quality_analysis")
    parser.add_argument("--out-dir", default="section3_2_outputs")
    parser.add_argument("--bins", type=int, default=7)
    parser.add_argument("--bootstrap", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()

    q_path = os.path.join(args.quality_dir, "q_table.csv")
    os.makedirs(args.out_dir, exist_ok=True)

    results = {}
    bin_rows_all, model_rows_all, coeff_rows_all = [], [], []
    for name, label, metrics_path in POOLS:
        data = load_pool(q_path, metrics_path)
        res = analyze_pool(name, label, data, args.bins, args.bootstrap, args.seed)
        res["bin_data"]["Q"] = data["Q"]
        res["bin_data"]["eta"] = data["eta"]
        results[name] = res
        bin_rows_all.extend(res["bin_rows"])
        model_rows_all.extend(res["model_rows"])
        coeff_rows_all.extend(res["coeff_rows"])

    write_csv(os.path.join(args.out_dir, "h_curve_bins.csv"), bin_rows_all)
    write_csv(os.path.join(args.out_dir, "h_model_comparison.csv"), model_rows_all)
    write_csv(os.path.join(args.out_dir, "h_model_coefficients.csv"), coeff_rows_all)

    summary = {
        "q_source": "quality_analysis/q_table.csv (independent Oracle samples)",
        "n_bins": args.bins,
        "bootstrap_draws": args.bootstrap,
        "seed": args.seed,
        "pools": {name: results[name]["summary"] for name in results},
    }
    with open(os.path.join(args.out_dir, "h_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    plot_curves(results, os.path.join(args.out_dir, "fig_h_curve_5v4.png"))
    print("wrote h_curve_bins.csv, h_model_comparison.csv, "
          "h_model_coefficients.csv, h_summary.json, fig_h_curve_5v4.png")


if __name__ == "__main__":
    main()
