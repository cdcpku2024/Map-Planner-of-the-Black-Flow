"""Audit every headline number in section_3_1.md against the committed outputs.

Works both in B's local b_work tree and in the repository layout:
    b_work:            python section_3_merge/audit_section_3_1.py
    repository root:   python quality_analysis/audit_section_3_1.py

Exit code 0 iff all checks pass. Writes number_audit.md next to this script.
Q1 sensitivity checks are skipped when the local-only quality_out_v2_q1 run is absent.
"""

import csv
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
OUT = HERE if os.path.exists(os.path.join(HERE, "q_table.csv")) else os.path.join(BASE, "quality_out_v2")
SIM = next((p for p in (os.path.join(BASE, "repo_latest", "sim_v2_one_layer"),
                        os.path.join(BASE, "sim_v2_one_layer"))
            if os.path.exists(os.path.join(p, "map_quality.csv"))), None)
NOTES = []
if SIM is None:
    raise SystemExit("cannot locate sim_v2_one_layer (map_quality.csv)")


def read_csv(path):
    return list(csv.DictReader(io.open(path, encoding="utf-8-sig")))


def close(actual, expected, tol):
    if isinstance(expected, str) or isinstance(actual, str):
        return str(actual) == str(expected)
    return abs(float(actual) - float(expected)) <= tol


def main():
    checks = []

    def check(label, actual, expected, tol, source):
        ok = close(actual, expected, tol)
        checks.append((label, expected, actual, source, ok))

    q = json.load(io.open(os.path.join(OUT, "quality_summary.json"), encoding="utf-8"))
    qual = q["quality"]
    check("地图数 N", q["meta"]["maps"], 150, 0, "quality_summary.json")
    check("Q3 均值", qual["mean"], 10.8598, 5e-4, "quality_summary.json")
    check("Q3 标准差", qual["sd"], 1.0648, 5e-4, "quality_summary.json")
    check("Q3 最小值", qual["min"], 7.55, 5e-4, "quality_summary.json")
    check("Q3 最大值", qual["max"], 13.60, 5e-4, "quality_summary.json")
    check("q_se 均值", qual["q_se_mean"], 0.154, 5e-4, "quality_summary.json")
    check("可靠性", qual["reliability"], 0.9764, 5e-4, "quality_summary.json")
    check("与样本内 Oracle 相关", qual["corr_with_in_sample_oracle"], 0.9754, 5e-4,
          "quality_summary.json")

    mq = read_csv(os.path.join(SIM, "map_quality.csv"))
    q3 = np.array([float(r["Q_mean"]) for r in mq])
    q1 = np.array([float(r["Q1_mean"]) for r in mq])
    check("Q3 与 Q1 完全相同的图数", int((q3 == q1).sum()), 83, 0, "map_quality.csv")
    check("Q3−Q1 平均差", float((q3 - q1).mean()), -0.0336, 5e-4, "map_quality.csv")

    qs_path = next((p for p in (os.path.join(OUT, "q_stability.json"),
                                os.path.join(HERE, "q_stability.json"))
                    if os.path.exists(p)), None)
    if qs_path:
        qs = json.load(io.open(qs_path, encoding="utf-8"))
        check("Q 稳定性整体同档率", qs["overall_same_bin"], 0.7714, 5e-4, "q_stability.json")
        check("Q 稳定性极阴间保持率", qs["stay_low_bin"], 0.898, 5e-4, "q_stability.json")
        check("Q 稳定性极阴间区间下界", qs["stay_low_ci95"][0], 0.8182, 5e-4,
              "q_stability.json")
        check("Q 稳定性极阴间区间上界", qs["stay_low_ci95"][1], 0.9545, 5e-4,
              "q_stability.json")
        check("Q 稳定性极天胡保持率", qs["stay_high_bin"], 0.9422, 5e-4, "q_stability.json")
        check("Q 稳定性极天胡区间下界", qs["stay_high_ci95"][0], 0.8571, 5e-4,
              "q_stability.json")
        check("Q 稳定性极天胡区间上界", qs["stay_high_ci95"][1], 1.0, 0, "q_stability.json")
        check("Q 稳定性平均档位漂移", qs["mean_abs_bin_shift"], 0.2339, 5e-4,
              "q_stability.json")
        check("Q 稳定性跨两档比例", qs["share_shift_ge2"], 0.0052, 5e-4, "q_stability.json")
        check("Q 稳定性随机基线", qs["random_baseline_same_bin"], 0.1429, 5e-4,
              "q_stability.json")
    else:
        NOTES.append("未找到 q_stability.json，跳过 10 项 Q 分档稳定性检查")

    qsr_path = next((p for p in (os.path.join(OUT, "q_stability_raw.json"),
                                 os.path.join(HERE, "q_stability_raw.json"))
                     if os.path.exists(p)), None)
    if qsr_path:
        qsr = json.load(io.open(qsr_path, encoding="utf-8"))
        check("Q 稳定性非参数同档率", qsr["overall_same_bin"], 0.7791, 5e-4,
              "q_stability_raw.json")
        check("Q 稳定性非参数极阴间", qsr["stay_low_bin"], 0.8988, 5e-4,
              "q_stability_raw.json")
        check("Q 稳定性非参数极天胡", qsr["stay_high_bin"], 0.9466, 5e-4,
              "q_stability_raw.json")
    else:
        NOTES.append("未找到 q_stability_raw.json，跳过 3 项非参数复核检查")

    cm = read_csv(os.path.join(OUT, "conditional_means.csv"))
    bins = sorted({int(r["n_maps"]) for r in cm})
    check("每档地图数下限", min(bins), 21, 0, "conditional_means.csv")
    check("每档地图数上限", max(bins), 22, 0, "conditional_means.csv")
    games = sorted({int(r["n_games"]) for r in cm})
    check("每策略每档局数下限", min(games), 420, 0, "conditional_means.csv")
    check("每策略每档局数上限", max(games), 440, 0, "conditional_means.csv")

    def bin_mean(strategy, b):
        r = next(r for r in cm if r["strategy"] == strategy and int(r["bin"]) == b)
        return float(r["mean"])

    extremes = {
        "oracle": (9.2930, 12.6190, 3.3260),
        "ce_aggressive": (7.1840, 9.2640, 2.0800),
        "greedy": (6.1750, 8.9190, 2.7440),
        "ce_balanced": (6.5410, 8.8360, 2.2950),
        "ce_conservative": (6.0230, 8.1500, 2.1270),
        "fixed": (4.4450, 5.8980, 1.4530),
    }
    for s, (lo, hi, diff) in extremes.items():
        check(f"{s} 极阴间", bin_mean(s, 0), lo, 5e-3, "conditional_means.csv")
        check(f"{s} 极天胡", bin_mean(s, 6), hi, 5e-3, "conditional_means.csv")
        check(f"{s} 两端差", bin_mean(s, 6) - bin_mean(s, 0), diff, 5e-4,
              "conditional_means.csv")
    check("第 2 档 CE-均衡", bin_mean("ce_balanced", 1), 7.634, 5e-3, "conditional_means.csv")
    check("第 2 档 CE-激进", bin_mean("ce_aggressive", 1), 7.311, 5e-3, "conditional_means.csv")

    rv = read_csv(os.path.join(OUT, "reversal_tests.csv"))
    check("反转检验对数", len(rv), 10, 0, "reversal_tests.csv")
    check("符号翻转对数", sum(1 for r in rv if r["sign_flip"] == "True"), 0, 0,
          "reversal_tests.csv")
    holm_min = min(float(r["p_slope_holm"]) for r in rv)
    check("Holm 最小 p", holm_min, 0.23338, 5e-5, "reversal_tests.csv")

    def pair(a, b):
        return next(r for r in rv if r["strategy_a"] == a and r["strategy_b"] == b)

    for a, b, slope, p in [
        ("ce_conservative", "fixed", 0.3990, 0.02334),
        ("ce_aggressive", "fixed", 0.3926, 0.03691),
        ("fixed", "greedy", -0.4226, 0.03398),
    ]:
        r = pair(a, b)
        check(f"{a}−{b} 斜率", float(r["slope_per_luck"]), slope, 5e-4, "reversal_tests.csv")
        check(f"{a}−{b} 原始 p", float(r["p_slope"]), p, 5e-5, "reversal_tests.csv")

    adaptive = {"ce_conservative", "ce_balanced", "ce_aggressive", "greedy"}
    sel = [r for r in rv if r["strategy_a"] in adaptive and r["strategy_b"] in adaptive]
    check("非固定 6 对最大 |斜率|", max(abs(float(r["slope_per_luck"])) for r in sel), 0.0683,
          5e-4, "reversal_tests.csv")
    check("非固定 6 对最小原始 p", min(float(r["p_slope"]) for r in sel), 0.6443, 5e-4,
          "reversal_tests.csv")
    rc = pair("ce_conservative", "fixed")
    check("CE-稳健−固定 低档差", float(rc["d_low_quartile"]), 1.45, 5e-4, "reversal_tests.csv")
    check("CE-稳健−固定 高档差", float(rc["d_high_quartile"]), 2.9487, 5e-4,
          "reversal_tests.csv")

    sm = json.load(io.open(os.path.join(SIM, "summary.json"),
                           encoding="utf-8"))["regression_on_map_quality"]
    check("fixed 单策略斜率", sm["fixed"]["slope"], 0.2858, 5e-3, "summary.json")
    check("fixed 相关系数 r", sm["fixed"]["r"], 0.1378, 5e-3, "summary.json")
    check("fixed 斜率 p", sm["fixed"]["p_value"], 0.0925, 5e-3, "summary.json")
    ce_slopes = [sm[s]["slope"] for s in ("ce_conservative", "ce_balanced", "ce_aggressive")]
    check("CE 斜率下限", min(ce_slopes), 0.6401, 5e-4, "summary.json")
    check("CE 斜率上限", max(ce_slopes), 0.6848, 5e-4, "summary.json")
    check("贪心斜率", sm["greedy"]["slope"], 0.7084, 5e-3, "summary.json")

    q1_path = os.path.join(BASE, "quality_out_v2_q1", "reversal_tests.csv")
    if os.path.exists(q1_path):
        q1rv = read_csv(q1_path)

        def q1pair(a, b):
            return next(r for r in q1rv if r["strategy_a"] == a and r["strategy_b"] == b)

        for a, b, slope in [
            ("ce_conservative", "fixed", 0.3911),
            ("ce_aggressive", "fixed", 0.3778),
            ("fixed", "greedy", -0.3972),
        ]:
            check(f"Q1 {a}−{b} 斜率", float(q1pair(a, b)["slope_per_luck"]), slope, 5e-4,
                  "quality_out_v2_q1/reversal_tests.csv")
    else:
        NOTES.append("未找到 quality_out_v2_q1，跳过 3 项 Q1 口径稳健性检查")

    p4_path = os.path.join(BASE, "quality_out_v2_pool4", "reversal_tests.csv")
    if not os.path.exists(p4_path):
        p4_path = os.path.join(OUT, "reversal_tests_pool4.csv")
    p4 = read_csv(p4_path)
    expected_p4 = [0.0448, 0.0065, -0.0236, -0.0383, -0.0683, -0.0301]
    actual_p4 = sorted(float(r["slope_per_luck"]) for r in p4)
    check("4 池对数", len(p4), 6, 0, "quality_out_v2_pool4/reversal_tests.csv")
    for i, (e, a) in enumerate(zip(sorted(expected_p4), actual_p4)):
        check(f"4 池斜率 {i + 1}", a, e, 5e-4, "quality_out_v2_pool4/reversal_tests.csv")
    check("4 池最小原始 p", min(float(r["p_slope"]) for r in p4), 0.6443, 5e-4,
          "quality_out_v2_pool4/reversal_tests.csv")
    check("4 池 Holm 最大值", max(float(r["p_slope_holm"]) for r in p4), 1.0, 0,
          "quality_out_v2_pool4/reversal_tests.csv")
    check("4 池符号翻转数", sum(1 for r in p4 if r["sign_flip"] == "True"), 0, 0,
          "quality_out_v2_pool4/reversal_tests.csv")

    tiers = read_csv(os.path.join(OUT, "conditional_means_tiers.csv"))
    expected_tiers = {
        (0, "ce_conservative"): (6.26, 0.35), (0, "ce_balanced"): (7.01, 0.47),
        (0, "ce_aggressive"): (7.23, 0.60), (0, "fixed"): (4.83, 0.56),
        (0, "greedy"): (6.65, 0.50),
        (1, "ce_conservative"): (7.42, 0.45), (1, "ce_balanced"): (8.22, 0.43),
        (1, "ce_aggressive"): (8.85, 0.40), (1, "fixed"): (4.71, 0.50),
        (1, "greedy"): (7.46, 0.43),
        (2, "ce_conservative"): (8.16, 0.77), (2, "ce_balanced"): (8.62, 0.87),
        (2, "ce_aggressive"): (9.05, 0.93), (2, "fixed"): (5.41, 0.94),
        (2, "greedy"): (8.58, 0.88),
    }
    for (t, s), (mean, ci) in expected_tiers.items():
        r = next(r for r in tiers if int(r["tier"]) == t and r["strategy"] == s)
        check(f"表 3-1 档{t} {s} 均值", float(r["mean"]), mean, 5e-3,
              "conditional_means_tiers.csv")
        check(f"表 3-1 档{t} {s} 区间", float(r["ci95"]), ci, 6e-3,
              "conditional_means_tiers.csv")

    passed = sum(1 for c in checks if c[4])
    total = len(checks)
    lines = ["# §3.1 数字审计", "",
             f"正文：`section_3_1.md`；复算时间：2026-12-11；检查项 {total}，通过 {passed}。", ""]
    if NOTES:
        lines.insert(2, "说明：" + "；".join(NOTES) + "。")
    lines += ["| 检查项 | 正文值 | 复算值 | 来源 | 结果 |",
              "|---|---:|---:|---|---|"]
    for label, exp, act, src, ok in checks:
        if isinstance(exp, (int, float)) and not isinstance(exp, bool):
            exp_s = f"{exp:.4f}".rstrip("0").rstrip(".") if isinstance(exp, float) else str(exp)
            act_s = f"{act:.4f}".rstrip("0").rstrip(".") if isinstance(act, float) else str(act)
        else:
            exp_s, act_s = str(exp), str(act)
        lines.append(f"| {label} | {exp_s} | {act_s} | `{src}` | {'PASS' if ok else 'FAIL'} |")
    with io.open(os.path.join(HERE, "number_audit.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    for note in NOTES:
        print(f"note: {note}")
    for label, exp, act, src, ok in checks:
        if not ok:
            print(f"FAIL {label}: expected {exp}, got {act} ({src})")
    print(f"{passed}/{total} checks passed")
    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
