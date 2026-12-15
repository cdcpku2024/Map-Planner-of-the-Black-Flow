"""Analyze the one-layer Blackflow experiment for section D of the report."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np

from variance_analysis.shared_inference import (
    DEFAULT_BOOT_DRAWS,
    DEFAULT_SEED,
    make_cluster_indices,
    percentile_ci,
    t_interval,
)


ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT / "sim_v2_one_layer"
Q_SAMPLES = ROOT / "quality_analysis" / "q_seed_samples.csv"
STRATEGY_LABELS = {
    "ce_conservative": "CE-稳健",
    "ce_balanced": "CE-均衡",
    "ce_aggressive": "CE-激进",
    "fixed": "固定",
    "greedy": "贪心",
}
STRATEGIES = tuple(STRATEGY_LABELS)
PAIRS = (("ce_conservative", "ce_balanced"), ("ce_conservative", "greedy"))
BAD_FRACTION = 0.25
TAIL_FRACTION = 0.10


@dataclass(frozen=True)
class Batch:
    map_ids: tuple[int, ...]
    map_seeds: tuple[int, ...]
    event_seeds: tuple[int, ...]
    calibration_count: int
    calibration_seeds: tuple[int, ...] | None
    q3: np.ndarray
    q1: np.ndarray
    tiers: tuple[str, ...]
    scores: np.ndarray
    map_pmf: np.ndarray


def read_rows(path: Path, required: tuple[str, ...]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        header = reader.fieldnames or []
        missing = sorted(set(required) - set(header))
        if missing:
            raise ValueError(f"{path.name} 缺少列 {', '.join(missing)}")
        if len(header) != len(set(header)):
            raise ValueError(f"{path.name} 存在重复列名")
        rows = list(reader)
        if not rows:
            raise ValueError(f"{path.name} 没有数据行")
        return rows


def map_distributions(rewards: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Convert each map's event scores to a PMF, giving every map total mass 1."""
    scores = np.union1d([0], np.concatenate([r.ravel() for r in rewards]))
    probabilities = []
    for per_event in rewards:
        indices = np.searchsorted(scores, per_event)
        counts = [np.bincount(column, minlength=len(scores)) for column in indices.T]
        probabilities.append(np.asarray(counts) / len(per_event))
    return scores, np.asarray(probabilities)


def load_batch(results_path: Path, quality_path: Path) -> Batch:
    quality = {}
    map_seeds = set()
    calibrations = set()
    quality_columns = ("map_id", "map_seed", "Q_mean", "Q1_mean", "n_oracle", "top_k")
    for row in read_rows(quality_path, quality_columns):
        map_id, map_seed = int(row["map_id"]), int(row["map_seed"])
        if map_id in quality or map_seed in map_seeds:
            raise ValueError(f"质量表的地图重复，map_id={map_id}, map_seed={map_seed}")
        q3, q1 = float(row["Q_mean"]), float(row["Q1_mean"])
        if not np.isfinite([q3, q1]).all() or not 0 <= q3 <= q1:
            raise ValueError(f"质量分数应满足 0 ≤ Q_mean ≤ Q1_mean，map_id={map_id}")
        if int(row["top_k"]) != 3:
            raise ValueError(f"D 的主质量指标是 Q3，map_id={map_id} 的 top_k 应为 3")
        calibrations.add(int(row["n_oracle"]))
        map_seeds.add(map_seed)
        quality[map_id] = (map_seed, q3, q1, row.get("tier", ""))
    if len(calibrations) != 1 or min(calibrations) <= 0:
        raise ValueError("质量表应为每张地图记录相同且为正的标定次数")
    calibration_count = calibrations.pop()

    groups: dict[int, dict[int, tuple[int, ...]]] = {map_id: {} for map_id in quality}
    success_columns = tuple(f"success_{s}" for s in STRATEGIES)
    required = ("map_id", "map_seed", "event_seed", *STRATEGIES, *success_columns)
    for row in read_rows(results_path, required):
        map_id, seed = int(row["map_id"]), int(row["event_seed"])
        key = f"map_id={map_id}, event_seed={seed}"
        if map_id not in quality or int(row["map_seed"]) != quality[map_id][0]:
            raise ValueError(f"逐局表和质量表的地图键不匹配，{key}")
        if seed in groups[map_id]:
            raise ValueError(f"评估环境重复，{key}")
        for column, known in zip(("map_quality", "map_quality_q1"), quality[map_id][1:3]):
            if column in row and float(row[column]) != known:
                raise ValueError(f"逐局表和质量表的 {column} 不一致，{key}")
        try:
            rewards = tuple(int(row[s]) for s in STRATEGIES)
            success = tuple(int(row[c]) for c in success_columns)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"收益或成功标记缺失或非整数，{key}") from exc
        for strategy, score, passed in zip(STRATEGIES, rewards, success):
            if score < 0 or passed not in (0, 1) or (score > 0) != bool(passed):
                raise ValueError(f"{strategy} 的收益与成功标记不符，{key}")
        if "oracle" in row and max(rewards) > int(row["oracle"]):
            raise ValueError(f"收益超过同局 Oracle-C，{key}")
        groups[map_id][seed] = rewards

    # The official parallel collector uses consecutive evaluation seeds from zero.
    seed_set = {seed for events in groups.values() for seed in events}
    event_seeds = tuple(range(len(seed_set)))
    for map_id, events in groups.items():
        if tuple(sorted(events)) != event_seeds:
            raise ValueError(f"评估种子不完整或不符合并行批次编号，map_id={map_id}")

    summary = results_path.with_name("summary.json")
    design = json.loads(summary.read_text(encoding="utf-8-sig")).get("design", {}) if summary.is_file() else {}
    observed = {
        "n_maps": len(quality),
        "n_events": len(event_seeds),
        "n_q_seeds": calibration_count,
        "top_k": 3,
        "policy_runs": len(quality) * len(event_seeds) * len(STRATEGIES),
    }
    for field, value in observed.items():
        if field in design and design[field] != value:
            raise ValueError(f"输入表的 {field}={value} 与批次记录 {design[field]} 不一致")
    if "strategies" in design and set(design["strategies"]) != set(STRATEGIES):
        raise ValueError("输入收益列与批次记录中的策略集合不一致")
    calibration_seeds = None
    if design.get("q_independent_of_eval_seeds"):
        calibration_seeds = tuple(range(len(event_seeds), len(event_seeds) + calibration_count))

    map_ids = tuple(sorted(quality))
    per_map = [np.array([groups[m][seed] for seed in event_seeds]) for m in map_ids]
    scores, map_pmf = map_distributions(per_map)
    return Batch(
        map_ids, tuple(quality[m][0] for m in map_ids), event_seeds, calibration_count, calibration_seeds,
        np.array([quality[m][1] for m in map_ids]), np.array([quality[m][2] for m in map_ids]),
        tuple(quality[m][3] for m in map_ids), scores, map_pmf,
    )


def load_q_samples(path: Path, batch: Batch) -> tuple[tuple[int, ...], np.ndarray]:
    """Align B's raw calibration samples with the evaluated maps and check independence by seed."""
    map_seeds = dict(zip(batch.map_ids, batch.map_seeds))
    by_map = {m: {} for m in batch.map_ids}
    for row in read_rows(path, ("map_id", "map_seed", "q_seed", "q3")):
        m, seed = int(row["map_id"]), int(row["q_seed"])
        if map_seeds.get(m) != int(row["map_seed"]):
            raise ValueError(f"标定样本的地图键不匹配，map_id={m}")
        if seed in batch.event_seeds:
            raise ValueError(f"标定与评估种子重叠，map_id={m}, q_seed={seed}")
        if seed in by_map[m]:
            raise ValueError(f"标定种子重复，map_id={m}, q_seed={seed}")
        value = float(row["q3"])
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"标定收益无效，map_id={m}, q_seed={seed}")
        by_map[m][seed] = value

    seeds = batch.calibration_seeds or tuple(sorted(by_map[batch.map_ids[0]]))
    for m, samples in by_map.items():
        if len(samples) != batch.calibration_count or tuple(sorted(samples)) != seeds:
            raise ValueError(f"标定种子不完整或与批次不符，map_id={m}")
    values = np.array([[by_map[m][seed] for seed in seeds] for m in batch.map_ids])
    # q3 is stored to six decimals and Q_mean to four.
    matches = np.isclose(values.mean(axis=1), batch.q3, atol=5.1e-5, rtol=0)
    if not matches.all():
        raise ValueError(f"标定均值与 Q_mean 不一致，map_id={batch.map_ids[np.argmin(matches)]}")
    return seeds, values


def calibration_sensitivity(
    batch: Batch, samples: np.ndarray, n_draws: int, seed: int,
) -> dict:
    """Vary only calibration events. Hold every map and evaluation score fixed."""
    n_maps, n_seeds = samples.shape
    rng = np.random.default_rng(seed)
    quality = np.empty((n_draws, n_maps))
    # Match quality_analysis/q_stability_raw.py's draw order, then restore Q_mean precision for ties.
    for i, sample in enumerate(samples):
        indices = rng.integers(0, n_seeds, size=(n_draws, n_seeds))
        quality[:, i] = sample[indices].mean(axis=1).round(4)
    rank = int(np.ceil(BAD_FRACTION * n_maps)) - 1
    cutoffs = np.partition(quality, rank, axis=1)[:, rank]
    selected = quality <= cutoffs[:, None]
    _, original = bad_map_copies(batch.q3, np.ones(n_maps, dtype=int))
    means = selected @ (batch.map_pmf @ batch.scores) / selected.sum(axis=1, keepdims=True)
    by_strategy = dict(zip(STRATEGIES, means.T))
    return {
        "draws": n_draws, "seed": seed, "unit": "calibration_event_within_map",
        "original_low_retention": float(selected[:, original > 0].mean()),
        "low_map_count_range_95": percentile_ci(selected.sum(axis=1)),
        "low_mean_range_95": {s: percentile_ci(values) for s, values in by_strategy.items()},
        "low_mean_diff_range_95": {
            f"{a}-minus-{b}": percentile_ci(by_strategy[a] - by_strategy[b]) for a, b in PAIRS
        },
    }


def bad_map_copies(
    quality: np.ndarray, copies: np.ndarray, fraction: float = BAD_FRACTION,
) -> tuple[np.ndarray, np.ndarray]:
    """Find the left map quantile in each resample and include every boundary tie."""
    order = np.argsort(quality)
    rank = np.ceil(fraction * copies.sum(axis=-1, keepdims=True))
    ordered_counts = np.cumsum(copies[..., order], axis=-1)
    cutoff = quality[order[np.argmax(ordered_counts >= rank, axis=-1)]]
    return cutoff, copies * (quality <= cutoff[..., None])


def pool_distributions(map_pmf: np.ndarray, copies: np.ndarray) -> np.ndarray:
    total = copies.sum(axis=-1)
    return np.tensordot(copies, map_pmf, axes=1) / total[..., None, None]


def left_quantile(pmf: np.ndarray, scores: np.ndarray, fraction: float) -> np.ndarray:
    cdf = np.cumsum(pmf, axis=-1)
    # Keep equality at an empirical jump despite floating-point summation error.
    return scores[np.argmax(cdf >= fraction - 1e-12, axis=-1)]


def lower_tail_mean(pmf: np.ndarray, scores: np.ndarray, fraction: float) -> np.ndarray:
    bound = left_quantile(pmf, scores, fraction)
    strictly_lower = scores < bound[..., None]
    mass = (pmf * strictly_lower).sum(axis=-1)
    total = (pmf * strictly_lower * scores).sum(axis=-1)
    return (total + bound * np.maximum(0, fraction - mass)) / fraction


def risk_metrics(pmf: np.ndarray, scores: np.ndarray) -> dict[str, np.ndarray]:
    mean = pmf @ scores
    variance = np.maximum(0, pmf @ (scores**2) - mean**2)
    # load_batch verifies that a game fails exactly when its score is zero.
    p = pmf[..., scores > 0].sum(axis=-1)
    success_mean = np.divide(mean, p, out=np.full_like(mean, np.nan), where=p > 0)
    return {
        "mean": mean,
        "std": np.sqrt(variance),
        "q05": left_quantile(pmf, scores, 0.05),
        "q10": left_quantile(pmf, scores, TAIL_FRACTION),
        "cvar_10": lower_tail_mean(pmf, scores, TAIL_FRACTION),
        "failure_rate": pmf[..., scores == 0].sum(axis=-1),
        "success_rate": p,
        "success_mean": success_mean,
    }


def pair_effects(metrics: dict[str, np.ndarray], a: int, b: int) -> dict[str, np.ndarray]:
    p_a, p_b = metrics["success_rate"][..., a], metrics["success_rate"][..., b]
    m_a, m_b = metrics["success_mean"][..., a], metrics["success_mean"][..., b]
    return {
        "mean_diff": metrics["mean"][..., a] - metrics["mean"][..., b],
        "cvar_10_diff": metrics["cvar_10"][..., a] - metrics["cvar_10"][..., b],
        "success_rate_diff": p_a - p_b,
        "success_mean_diff": m_a - m_b,
        "success_rate_component": (p_a - p_b) * (m_a + m_b) / 2,
        "success_mean_component": (m_a - m_b) * (p_a + p_b) / 2,
    }


def interval(series: np.ndarray) -> tuple[float | None, float | None, float | None, int]:
    point, draws = series[0], series[1:]
    valid = draws[np.isfinite(draws)]
    if not np.isfinite(point):
        return None, None, None, len(valid)
    if not len(valid):
        return float(point), None, None, 0
    lo, hi = percentile_ci(valid)
    return float(point), float(lo), float(hi), len(valid)


def analyze(
    batch: Batch, n_bootstrap: int = DEFAULT_BOOT_DRAWS, seed: int = DEFAULT_SEED,
) -> tuple[list[dict], list[dict], dict, np.ndarray]:
    n_maps, n_events = len(batch.map_ids), len(batch.event_seeds)
    indices = make_cluster_indices(n_maps, n_bootstrap, seed)
    draws = np.stack([np.bincount(sample, minlength=n_maps) for sample in indices])
    # First row is the point estimate. The same bootstrap copies are used for all strategies.
    copies = np.vstack([np.ones(n_maps, dtype=int), draws])
    q3_cut, q3_copies = bad_map_copies(batch.q3, copies)
    q1_cut, q1_copies = bad_map_copies(batch.q1, copies)
    subsets = {"overall": copies, "bad_q3": q3_copies, "bad_q1": q1_copies}
    distributions = {name: pool_distributions(batch.map_pmf, group) for name, group in subsets.items()}
    metrics = {name: risk_metrics(pmf, batch.scores) for name, pmf in distributions.items()}
    map_means = batch.map_pmf @ batch.scores

    risk_rows = []
    for i, strategy in enumerate(STRATEGIES):
        row = {"strategy": strategy, "label": STRATEGY_LABELS[strategy],
               "n_maps": n_maps, "n_games": n_maps * n_events}
        series = {key: values[:, i] for key, values in metrics["overall"].items()}
        for group in ("bad_q3", "bad_q1"):
            for key in ("mean", "success_rate", "success_mean"):
                series[f"{group}_{key}"] = metrics[group][key][:, i]
        for key, values in series.items():
            estimate, lo, hi, _ = interval(values)
            row.update({key: estimate, f"{key}_lo": lo, f"{key}_hi": hi})
        # The t intervals condition on the observed maps in each tier, as in table 3-1.
        for group, group_copies in subsets.items():
            key = "mean" if group == "overall" else f"{group}_mean"
            _, _, lo, hi = t_interval(map_means[group_copies[0] > 0, i])
            row.update({f"{key}_t_lo": lo, f"{key}_t_hi": hi})
        risk_rows.append(row)

    pair_rows = []
    for strategy_a, strategy_b in PAIRS:
        a, b = STRATEGIES.index(strategy_a), STRATEGIES.index(strategy_b)
        for group, group_metrics in metrics.items():
            members = subsets[group][0] > 0
            count = int(members.sum())
            _, _, t_lo, t_hi = t_interval(map_means[members, a] - map_means[members, b])
            for key, values in pair_effects(group_metrics, a, b).items():
                estimate, lo, hi, valid = interval(values)
                pair_rows.append({
                    "group": group, "strategy_a": strategy_a, "strategy_b": strategy_b,
                    "n_maps": count, "n_games_per_strategy": count * n_events, "metric": key,
                    "estimate": estimate, "ci_low": lo, "ci_high": hi, "bootstrap_valid": valid,
                    "t_ci_low": t_lo if key == "mean_diff" else None,
                    "t_ci_high": t_hi if key == "mean_diff" else None,
                })

    groups = {}
    for name, quality, cutoffs in (("bad_q3", batch.q3, q3_cut), ("bad_q1", batch.q1, q1_cut)):
        members = subsets[name][0] > 0
        count = int(members.sum())
        groups[name] = {
            "threshold": float(cutoffs[0]), "map_count": count, "map_fraction": count / n_maps,
            "boundary_maps": int(np.count_nonzero(quality == cutoffs[0])),
            "map_ids": [m for m, included in zip(batch.map_ids, members) if included],
            "bootstrap_cutoff_range": [float(cutoffs[1:].min()), float(cutoffs[1:].max())],
        }
    exported_low = {m for m, tier in zip(batch.map_ids, batch.tiers) if tier == "阴间图"}
    overall = distributions["overall"][0]
    diagnostics = {}
    for i, row in enumerate(risk_rows):
        q05, q10 = row["q05"], row["q10"]
        at_or_below = batch.map_pmf[:, i, batch.scores <= q10].sum(axis=-1)
        diagnostics[row["strategy"]] = {
            "zero_score_fraction": row["failure_rate"],
            "mass_at_q05": float(overall[i, batch.scores == q05].sum()),
            "mass_at_q10": float(overall[i, batch.scores == q10].sum()),
            "maps_at_or_below_q10": int(np.count_nonzero(at_or_below)),
            "bootstrap_cvar_zero_fraction": float(np.mean(metrics["overall"]["cvar_10"][1:, i] == 0)),
        }
    summary = {
        "map_count": n_maps, "evaluation_environments": n_maps * n_events,
        "ordinary_strategy_runs": n_maps * n_events * len(STRATEGIES),
        "events_per_map": n_events, "top_k": 3,
        "evaluation_event_seeds": batch.event_seeds, "calibration_count": batch.calibration_count,
        "calibration_event_seeds_from_parallel_design": batch.calibration_seeds,
        "bootstrap": {"draws": n_bootstrap, "seed": seed, "confidence": 0.95, "unit": "map"},
        "bad_map_fraction_target": BAD_FRACTION, "tail_fraction": TAIL_FRACTION,
        "bad_map_groups": groups,
        "q3_matches_exported_low_tier": set(groups["bad_q3"]["map_ids"]) == exported_low if all(batch.tiers) else None,
        "q3_q1_bad_map_overlap": len(set(groups["bad_q3"]["map_ids"]) & set(groups["bad_q1"]["map_ids"])),
        "strategy_pool_spreads": {
            name: {metric: float(np.ptp([row[metric] for row in pool]))
                   for metric in ("mean", "cvar_10", "bad_q3_mean")}
            for name, pool in (("all", risk_rows), ("adaptive", [r for r in risk_rows if r["strategy"] != "fixed"]))
        },
        "tail_diagnostics": diagnostics,
    }
    return risk_rows, pair_rows, summary, overall


def write_table(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{value:.6f}" if isinstance(value, float) else value for key, value in row.items()})


def main() -> None:
    from .figures import write_figures

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=FORMAL / "results.csv")
    parser.add_argument("--q-file", type=Path, default=FORMAL / "map_quality.csv")
    parser.add_argument("--q-samples", type=Path, help="逐种子 Q3 标定表。正式批次默认读取 B 的 q_seed_samples.csv")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_BOOT_DRAWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    if args.bootstrap <= 0 or args.seed < 0:
        parser.error("--bootstrap 应为正整数，--seed 应为非负整数")
    inputs = {"results": args.results, "map_quality": args.q_file}
    if (args.q_samples is None and args.results.resolve() == FORMAL / "results.csv"
            and args.q_file.resolve() == FORMAL / "map_quality.csv"):
        args.q_samples = Q_SAMPLES
    try:
        batch = load_batch(args.results, args.q_file)
        if args.q_samples is not None:
            inputs["q_samples"] = args.q_samples
            q_seeds, samples = load_q_samples(args.q_samples, batch)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    risk_rows, pair_rows, summary, overall_pmf = analyze(batch, args.bootstrap, args.seed)
    if args.q_samples is not None:
        summary["calibration_event_seeds_verified"] = q_seeds
        summary["calibration_sensitivity"] = calibration_sensitivity(batch, samples, args.bootstrap, args.seed)
    for name, path in inputs.items():
        absolute = path.resolve()
        summary[name] = absolute.relative_to(ROOT).as_posix() if absolute.is_relative_to(ROOT) else str(absolute)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # A private TemporaryDirectory on Windows gives its files a protected ACL
    # that survives rename. A normal child directory inherits the output ACL.
    staging = args.out_dir.resolve() / f".risk-{uuid4().hex}"
    staging.mkdir()
    try:
        write_table(staging / "risk_table.csv", risk_rows)
        write_table(staging / "pair_decomposition.csv", pair_rows)
        (staging / "risk_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        write_figures(staging, batch.scores, overall_pmf, risk_rows, pair_rows, summary)
        for artifact in staging.iterdir():
            artifact.replace(args.out_dir / artifact.name)
    finally:
        shutil.rmtree(staging)

    bad = summary["bad_map_groups"]["bad_q3"]
    print(f"{summary['map_count']} 张地图，{summary['ordinary_strategy_runs']} 局，{args.bootstrap} 次整图重抽。")
    print(f"阴间图阈值 Q3 ≤ {bad['threshold']:.4g}，共 {bad['map_count']} 张（{bad['map_fraction']:.1%}）。")
    if "calibration_sensitivity" in summary:
        retention = summary["calibration_sensitivity"]["original_low_retention"]
        print(f"只重抽地图质量标定种子时，原阴间图平均有 {retention:.1%} 仍在该档。")
    print(f"结果表与图已生成在 {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
