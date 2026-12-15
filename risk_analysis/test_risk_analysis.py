import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from risk_analysis.risk_analysis import (
    PAIRS,
    Q_SAMPLES,
    ROOT,
    STRATEGIES,
    analyze,
    bad_map_copies,
    calibration_sensitivity,
    interval,
    load_batch,
    load_q_samples,
    lower_tail_mean,
    map_distributions,
    pair_effects,
    pool_distributions,
    risk_metrics,
)


SIMULATION = ROOT / "sim_v2_one_layer"


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class StatisticsTests(unittest.TestCase):
    def test_theory_section_7(self):
        bad = np.array([[0, 6], [8, 6], [8, 6], [8, 6], [8, 6]])
        good = np.tile([12, 8], (5, 1))
        scores, pmf = map_distributions([bad, good])
        total = pool_distributions(pmf, np.array([1, 1]))
        stats = risk_metrics(total, scores)
        _, poor_copies = bad_map_copies(np.array([7.6, 12]), np.array([1, 1]), 0.50)
        poor_stats = risk_metrics(pool_distributions(pmf, poor_copies), scores)

        np.testing.assert_allclose(stats["mean"], [9.2, 7])
        np.testing.assert_allclose(poor_stats["mean"], [6.4, 6])
        np.testing.assert_allclose(stats["success_rate"], [0.9, 1])
        np.testing.assert_allclose(stats["success_mean"], [92 / 9, 7])
        np.testing.assert_array_equal(stats["q10"], [0, 6])
        self.assertEqual(stats["cvar_10"][0], 0)
        self.assertAlmostEqual(stats["cvar_10"][1], 6)
        np.testing.assert_allclose(lower_tail_mean(total, scores, 0.25), [4.8, 6])
        effects = pair_effects(stats, 0, 1)
        self.assertAlmostEqual(effects["success_rate_component"], -0.8611111111)
        self.assertAlmostEqual(effects["success_mean_component"], 3.0611111111)
        self.assertAlmostEqual(effects["mean_diff"], 2.2)

    def test_tail_takes_fraction_of_cutoff_atom(self):
        scores, pmfs = map_distributions([np.array([[0], [6], [8]])])
        self.assertAlmostEqual(lower_tail_mean(pmfs[0], scores, 0.50)[0], 2.0)

    def test_maps_stay_equally_weighted_with_unequal_repetitions(self):
        scores, pmfs = map_distributions([np.array([[0], [8]]), np.array([[12], [12], [12]])])
        stats = risk_metrics(pool_distributions(pmfs, np.array([1, 1])), scores)
        self.assertAlmostEqual(stats["mean"][0], 8.0)
        self.assertAlmostEqual(stats["success_mean"][0], 8.0 / 0.75)

    def test_resampling_counts_ties_and_preserves_pairing(self):
        q = np.array([2.0, 2.0, 3.0, 4.0, 8.0, 8.0])
        copies = np.array([[1, 1, 1, 1, 1, 1], [0, 0, 2, 0, 1, 3], [0, 0, 0, 0, 2, 4]])
        cutoffs, retained = bad_map_copies(q, copies)
        np.testing.assert_array_equal(cutoffs, [2.0, 3.0, 8.0])
        np.testing.assert_array_equal(retained.sum(axis=1), [2, 2, 6])

        rewards = [np.array([[x, x + 1], [x, x + 1]]) for x in range(1, 7)]
        scores, pmfs = map_distributions(rewards)
        results = risk_metrics(pool_distributions(pmfs, retained), scores)
        effects = pair_effects(results, 0, 1)
        np.testing.assert_allclose(effects["mean_diff"], [-1, -1, -1])
        np.testing.assert_allclose(
            effects["success_rate_component"] + effects["success_mean_component"], effects["mean_diff"],
        )

    def test_all_fail_keeps_the_unconditional_mean_and_marks_components_undefined(self):
        stats = risk_metrics(np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([0, 6]))
        self.assertEqual(stats["cvar_10"][0], 0)
        self.assertTrue(np.isnan(stats["success_mean"][0]))
        effects = pair_effects(stats, 0, 1)
        self.assertEqual(effects["mean_diff"], -6)
        self.assertTrue(np.isnan(effects["success_rate_component"]))
        self.assertEqual(interval(np.array([np.nan, 1.0, np.nan])), (None, None, None, 1))


class InputValidationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.results = self.root / "results.csv"
        self.quality = self.root / "map_quality.csv"
        write_csv(self.quality, [
            {"map_id": i, "map_seed": 1000 + i, "Q_mean": 8 + i, "Q1_mean": 9 + i, "n_oracle": 5, "top_k": 3}
            for i in (0, 1)
        ])
        self.rows = []
        for map_id in (1, 0):
            for event_seed in (1, 0):
                self.rows.append({
                    "map_id": map_id, "map_seed": 1000 + map_id, "event_seed": event_seed,
                    **{s: 3 + event_seed for s in STRATEGIES}, **{f"success_{s}": 1 for s in STRATEGIES},
                })

    def test_valid_input_is_sorted_by_keys(self):
        write_csv(self.results, self.rows)
        batch = load_batch(self.results, self.quality)
        self.assertEqual(batch.map_ids, (0, 1))
        self.assertEqual(batch.event_seeds, (0, 1))

    def test_duplicate_missing_and_inconsistent_data_are_reported(self):
        cases = [
            (self.rows + [self.rows[0]], "重复"),
            (self.rows[:-1], "评估种子不完整"),
            ([{**self.rows[0], "map_seed": 9999}, *self.rows[1:]], "地图键不匹配"),
            ([{**self.rows[0], "success_ce_balanced": 0}, *self.rows[1:]], "收益与成功标记不符"),
            ([{**self.rows[0], "ce_balanced": ""}, *self.rows[1:]], "收益或成功标记缺失"),
        ]
        for rows, message in cases:
            with self.subTest(message=message):
                write_csv(self.results, rows)
                with self.assertRaisesRegex(ValueError, message):
                    load_batch(self.results, self.quality)

    def test_batch_record_catches_a_missing_seed_on_every_map(self):
        write_csv(self.results, [row for row in self.rows if row["event_seed"] == 0])
        (self.root / "summary.json").write_text(json.dumps({"design": {"n_events": 2}}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "n_events"):
            load_batch(self.results, self.quality)

    def test_q_samples_match_maps_seeds_and_stored_quality(self):
        write_csv(self.results, self.rows)
        batch = load_batch(self.results, self.quality)
        path = self.root / "q_seed_samples.csv"
        rows = [
            {"map_id": m, "map_seed": 1000 + m, "q_seed": t, "q3": 8 + m}
            for m in (1, 0) for t in range(6, 1, -1)
        ]
        write_csv(path, rows)
        seeds, samples = load_q_samples(path, batch)
        self.assertEqual(seeds, tuple(range(2, 7)))
        np.testing.assert_array_equal(samples.mean(axis=1), batch.q3)
        stable = calibration_sensitivity(batch, samples, 25, 17)
        self.assertEqual(stable["original_low_retention"], 1.0)
        self.assertEqual(stable["low_map_count_range_95"], (1.0, 1.0))
        for change, message in [
            ({"q_seed": 1}, "种子重叠"), ({"q_seed": 3}, "种子重复"), ({"q_seed": 8}, "标定种子不完整"),
            ({"map_seed": 42}, "地图键不匹配"), ({"q3": "nan"}, "标定收益无效"), ({"q3": 0}, "标定均值"),
        ]:
            with self.subTest(change=change):
                write_csv(path, [{**rows[0], **change}, *rows[1:]])
                with self.assertRaisesRegex(ValueError, message):
                    load_q_samples(path, batch)
        write_csv(path, rows[:-1])
        with self.assertRaisesRegex(ValueError, "标定种子不完整"):
            load_q_samples(path, batch)


class RepositoryDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = load_batch(SIMULATION / "results.csv", SIMULATION / "map_quality.csv")
        cls.rows, cls.pairs, cls.summary, _ = analyze(cls.batch)

    def test_formal_batch_matches_event_sort_and_section_b_map_set(self):
        with (SIMULATION / "results.csv").open(encoding="utf-8-sig", newline="") as file:
            outcomes = list(csv.DictReader(file))
        quality = ROOT / "quality_analysis"
        with (quality / "q_table.csv").open(encoding="utf-8-sig", newline="") as file:
            b_low = {int(row["map_id"]) for row in csv.DictReader(file) if row["tier"] == "阴间图"}
        with (quality / "conditional_means_tiers.csv").open(encoding="utf-8-sig", newline="") as file:
            tier = {r["strategy"]: r for r in csv.DictReader(file) if r["label"] == "阴间图"}

        self.assertEqual(self.summary["ordinary_strategy_runs"], 15000)
        q3 = self.summary["bad_map_groups"]["bad_q3"]
        self.assertEqual(set(q3["map_ids"]), b_low)
        self.assertEqual((q3["threshold"], q3["map_count"], q3["boundary_maps"]), (10.15, 39, 4))
        self.assertTrue(self.summary["q3_matches_exported_low_tier"])
        self.assertEqual(self.summary["q3_q1_bad_map_overlap"], 38)
        for row in self.rows:
            scores = sorted(int(item[row["strategy"]]) for item in outcomes)
            poor = [int(item[row["strategy"]]) for item in outcomes if int(item["map_id"]) in b_low]
            self.assertAlmostEqual(row["mean"], np.mean(scores))
            self.assertAlmostEqual(row["cvar_10"], np.mean(scores[:300]))
            self.assertEqual((row["q05"], row["q10"]), (scores[149], scores[299]))
            self.assertAlmostEqual(row["bad_q3_mean"], np.mean(poor))
            reference = tier[row["strategy"]]
            half_width = (row["bad_q3_mean_t_hi"] - row["bad_q3_mean_t_lo"]) / 2
            self.assertAlmostEqual(row["bad_q3_mean"], float(reference["mean"]), delta=0.000501)
            self.assertAlmostEqual(half_width, float(reference["ci95"]), delta=0.000501)

    def test_pair_intervals_match_section_a_and_all_contributions_sum_to_difference(self):
        self.assertEqual(self.summary["bootstrap"]["draws"], 4000)
        self.assertEqual(self.summary["bootstrap"]["seed"], 20261208)
        path = ROOT / "variance_analysis" / "pairwise_crn_tests.csv"
        with path.open(encoding="utf-8-sig", newline="") as file:
            section_a = {(r["strategy_a"], r["strategy_b"]): r for r in csv.DictReader(file)}
        lookup = {(p["strategy_a"], p["strategy_b"], p["group"], p["metric"]): p for p in self.pairs}
        self.assertEqual(set(PAIRS), {("ce_conservative", "ce_balanced"), ("ce_conservative", "greedy")})
        self.assertEqual(len(lookup), 36)
        for a, b in PAIRS:
            result = lookup[a, b, "overall", "mean_diff"]
            for field, ref in (("estimate", "mean_diff"), ("t_ci_low", "t_ci_low"), ("t_ci_high", "t_ci_high"),
                               ("ci_low", "boot_ci_low"), ("ci_high", "boot_ci_high")):
                self.assertAlmostEqual(result[field], float(section_a[a, b][ref]), delta=0.000000501)
            for group in ("overall", "bad_q3", "bad_q1"):
                self.assertAlmostEqual(
                    lookup[a, b, group, "success_rate_component"]["estimate"]
                    + lookup[a, b, group, "success_mean_component"]["estimate"],
                    lookup[a, b, group, "mean_diff"]["estimate"],
                )

    def test_formal_calibration_reclassification_and_strategy_pool_sensitivity(self):
        seeds, values = load_q_samples(Q_SAMPLES, self.batch)
        self.assertEqual(seeds, tuple(range(20, 40)))
        self.assertEqual(values.shape, (150, 20))
        result = calibration_sensitivity(self.batch, values, 4000, 20261208)
        self.assertAlmostEqual(result["original_low_retention"], 0.9251730769230769)
        self.assertEqual(result["low_map_count_range_95"], (38, 41))
        spreads = self.summary["strategy_pool_spreads"]
        self.assertAlmostEqual(spreads["all"]["mean"], 3.583333333333333)
        self.assertAlmostEqual(spreads["adaptive"]["cvar_10"], 1.29)

    def test_cli_on_small_k3_writes_tables_and_four_figures(self):
        small = SIMULATION / "small_k3"
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            subprocess.run([
                sys.executable, "-B", "-X", "utf8", "-m", "risk_analysis.risk_analysis",
                "--results", str(small / "results.csv"), "--q-file", str(small / "map_quality.csv"),
                "--bootstrap", "40", "--out-dir", str(out),
            ], cwd=ROOT, check=True, capture_output=True, text=True, encoding="utf-8")
            summary = json.loads((out / "risk_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["ordinary_strategy_runs"], 250)
            self.assertEqual(summary["bootstrap"]["draws"], 40)
            self.assertNotIn("calibration_sensitivity", summary)
            self.assertFalse(list(out.glob(".risk-*")))
            self.assertTrue((out / "risk_table.csv").is_file())
            self.assertTrue((out / "pair_decomposition.csv").is_file())
            figures = sorted(out.glob("fig_*.png"))
            self.assertEqual(len(figures), 4)
            for figure in figures:
                self.assertEqual(figure.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            if sys.platform == "win32":
                # A move from a private temporary directory used to preserve a protected DACL.
                check = subprocess.run([
                    "powershell.exe", "-NoProfile", "-Command",
                    "Get-ChildItem -File | Where-Object { (Get-Acl -LiteralPath $_.FullName).AreAccessRulesProtected }"
                    " | Select-Object -ExpandProperty Name",
                ], cwd=out, capture_output=True, check=True)
                self.assertEqual(check.stdout.strip(), b"")


if __name__ == "__main__":
    unittest.main()
