import hashlib
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from machine_intelligence.baseline_analysis import run_baselines
from machine_intelligence.pipeline import run_pipeline

RAW_PATH = Path("data/raw/event_simulated_seed42.csv")
EXPECTED_SHA256 = "d8d5c2eb897068d913ab956172308b685a3df4626f7fb0f2468b4afa4f50d65f"
LATHE = "SIM-LATHE-001"
ROUTER = "SIM-ROUTER-001"


@unittest.skipUnless(
    RAW_PATH.exists(),
    "Raw dataset is Git-ignored and not present; Phase 3 full-dataset tests need data/raw/event_simulated_seed42.csv.",
)
class FullDatasetPhase3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        cls.processed_dir = root / "processed"
        cls.output_dir = root / "baselines"
        cls.figures_dir = root / "figures"
        pipeline_result = run_pipeline(RAW_PATH, cls.processed_dir)
        assert pipeline_result.ok
        cls.result = run_baselines(cls.processed_dir, cls.output_dir, cls.figures_dir)
        cls.summary = cls.result.summary

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_raw_csv_unchanged_and_analysis_traceable(self):
        self.assertEqual(hashlib.sha256(RAW_PATH.read_bytes()).hexdigest(), EXPECTED_SHA256)
        self.assertEqual(self.summary["analysis"]["source"]["raw_sha256"], EXPECTED_SHA256)
        self.assertEqual(self.summary["analysis"]["data_status"], "simulated")
        self.assertEqual(self.summary["analysis"]["phase"], 3)
        self.assertEqual(self.summary["dataset"]["row_count"], 24_000)
        self.assertEqual(self.summary["dataset"]["training_row_count"], 11_859)
        self.assertEqual(self.summary["dataset"]["evaluation_row_count"], 12_141)
        saved = json.loads((self.output_dir / "phase3_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, self.summary)

    def test_split_is_chronological_by_session_and_keeps_machines_separate(self):
        lathe = self.summary["split"]["machines"][LATHE]
        router = self.summary["split"]["machines"][ROUTER]
        self.assertEqual((lathe["train_session_count"], lathe["eval_session_count"]), (19, 20))
        self.assertEqual((router["train_session_count"], router["eval_session_count"]), (21, 22))
        self.assertEqual(lathe["train_session_ids"], list(range(0, 19)))
        self.assertEqual(lathe["eval_session_ids"], list(range(19, 39)))
        self.assertEqual(router["train_session_ids"], list(range(0, 21)))
        self.assertEqual(router["eval_session_ids"], list(range(21, 43)))
        self.assertTrue(set(lathe["train_session_ids"]).isdisjoint(lathe["eval_session_ids"]))
        self.assertTrue(set(router["train_session_ids"]).isdisjoint(router["eval_session_ids"]))
        self.assertEqual((lathe["train_row_count"], lathe["eval_row_count"]), (6_182, 5_818))
        self.assertEqual((router["train_row_count"], router["eval_row_count"]), (5_677, 6_323))
        self.assertEqual((lathe["train_active_rows"], lathe["eval_active_rows"]), (1_476, 977))
        self.assertEqual((router["train_active_rows"], router["eval_active_rows"]), (869, 1_020))
        self.assertEqual((lathe["train_event_count"], lathe["eval_event_count"]), (12, 7))
        self.assertEqual((router["train_event_count"], router["eval_event_count"]), (7, 8))
        self.assertEqual(lathe["train_event_count"] + router["train_event_count"], 19)
        self.assertEqual(lathe["eval_event_count"] + router["eval_event_count"], 15)
        self.assertEqual(
            lathe["train_event_count"] + router["train_event_count"]
            + lathe["eval_event_count"] + router["eval_event_count"],
            34,
        )
        self.assertEqual((lathe["eval_normal_rows"], lathe["eval_regime_change_rows"]), (4_661, 180))
        self.assertEqual((router["eval_normal_rows"], router["eval_regime_change_rows"]), (5_078, 225))
        self.assertEqual(len(self.summary["split_sessions"]), 82)
        self.assertEqual({row["split"] for row in self.summary["split_sessions"]}, {"train", "eval"})

    def test_thresholds_are_per_machine_and_training_only(self):
        for machine_id in (LATHE, ROUTER):
            machine_thresholds = self.summary["thresholds"][machine_id]
            self.assertEqual(set(machine_thresholds),
                             {"global_zscore", "robust_mad", "rolling_robust"})
            for method, info in machine_thresholds.items():
                self.assertAlmostEqual(info["score_quantile"], 0.95)
                self.assertAlmostEqual(info["train_alarm_rate"], 0.05)
                self.assertGreater(info["threshold"], 0.0)
                self.assertEqual(info["training_rows"], self.summary["split"]["machines"][machine_id]["train_row_count"])
        lathe_z = self.summary["thresholds"][LATHE]["global_zscore"]
        router_z = self.summary["thresholds"][ROUTER]["global_zscore"]
        self.assertAlmostEqual(lathe_z["threshold"], 2.7437, places=3)
        self.assertAlmostEqual(router_z["threshold"], 2.3675, places=3)
        self.assertNotAlmostEqual(lathe_z["threshold"], router_z["threshold"], places=2)
        self.assertEqual(lathe_z["training_flagged_rows"], 310)
        self.assertEqual(router_z["training_flagged_rows"], 284)
        self.assertEqual(self.summary["thresholds"][LATHE]["robust_mad"]["training_flagged_rows"], 310)
        self.assertEqual(self.summary["thresholds"][ROUTER]["robust_mad"]["training_flagged_rows"], 284)
        self.assertEqual(self.summary["thresholds"][LATHE]["rolling_robust"]["training_flagged_rows"], 310)
        self.assertEqual(self.summary["thresholds"][ROUTER]["rolling_robust"]["training_flagged_rows"], 284)

    def test_primary_metrics_per_machine_and_method(self):
        lathe = self.summary["metrics"][LATHE]
        router = self.summary["metrics"][ROUTER]
        expectations = {
            (LATHE, "global_zscore"): (294, 168, 126, 0.571, 0.172, 0.264, 0.0260, 2, 7, 3),
            (LATHE, "robust_mad"): (172, 156, 16, 0.907, 0.160, 0.272, 0.0033, 1, 7, 13),
            (LATHE, "rolling_robust"): (255, 59, 196, 0.231, 0.060, 0.096, 0.0405, 6, 7, 70),
            (ROUTER, "global_zscore"): (1233, 533, 700, 0.432, 0.523, 0.473, 0.1320, 7, 8, 35),
            (ROUTER, "robust_mad"): (1114, 507, 607, 0.455, 0.497, 0.475, 0.1145, 7, 8, 35),
            (ROUTER, "rolling_robust"): (219, 51, 168, 0.233, 0.050, 0.082, 0.0317, 7, 8, 45),
        }
        for (machine_id, method), expected in expectations.items():
            metric = self.summary["metrics"][machine_id][method]
            flags, tp, fp, precision, recall, f1, fpr, detected, total_events, episodes = expected
            self.assertEqual(metric["flagged_record_count"], flags)
            self.assertEqual(metric["confusion"]["true_positive"], tp)
            self.assertEqual(metric["confusion"]["false_positive"], fp)
            self.assertAlmostEqual(metric["precision"], precision, places=3)
            self.assertAlmostEqual(metric["recall"], recall, places=3)
            self.assertAlmostEqual(metric["f1_score"], f1, places=3)
            self.assertAlmostEqual(metric["false_positive_rate"], fpr, places=4)
            self.assertEqual(metric["events"]["detected_event_count"], detected)
            self.assertEqual(metric["events"]["eval_event_count"], total_events)
            self.assertEqual(metric["false_positive_episodes"]["count"], episodes)
            self.assertEqual(metric["eval_row_count"], 5_818 if machine_id == LATHE else 6_323)
            self.assertEqual(metric["eval_active_row_count"], 977 if machine_id == LATHE else 1_020)
        self.assertEqual(lathe["global_zscore"]["events"]["missed_event_ids"], [
            "SIM-LATHE-001-EV014", "SIM-LATHE-001-EV013", "SIM-LATHE-001-EV015",
            "SIM-LATHE-001-EV016", "SIM-LATHE-001-EV019",
        ])
        self.assertEqual(lathe["rolling_robust"]["events"]["missed_event_ids"], ["SIM-LATHE-001-EV016"])
        for method in ("global_zscore", "robust_mad", "rolling_robust"):
            self.assertEqual(router[method]["events"]["missed_event_ids"], ["SIM-ROUTER-001-EV015"])

    def test_regime_change_and_normal_false_positives_are_separate(self):
        lathe = self.summary["metrics"][LATHE]
        router = self.summary["metrics"][ROUTER]
        self.assertEqual(lathe["global_zscore"]["regime_change_false_positives"], 29)
        self.assertEqual(lathe["robust_mad"]["regime_change_false_positives"], 1)
        self.assertEqual(lathe["rolling_robust"]["regime_change_false_positives"], 33)
        self.assertEqual(router["global_zscore"]["regime_change_false_positives"], 72)
        self.assertEqual(router["robust_mad"]["regime_change_false_positives"], 69)
        self.assertEqual(router["rolling_robust"]["regime_change_false_positives"], 15)
        self.assertEqual(lathe["global_zscore"]["normal_false_positives"], 97)
        self.assertEqual(router["global_zscore"]["normal_false_positives"], 628)
        self.assertEqual(lathe["robust_mad"]["normal_false_positives"], 15)
        self.assertEqual(router["robust_mad"]["normal_false_positives"], 538)
        self.assertEqual(lathe["global_zscore"]["eval_regime_change_row_count"], 180)
        self.assertEqual(router["global_zscore"]["eval_regime_change_row_count"], 225)

    def test_training_flag_diagnostic_has_expected_composition(self):
        expected = {
            (LATHE, "global_zscore"): (244, 64, 2),
            (LATHE, "robust_mad"): (304, 6, 0),
            (LATHE, "rolling_robust"): (116, 177, 17),
            (ROUTER, "global_zscore"): (157, 121, 6),
            (ROUTER, "robust_mad"): (164, 117, 3),
            (ROUTER, "rolling_robust"): (47, 191, 46),
        }
        rows = self.summary["training_flag_diagnostic"]
        self.assertEqual(len(rows), 6)
        seen = set()
        for row in rows:
            machine_id = row["machine_id"]
            method = row["method"]
            seen.add((machine_id, method))
            active, normal, regime = expected[(machine_id, method)]
            self.assertEqual(
                (row["active_event_rows_flagged"], row["normal_rows_flagged"],
                 row["normal_regime_change_rows_flagged"]),
                (active, normal, regime),
            )
            flagged_total = row["flagged_training_rows"]
            self.assertEqual(active + normal + regime, flagged_total)
            threshold_info = self.summary["thresholds"][machine_id][method]
            self.assertEqual(flagged_total, threshold_info["training_flagged_rows"])
            self.assertEqual(row["threshold"], threshold_info["threshold"])
            self.assertEqual(row["train_alarm_rate"], 0.05)
            split_info = self.summary["split"]["machines"][machine_id]
            self.assertEqual(row["active_event_rows_total"], split_info["train_active_rows"])
            self.assertEqual(row["normal_rows_total"], split_info["train_normal_rows"])
            self.assertEqual(
                row["normal_regime_change_rows_total"], split_info["train_regime_change_rows"]
            )
            self.assertAlmostEqual(
                row["active_event_flagged_percentage_of_flagged_rows"],
                100.0 * active / flagged_total,
                places=6,
            )
            self.assertAlmostEqual(
                row["normal_regime_change_flagged_percentage_of_category_rows"],
                100.0 * regime / row["normal_regime_change_rows_total"],
                places=6,
            )
        self.assertEqual(seen, set(expected))

    def test_output_tables_counts_and_figures(self):
        expected_csvs = {
            "split_sessions.csv", "baseline_models.csv", "baseline_thresholds.csv",
            "training_flag_diagnostic.csv", "method_metrics.csv", "sensor_flag_counts.csv",
            "per_event_detection.csv", "false_positive_episodes.csv", "threshold_sensitivity.csv",
            "evaluation_flags.csv",
        }
        self.assertEqual({p.name for p in self.output_dir.glob("*.csv")}, expected_csvs)
        self.assertEqual(len(self.summary["per_event_detection"]), 45)
        self.assertEqual(len(self.summary["false_positive_episodes"]), 201)
        self.assertEqual(len(self.summary["threshold_sensitivity"]), 24)
        self.assertEqual(len(self.summary["training_flag_diagnostic"]), 6)
        self.assertEqual(len(self.summary["sensor_flag_counts"]), 30)
        self.assertEqual(len(self.summary["split_sessions"]), 82)
        flags_csv = self.output_dir / "evaluation_flags.csv"
        self.assertEqual(len(flags_csv.read_text(encoding="utf-8").splitlines()), 12_142)
        expected_figures = {"phase3_method_metrics.svg", "phase3_event_detection.svg"}
        self.assertEqual({p.name for p in self.figures_dir.glob("*.svg")}, expected_figures)
        for figure in sorted(self.figures_dir.glob("*.svg")):
            text = figure.read_text(encoding="utf-8")
            root = ET.fromstring(text)
            self.assertTrue(root.tag.endswith("svg"))
            self.assertNotIn("nan", text.lower())
            self.assertIn("simulated", text.lower())
        self.assertIn("15 of 34", (self.figures_dir / "phase3_event_detection.svg").read_text(encoding="utf-8"))

    def test_sensitivity_rows_are_training_calibrated_and_ordered(self):
        rows = self.summary["threshold_sensitivity"]
        self.assertEqual({row["train_alarm_rate"] for row in rows}, {0.01, 0.02, 0.05, 0.10})
        as_primary = [row for row in rows if abs(float(row["train_alarm_rate"]) - 0.05) < 1e-12]
        self.assertEqual(len(as_primary), 6)
        for row in as_primary:
            metric = self.summary["metrics"][row["machine_id"]][row["method"]]
            self.assertEqual(row["flagged_record_count"], metric["flagged_record_count"])
            self.assertAlmostEqual(row["threshold"], metric["threshold"])
            self.assertEqual(row["detected_events"], metric["events"]["detected_event_count"])
        for row in rows:
            self.assertLessEqual(row["training_flagged_percentage"], 100.0 * row["train_alarm_rate"] + 0.1)


if __name__ == "__main__":
    unittest.main()
