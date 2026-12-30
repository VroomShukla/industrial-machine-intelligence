import hashlib
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from machine_intelligence.analysis import run_analysis
from machine_intelligence.pipeline import run_pipeline

RAW_PATH = Path("data/raw/event_simulated_seed42.csv")
EXPECTED_SHA256 = "d8d5c2eb897068d913ab956172308b685a3df4626f7fb0f2468b4afa4f50d65f"
LATHE = "SIM-LATHE-001"
ROUTER = "SIM-ROUTER-001"


@unittest.skipUnless(
    RAW_PATH.exists(),
    "Raw dataset is Git-ignored and not present; Phase 2 full-dataset tests need data/raw/event_simulated_seed42.csv.",
)
class RealDatasetPhase2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        cls.processed_dir = root / "processed"
        cls.analysis_dir = root / "analysis"
        cls.figures_dir = root / "figures"
        pipeline_result = run_pipeline(RAW_PATH, cls.processed_dir)
        assert pipeline_result.ok
        cls.result = run_analysis(cls.processed_dir, cls.analysis_dir, cls.figures_dir)
        cls.summary = cls.result.summary

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_raw_csv_unchanged_and_analysis_traceable(self):
        self.assertEqual(hashlib.sha256(RAW_PATH.read_bytes()).hexdigest(), EXPECTED_SHA256)
        self.assertEqual(self.summary["analysis"]["source"]["raw_sha256"], EXPECTED_SHA256)
        self.assertEqual(self.summary["analysis"]["data_status"], "simulated")
        self.assertEqual(self.summary["analysis"]["active_definition"], "active_event_count > 0")

    def test_dataset_and_session_counts(self):
        dataset = self.summary["dataset"]
        self.assertEqual(dataset["row_count"], 24_000)
        self.assertEqual(dataset["active_row_count"], 4_342)
        self.assertAlmostEqual(dataset["active_percentage"], 100.0 * 4_342 / 24_000)
        self.assertEqual(dataset["session_count"], 82)
        self.assertEqual(dataset["event_count"], 34)
        self.assertEqual(dataset["machine_count"], 2)
        self.assertEqual(dataset["validation_warning_count"], 323)
        self.assertEqual(len(self.summary["sessions"]), 82)
        self.assertEqual(len({s["session_key"] for s in self.summary["sessions"]}), 82)

        lathe_sessions = self.summary["machines"][LATHE]["session_summary"]
        router_sessions = self.summary["machines"][ROUTER]["session_summary"]
        self.assertEqual(lathe_sessions["session_count"], 39)
        self.assertEqual(router_sessions["session_count"], 43)
        self.assertEqual(lathe_sessions["sessions_by_event_count"], {"0": 25, "1": 9, "2": 5})
        self.assertEqual(router_sessions["sessions_by_event_count"], {"0": 32, "1": 7, "2": 4})
        self.assertEqual(lathe_sessions["sessions_with_events"], 14)
        self.assertEqual(router_sessions["sessions_with_events"], 11)
        self.assertAlmostEqual(lathe_sessions["session_median_value_ranges"]["spindle_speed"]["min"],
                               354.6540, places=3)
        self.assertAlmostEqual(router_sessions["session_median_value_ranges"]["spindle_speed"]["max"],
                               17972.1535, places=3)
        shortest = min(
            (s for s in self.summary["sessions"] if s["machine_id"] == ROUTER),
            key=lambda s: s["sample_count"],
        )
        self.assertEqual((shortest["session_id"], shortest["sample_count"], shortest["duration_seconds"]),
                         (42, 13, 12.0))
        self.assertEqual(lathe_sessions["gap_before_seconds"]["count"], 38)
        self.assertEqual(router_sessions["gap_before_seconds"]["count"], 42)
        self.assertGreater(lathe_sessions["gap_before_seconds"]["min"], 300)
        self.assertLessEqual(router_sessions["gap_before_seconds"]["max"], 901)

    def test_event_counts_types_overlaps_and_inference(self):
        events = self.summary["events"]
        self.assertEqual(len(events), 34)
        event_summary = self.summary["event_summary"]
        self.assertEqual(event_summary["events_by_type"], {
            "increased_vibration": 9, "temperature_anomaly": 9,
            "increased_current": 8, "multi_sensor_fault": 8,
        })
        self.assertEqual(event_summary["event_sample_count_total"], 5_304)
        self.assertEqual(event_summary["active_rows_with_any_event"], 4_342)
        self.assertEqual(event_summary["double_event_rows"], 962)
        self.assertEqual(event_summary["overlap_pair_count"], 9)
        self.assertAlmostEqual(event_summary["overlap_share_of_active_percentage"], 100.0 * 962 / 4_342)
        self.assertAlmostEqual(event_summary["overlap_share_of_event_samples_percentage"], 100.0 * 962 / 5_304)
        self.assertEqual(event_summary["always_overlapped_events"], [
            "SIM-LATHE-001-EV007", "SIM-LATHE-001-EV009",
            "SIM-ROUTER-001-EV001", "SIM-ROUTER-001-EV008",
        ])
        self.assertEqual(event_summary["sessions_with_events"], 25)
        self.assertEqual(event_summary["sessions_with_one_event"], 16)
        self.assertEqual(event_summary["sessions_with_two_events"], 9)
        self.assertEqual(event_summary["event_sample_count_stats"], {"min": 80, "median": 141.5, "max": 237})
        self.assertEqual(event_summary["event_duration_seconds_stats"], {"min": 79.0, "median": 140.5, "max": 236.0})

        by_id = {e["event_id"]: e for e in events}
        self.assertEqual(by_id["SIM-LATHE-001-EV007"]["fault_type"], "temperature_anomaly")
        self.assertEqual(by_id["SIM-LATHE-001-EV009"]["fault_type"], "multi_sensor_fault")
        self.assertEqual(by_id["SIM-ROUTER-001-EV001"]["fault_type"], "increased_current")
        self.assertEqual(by_id["SIM-ROUTER-001-EV008"]["fault_type"], "increased_current")
        for event in events:
            if event["always_overlapped"]:
                self.assertEqual(event["solo_sample_count"], 0)
                self.assertIn(event["event_id"], event_summary["always_overlapped_events"])
            self.assertAlmostEqual(event["duration_seconds"], event["sample_count"] - 1)
            self.assertRegex(event["event_id"], r"^SIM-(LATHE|ROUTER)-001-EV\d{3}$")
        self.assertEqual(len(self.summary["overlap_pairs"]), 9)
        self.assertEqual(sum(p["shared_sample_count"] for p in self.summary["overlap_pairs"]), 962)

        lathe_events = self.summary["machines"][LATHE]["events"]
        router_events = self.summary["machines"][ROUTER]["events"]
        self.assertEqual(lathe_events["event_count"], 19)
        self.assertEqual(lathe_events["events_by_type"],
                         {"increased_vibration": 5, "temperature_anomaly": 5,
                          "increased_current": 5, "multi_sensor_fault": 4})
        self.assertEqual(router_events["event_count"], 15)
        self.assertEqual(router_events["events_by_type"],
                         {"increased_vibration": 4, "temperature_anomaly": 4,
                          "increased_current": 3, "multi_sensor_fault": 4})
        self.assertEqual(lathe_events["event_sample_count"], 3_000)
        self.assertEqual(router_events["event_sample_count"], 2_304)
        self.assertEqual(lathe_events["double_event_rows"], 547)
        self.assertEqual(router_events["double_event_rows"], 415)
        self.assertEqual(lathe_events["overlap_pair_count"], 5)
        self.assertEqual(router_events["overlap_pair_count"], 4)

    def test_machine_active_and_sensor_summaries(self):
        lathe = self.summary["machines"][LATHE]
        router = self.summary["machines"][ROUTER]
        self.assertEqual(lathe["row_count"], 12_000)
        self.assertEqual(router["row_count"], 12_000)
        self.assertEqual(lathe["active_row_count"], 2_453)
        self.assertEqual(router["active_row_count"], 1_889)
        self.assertAlmostEqual(lathe["active_percentage"], 100.0 * 2_453 / 12_000)
        self.assertAlmostEqual(router["active_percentage"], 100.0 * 1_889 / 12_000)
        self.assertEqual(lathe["normal_row_count"], 9_187)
        self.assertEqual(router["normal_row_count"], 9_751)
        self.assertEqual(lathe["normal_regime_change_row_count"], 360)
        self.assertEqual(router["normal_regime_change_row_count"], 360)

        all_lathe = lathe["sensor_summary"]["all"]
        all_router = router["sensor_summary"]["all"]
        self.assertAlmostEqual(all_lathe["spindle_speed"]["min"], 224.56737168086138)
        self.assertAlmostEqual(all_lathe["spindle_speed"]["max"], 2428.1080776157482)
        self.assertAlmostEqual(all_router["spindle_speed"]["min"], 5908.228267024961)
        self.assertAlmostEqual(all_router["spindle_speed"]["max"], 18087.074491682983)
        self.assertFalse(self.summary["comparison"]["spindle_speed_stored_range_overlap"])
        self.assertEqual(all_lathe["vibration"]["n"], 12_000)
        self.assertEqual(all_lathe["vibration"]["min"], 0.0)
        self.assertAlmostEqual(all_lathe["vibration"]["median"], 1.5444, places=3)
        self.assertAlmostEqual(all_router["vibration"]["median"], 2.2086, places=3)
        self.assertAlmostEqual(all_lathe["operating_load"]["max"], 1.0367323663897816)
        self.assertAlmostEqual(all_router["operating_load"]["max"], 1.0407404691371334)

    def test_sensor_relationships_and_temporal_structure(self):
        lathe = self.summary["machines"][LATHE]
        router = self.summary["machines"][ROUTER]
        self.assertAlmostEqual(lathe["correlations"]["normal_rows"]["current"]["operating_load"], 0.871, places=2)
        self.assertAlmostEqual(lathe["correlations"]["normal_rows"]["temperature"]["current"], 0.756, places=2)
        self.assertAlmostEqual(router["correlations"]["normal_rows"]["current"]["operating_load"], 0.763, places=2)
        self.assertAlmostEqual(lathe["variance_decomposition"]["spindle_speed"]["eta_squared"], 0.890, places=2)
        self.assertAlmostEqual(router["variance_decomposition"]["spindle_speed"]["eta_squared"], 0.913, places=2)
        self.assertAlmostEqual(lathe["variance_decomposition"]["vibration"]["eta_squared"], 0.516, places=2)
        self.assertAlmostEqual(router["variance_decomposition"]["vibration"]["eta_squared"], 0.565, places=2)
        self.assertAlmostEqual(lathe["lag1_autocorrelation_normal"]["vibration"]["r"], 0.652, places=2)
        self.assertAlmostEqual(router["lag1_autocorrelation_normal"]["vibration"]["r"], 0.670, places=2)
        self.assertAlmostEqual(lathe["lag1_autocorrelation_normal"]["spindle_speed"]["r"], 0.997, places=2)
        self.assertEqual(lathe["lag1_autocorrelation_normal"]["vibration"]["adjacent_pairs"], 9_126)
        self.assertEqual(router["lag1_autocorrelation_normal"]["vibration"]["adjacent_pairs"], 9_689)

    def test_single_event_type_sensor_effects(self):
        lathe = self.summary["machines"][LATHE]["single_event_type_effects"]
        router = self.summary["machines"][ROUTER]["single_event_type_effects"]
        self.assertEqual(lathe["increased_vibration"]["sample_count"], 523)
        self.assertEqual(lathe["temperature_anomaly"]["sample_count"], 452)
        self.assertEqual(lathe["increased_current"]["sample_count"], 534)
        self.assertEqual(lathe["multi_sensor_fault"]["sample_count"], 397)
        self.assertEqual(router["increased_vibration"]["sample_count"], 547)
        self.assertEqual(router["temperature_anomaly"]["sample_count"], 411)
        self.assertEqual(router["increased_current"]["sample_count"], 141)
        self.assertEqual(router["multi_sensor_fault"]["sample_count"], 375)
        self.assertAlmostEqual(
            lathe["increased_vibration"]["sensors"]["vibration"]["standardized_mean_diff"], 4.18, places=2)
        self.assertAlmostEqual(
            lathe["increased_current"]["sensors"]["current"]["standardized_mean_diff"], 1.48, places=2)
        self.assertAlmostEqual(
            router["temperature_anomaly"]["sensors"]["temperature"]["standardized_mean_diff"], 1.23, places=2)
        self.assertAlmostEqual(
            router["increased_current"]["sensors"]["current"]["standardized_mean_diff"], 1.67, places=2)
        self.assertAlmostEqual(
            router["increased_vibration"]["sensors"]["vibration"]["standardized_mean_diff"], 0.90, places=2)

    def test_regime_change_runs(self):
        runs = self.summary["regime_runs"]
        self.assertEqual(len(runs), 16)
        self.assertEqual({r["sample_count"] for r in runs}, {45})
        self.assertEqual(sum(r["sample_count"] for r in runs), 720)
        self.assertTrue(all(r["active_sample_count"] == 0 for r in runs))
        lathe = self.summary["machines"][LATHE]["regime_change"]
        router = self.summary["machines"][ROUTER]["regime_change"]
        self.assertEqual(lathe["row_count"], 360)
        self.assertEqual(router["row_count"], 360)
        self.assertEqual(lathe["run_count"], 8)
        self.assertEqual(router["run_count"], 8)
        self.assertEqual(lathe["session_ids"], [2, 12, 14, 17, 22, 23, 28, 35])
        self.assertEqual(router["session_ids"], [2, 8, 18, 24, 32, 33, 40, 41])
        self.assertEqual(lathe["active_sample_count"], 0)
        self.assertEqual(router["active_sample_count"], 0)
        self.assertEqual(lathe["is_anomaly_sample_count"], 0)
        self.assertEqual(router["is_anomaly_sample_count"], 0)
        self.assertEqual(lathe["event_sessions_overlap"], [])
        self.assertEqual(router["event_sessions_overlap"], [])
        self.assertAlmostEqual(lathe["vs_normal"]["spindle_speed"]["normal_mean"], 1201.6096, places=3)
        self.assertAlmostEqual(lathe["vs_normal"]["spindle_speed"]["regime_mean"], 1613.3482, places=3)
        self.assertAlmostEqual(lathe["vs_normal"]["vibration"]["standardized_mean_diff"], 0.61, places=2)
        self.assertEqual(lathe["runs_above_normal_mean"]["spindle_speed"], 6)
        self.assertEqual(lathe["runs_below_normal_mean"]["spindle_speed"], 2)

    def test_unusual_values_preserved(self):
        records = self.summary["unusual_records"]
        self.assertEqual(len(records), 323)
        load_records = [r for r in records if r["flag"] == "operating_load_above_one"]
        zero_records = [r for r in records if r["flag"] == "vibration_zero"]
        self.assertEqual(len(load_records), 319)
        self.assertEqual(len(zero_records), 4)
        self.assertEqual(sorted(r["source_line"] for r in zero_records), [6403, 6443, 9317, 16979])
        self.assertTrue(all(not r["is_active"] for r in zero_records))
        self.assertEqual([r["condition_label"] for r in zero_records],
                         ["normal", "normal", "normal", "normal_regime_change"])
        self.assertTrue(all(not r["is_active"] for r in zero_records))

        lathe = self.summary["machines"][LATHE]["unusual_values"]
        router = self.summary["machines"][ROUTER]["unusual_values"]
        self.assertEqual(lathe["operating_load_above_one"]["count"], 110)
        self.assertEqual(router["operating_load_above_one"]["count"], 209)
        self.assertEqual(lathe["operating_load_above_one"]["active_count"], 53)
        self.assertEqual(router["operating_load_above_one"]["active_count"], 7)
        self.assertEqual(lathe["operating_load_above_one"]["by_condition_label"],
                         {"normal": 48, "normal_regime_change": 9, "temperature_anomaly": 53})
        self.assertEqual(router["operating_load_above_one"]["by_condition_label"],
                         {"increased_vibration": 7, "normal": 181, "normal_regime_change": 21})
        self.assertEqual(lathe["operating_load_above_one"]["session_sample_counts"],
                         {"9": 5, "12": 14, "14": 28, "25": 62, "37": 1})
        self.assertEqual(router["operating_load_above_one"]["session_sample_counts"],
                         {"0": 4, "1": 27, "9": 8, "19": 36, "24": 65, "26": 24, "37": 9, "39": 36})
        self.assertEqual(lathe["vibration_zero"]["count"], 3)
        self.assertEqual(router["vibration_zero"]["count"], 1)
        self.assertEqual(router["vibration_zero"]["by_condition_label"], {"normal_regime_change": 1})

        # Unusual rows stay in all aggregates, and removing them changes means only slightly.
        self.assertEqual(self.summary["machines"][LATHE]["sensor_summary"]["all"]["operating_load"]["n"], 12_000)
        self.assertEqual(self.summary["machines"][LATHE]["sensor_summary"]["all"]["vibration"]["min"], 0.0)
        changes = [
            abs(v["percent_change"])
            for machine in (lathe, router)
            for v in machine["sensitivity_removing_flagged_rows"].values()
        ]
        self.assertLessEqual(max(changes), 1.25)
        self.assertAlmostEqual(router["sensitivity_removing_flagged_rows"]["operating_load"]["percent_change"],
                               -1.2415, places=2)

    def test_figures_and_output_files(self):
        expected_figures = {
            "fig1_sensor_distributions.svg", "fig2_session_overview.svg", "fig3_event_timeline.svg",
            "fig4_state_profiles.svg", "fig5_event_type_effects.svg", "fig6_machine_comparison.svg",
        }
        self.assertEqual({p.name for p in self.figures_dir.glob("*.svg")}, expected_figures)
        for figure in sorted(self.figures_dir.glob("*.svg")):
            text = figure.read_text(encoding="utf-8")
            root = ET.fromstring(text)
            self.assertTrue(root.tag.endswith("svg"))
            self.assertNotIn("nan", text.lower())
        summary = json.loads((self.analysis_dir / "phase2_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary, self.summary)
        self.assertEqual(len(list(self.analysis_dir.glob("*.csv"))), 7)


if __name__ == "__main__":
    unittest.main()
