import unittest

from machine_intelligence.behavior import BehaviorError, build_summary
from tests.phase2_helpers import LATHE, analysis_input, sample, two_session_lathe


class BehaviorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = build_summary(analysis_input({LATHE: two_session_lathe()}))

    def test_dataset_and_active_definition(self):
        dataset = self.summary["dataset"]
        self.assertEqual(dataset["row_count"], 12)
        self.assertEqual(dataset["active_row_count"], 3)
        self.assertAlmostEqual(dataset["active_percentage"], 25.0)
        self.assertEqual(dataset["session_count"], 2)
        self.assertEqual(dataset["event_count"], 2)
        self.assertEqual(dataset["machine_count"], 1)
        # Active rows are exactly the three event rows; regime-change rows are not active.
        machine = self.summary["machines"][LATHE]
        self.assertEqual(machine["row_count"], 12)
        self.assertEqual(machine["active_row_count"], 3)
        self.assertEqual(machine["normal_regime_change_row_count"], 3)
        self.assertEqual(machine["active_row_count"], 3)

    def test_session_metrics_and_gaps(self):
        sessions = self.summary["sessions"]
        self.assertEqual(len(sessions), 2)
        first, second = sessions
        self.assertEqual(first["session_key"], f"{LATHE}:0")
        self.assertEqual(first["sample_count"], 9)
        self.assertEqual(first["duration_seconds"], 8.0)
        self.assertEqual(first["active_sample_count"], 3)
        self.assertAlmostEqual(first["active_percentage"], 100.0 * 3 / 9)
        self.assertEqual(first["event_count"], 2)
        self.assertEqual(first["event_ids"], [f"{LATHE}-EV001", f"{LATHE}-EV002"])
        self.assertIsNone(first["gap_before_seconds"])
        self.assertEqual(second["session_key"], f"{LATHE}:1")
        self.assertEqual(second["sample_count"], 3)
        self.assertEqual(second["duration_seconds"], 2.0)
        self.assertEqual(second["active_sample_count"], 0)
        self.assertEqual(second["active_percentage"], 0.0)
        self.assertEqual(second["event_count"], 0)
        self.assertEqual(second["gap_before_seconds"], 292.0)
        # Sessions are kept separate across the gap; samples are never merged.
        self.assertLess(first["end_timestamp_ns"], second["start_timestamp_ns"])
        summary = self.summary["machines"][LATHE]["session_summary"]
        self.assertEqual(summary["sessions_by_event_count"], {"0": 1, "2": 1})
        self.assertEqual(summary["sessions_with_events"], 1)
        self.assertAlmostEqual(summary["sessions_with_events_percentage"], 50.0)
        self.assertAlmostEqual(summary["eventful_session_active_percentage"]["median"], 100.0 * 3 / 9)
        self.assertEqual(summary["gap_before_seconds"]["count"], 1)
        self.assertEqual(summary["gap_before_seconds"]["min"], 292.0)

    def test_events_overlap_inference_and_durations(self):
        events = {e["event_id"]: e for e in self.summary["events"]}
        self.assertEqual(set(events), {f"{LATHE}-EV001", f"{LATHE}-EV002"})
        ev1, ev2 = events[f"{LATHE}-EV001"], events[f"{LATHE}-EV002"]
        self.assertEqual(ev1["fault_type"], "temperature_anomaly")  # inferred from the overlap pair
        self.assertEqual(ev1["sample_count"], 2)
        self.assertEqual(ev1["duration_seconds"], 1.0)
        self.assertEqual(ev1["overlap_sample_count"], 2)
        self.assertEqual(ev1["solo_sample_count"], 0)
        self.assertTrue(ev1["always_overlapped"])
        self.assertEqual(ev1["start_offset_seconds"], 3.0)
        self.assertEqual(ev1["end_offset_seconds"], 4.0)
        self.assertEqual(ev2["fault_type"], "increased_current")
        self.assertEqual(ev2["sample_count"], 3)
        self.assertEqual(ev2["duration_seconds"], 2.0)
        self.assertEqual(ev2["overlap_sample_count"], 2)
        self.assertEqual(ev2["solo_sample_count"], 1)
        self.assertFalse(ev2["always_overlapped"])
        self.assertEqual(ev1["session_key"], f"{LATHE}:0")
        self.assertEqual(ev2["session_key"], f"{LATHE}:0")

        pairs = self.summary["overlap_pairs"]
        self.assertEqual(len(pairs), 1)
        pair = pairs[0]
        self.assertEqual((pair["event_id_a"], pair["event_id_b"]), (f"{LATHE}-EV001", f"{LATHE}-EV002"))
        self.assertEqual((pair["fault_type_a"], pair["fault_type_b"]),
                         ("temperature_anomaly", "increased_current"))
        self.assertEqual(pair["shared_sample_count"], 2)

        summary = self.summary["event_summary"]
        self.assertEqual(summary["event_sample_count_total"], 5)
        self.assertEqual(summary["active_rows_with_any_event"], 3)
        self.assertEqual(summary["double_event_rows"], 2)
        self.assertAlmostEqual(summary["overlap_share_of_active_percentage"], 200.0 / 3.0)
        self.assertAlmostEqual(summary["overlap_share_of_event_samples_percentage"], 40.0)
        self.assertEqual(summary["always_overlapped_events"], [f"{LATHE}-EV001"])
        self.assertEqual(summary["sessions_with_one_event"], 0)
        self.assertEqual(summary["sessions_with_two_events"], 1)
        self.assertEqual(summary["events_by_type"]["temperature_anomaly"], 1)
        self.assertEqual(summary["events_by_type"]["increased_current"], 1)
        self.assertEqual(summary["events_by_type"]["increased_vibration"], 0)

    def test_event_vs_non_event_sensor_comparison(self):
        machine = self.summary["machines"][LATHE]
        effects = machine["single_event_type_effects"]
        current = effects["increased_current"]
        self.assertEqual(current["sample_count"], 1)  # only the single-event row
        self.assertAlmostEqual(current["sensors"]["current"]["mean"], 10.0)
        self.assertAlmostEqual(current["sensors"]["current"]["normal_mean"], 8.1)
        self.assertAlmostEqual(current["sensors"]["current"]["mean_diff"], 1.9)
        self.assertIsNotNone(current["sensors"]["current"]["standardized_mean_diff"])
        self.assertEqual(effects["temperature_anomaly"]["sample_count"], 0)
        self.assertIsNone(effects["temperature_anomaly"]["sensors"]["temperature"])

        comparison = machine["state_comparisons"]["active"]
        self.assertEqual(comparison["vibration"]["n"], 3)
        self.assertAlmostEqual(comparison["vibration"]["mean"], (2.0 + 2.2 + 1.5) / 3.0)
        normal_mean = (1.0 + 1.2 + 1.1 + 1.0 + 1.0 + 0.0) / 6.0
        inactive_mean = (1.0 + 1.2 + 1.1 + 1.6 + 1.7 + 1.8 + 1.0 + 1.0 + 0.0) / 9.0
        self.assertAlmostEqual(comparison["vibration"]["mean_diff_vs_normal"], (2.0 + 2.2 + 1.5) / 3.0 - normal_mean)
        self.assertAlmostEqual(comparison["vibration"]["mean_diff_vs_inactive"],
                               (2.0 + 2.2 + 1.5) / 3.0 - inactive_mean)

    def test_regime_change_runs_stay_separate_and_inactive(self):
        machine = self.summary["machines"][LATHE]
        regime = machine["regime_change"]
        self.assertEqual(regime["row_count"], 3)
        self.assertEqual(regime["run_count"], 1)
        self.assertEqual(regime["run_sample_counts"], [3])
        self.assertEqual(regime["session_ids"], [0])
        self.assertEqual(regime["active_sample_count"], 0)
        self.assertEqual(regime["is_anomaly_sample_count"], 0)
        self.assertEqual(len(self.summary["regime_runs"]), 1)
        run = self.summary["regime_runs"][0]
        self.assertEqual(run["sample_count"], 3)
        self.assertEqual(run["duration_seconds"], 2.0)
        self.assertAlmostEqual(run["sensor_means"]["spindle_speed"], 1305.0)
        self.assertEqual(regime["vs_normal"]["spindle_speed"]["normal_mean"], 1001.0)
        self.assertAlmostEqual(regime["vs_normal"]["spindle_speed"]["mean_diff"], 304.0)
        self.assertEqual(regime["runs_above_normal_mean"]["spindle_speed"], 1)
        self.assertEqual(machine["sensor_summary"]["normal_regime_change"]["spindle_speed"]["n"], 3)

    def test_unusual_values_are_kept_and_sensitivity_is_reported(self):
        records = self.summary["unusual_records"]
        self.assertEqual([r["flag"] for r in records],
                         ["operating_load_above_one", "vibration_zero"])
        machine = self.summary["machines"][LATHE]
        unusual = machine["unusual_values"]
        self.assertEqual(unusual["operating_load_above_one"]["count"], 1)
        self.assertEqual(unusual["operating_load_above_one"]["max_value"], 1.02)
        self.assertEqual(unusual["vibration_zero"]["count"], 1)
        self.assertEqual(unusual["flagged_row_count"], 2)
        # Both flagged rows stay in every aggregate summary.
        self.assertEqual(machine["sensor_summary"]["all"]["vibration"]["n"], 12)
        self.assertEqual(machine["sensor_summary"]["all"]["vibration"]["min"], 0.0)
        self.assertEqual(machine["sensor_summary"]["all"]["operating_load"]["n"], 12)
        normal = machine["sensor_summary"]["normal"]
        self.assertEqual(normal["vibration"]["n"], 6)
        self.assertEqual(normal["vibration"]["min"], 0.0)
        sensitivity = unusual["sensitivity_removing_flagged_rows"]
        self.assertGreater(sensitivity["operating_load"]["mean_all"],
                           sensitivity["operating_load"]["mean_without_flagged_rows"])
        self.assertLess(sensitivity["operating_load"]["percent_change"], 0.0)

    def test_correlations_and_structure(self):
        machine = self.summary["machines"][LATHE]
        corr = machine["correlations"]["normal_rows"]
        for sensor in corr:
            self.assertEqual(corr[sensor][sensor], 1.0)
        self.assertEqual(set(machine["sensor_summary"]), {
            "all", "inactive", "normal", "normal_regime_change", "active",
            "active_single_event", "active_double_event",
        })
        self.assertEqual(machine["histograms"]["vibration"]["counts"].__len__(), 30)
        self.assertAlmostEqual(sum(machine["histograms"]["vibration"]["percent"]), 100.0)

    def test_non_contiguous_event_raises(self):
        event_id = f"{LATHE}-EV001"
        rows = [
            sample(index=0, condition_label="temperature_anomaly", event_ids=[event_id],
                   fault_types=["temperature_anomaly"]),
            sample(index=1),
            sample(index=2, condition_label="temperature_anomaly", event_ids=[event_id],
                   fault_types=["temperature_anomaly"]),
        ]
        with self.assertRaises(BehaviorError):
            build_summary(analysis_input({LATHE: rows}))

    def test_event_across_sessions_raises(self):
        event_id = f"{LATHE}-EV001"
        rows = [
            sample(index=0, condition_label="temperature_anomaly", event_ids=[event_id],
                   fault_types=["temperature_anomaly"]),
            sample(session_id=1, index=60, condition_label="temperature_anomaly", event_ids=[event_id],
                   fault_types=["temperature_anomaly"]),
        ]
        with self.assertRaises(BehaviorError):
            build_summary(analysis_input({LATHE: rows}))

    def test_conflicting_event_type_raises(self):
        event_id = f"{LATHE}-EV001"
        rows = [
            sample(index=0, condition_label="temperature_anomaly", event_ids=[event_id],
                   fault_types=["temperature_anomaly"]),
            sample(index=1, condition_label="increased_current", event_ids=[event_id],
                   fault_types=["increased_current"]),
        ]
        with self.assertRaises(BehaviorError):
            build_summary(analysis_input({LATHE: rows}))


if __name__ == "__main__":
    unittest.main()
