import unittest

from machine_intelligence import stats
from machine_intelligence.baselines import (
    BaselineError,
    build_baseline_summary,
    calibrate_threshold,
    classification_metrics,
    collect_eval_events,
    evaluate_predictions,
    event_detection_rows,
    find_false_positive_episodes,
    fit_machine_model,
    flatten_blocks,
    score_rolling_sensor_scores,
    score_static_sensor_scores,
    split_sessions_into_blocks,
    split_train_eval_blocks,
    summarize_events,
    training_flag_diagnostic,
    max_sensor_score,
)
from tests.phase2_helpers import LATHE, analysis_input, sample

EV1 = f"{LATHE}-EV001"
EV2 = f"{LATHE}-EV002"


def _event_row(index: int, event_id: str = EV1, fault_type: str = "temperature_anomaly", **kwargs):
    return sample(
        index=index,
        condition_label=fault_type,
        event_ids=[event_id],
        fault_types=[fault_type],
        **kwargs,
    )


def _model_rows(change_labels: bool = False) -> list[dict[str, object]]:
    rows = []
    for sid in range(4):
        for local in range(12):
            sensors = {
                "spindle_speed": 1000.0 + sid * 13.0 + local * 0.7,
                "vibration": 1.0 + sid * 0.08 + local * 0.012,
                "temperature": 30.0 + sid * 1.1 + local * 0.03,
                "current": 8.0 + sid * 0.15 + local * 0.02,
                "operating_load": 0.5 + sid * 0.02 + local * 0.003,
            }
            active = change_labels and sid == 2 and 2 <= local <= 5
            rows.append(sample(
                session_id=sid,
                index=sid * 100 + local,
                source_line=10 + sid * 12 + local,
                sensors=sensors,
                condition_label="temperature_anomaly" if active else "normal",
                event_ids=[EV1] if active else None,
                fault_types=["temperature_anomaly"] if active else None,
            ))
    return rows


class BaselineMethodTests(unittest.TestCase):
    def test_split_is_chronological_session_based_and_never_divides_a_session(self):
        rows = [sample(session_id=0, index=0), sample(session_id=0, index=1),
                sample(session_id=1, index=100), sample(session_id=2, index=200)]
        blocks = split_sessions_into_blocks(rows)
        self.assertEqual([key for key, _ in blocks], [f"{LATHE}:0", f"{LATHE}:1", f"{LATHE}:2"])
        train, evaluate = split_train_eval_blocks(blocks)
        self.assertEqual([key for key, _ in train], [f"{LATHE}:0"])
        self.assertEqual([key for key, _ in evaluate], [f"{LATHE}:1", f"{LATHE}:2"])
        self.assertEqual(len(flatten_blocks(train)) + len(flatten_blocks(evaluate)), len(rows))
        with self.assertRaises(BaselineError):
            split_train_eval_blocks(blocks[:1])

    def test_fit_and_static_scores_use_sensor_values_only(self):
        rows = _model_rows()
        model_a = fit_machine_model(LATHE, rows)
        changed = [dict(row) for row in rows]
        for row in changed:
            row["condition_label"] = "normal_regime_change"
            row["is_active"] = False
            row["active_event_count"] = 0
            row["active_event_ids"] = []
            row["active_fault_types"] = []
        model_b = fit_machine_model(LATHE, changed)
        self.assertEqual(model_a, model_b)
        values = [float(row["vibration"]) for row in rows]
        expected_mean = stats.mean(values)
        expected_sd = stats.sample_sd(values, expected_mean)
        expected_median = stats.median(values)
        expected_mad = 1.4826 * stats.median([abs(v - expected_median) for v in values])
        self.assertAlmostEqual(model_a.zscore["vibration"].location, expected_mean)
        self.assertAlmostEqual(model_a.zscore["vibration"].scale, expected_sd)
        self.assertAlmostEqual(model_a.robust["vibration"].location, expected_median)
        self.assertAlmostEqual(model_a.robust["vibration"].scale, expected_mad)
        static = score_static_sensor_scores([rows[0]], model_a.zscore)[0]
        self.assertAlmostEqual(static["vibration"], abs(values[0] - expected_mean) / expected_sd)
        self.assertEqual(max_sensor_score(static), max(static.values()))

    def test_rolling_scores_are_causal_and_reset_at_session_boundaries(self):
        rows = _model_rows()
        model = fit_machine_model(LATHE, rows)
        block_a = [
            sample(index=0, sensors={"vibration": 1.0}),
            sample(index=1, sensors={"vibration": 1.1}),
            sample(index=2, sensors={"vibration": 1.2}),
            sample(index=3, sensors={"vibration": 20.0}),
        ]
        block_b = [
            sample(session_id=1, index=100, sensors={"vibration": 1.0}),
            sample(session_id=1, index=101, sensors={"vibration": 1.1}),
        ]
        altered_a = [dict(row) for row in block_a]
        altered_a[-1]["vibration"] = 100.0
        original = score_rolling_sensor_scores([("A", block_a), ("B", block_b)], model.robust,
                                               window=2, min_history=2)
        altered = score_rolling_sensor_scores([("A", altered_a), ("B", block_b)], model.robust,
                                              window=2, min_history=2)
        # Earlier rows cannot use a later sample as history.
        for index in (0, 1, 2):
            self.assertEqual(original[index], altered[index])
        # The second session starts from the training fallback, not the last values of the first session.
        fallback = score_static_sensor_scores([block_b[0]], model.robust)[0]
        self.assertEqual(original[4], fallback)
        self.assertEqual(original[4], altered[4])
        self.assertEqual(original[5], altered[5])
        self.assertEqual(len(original), 6)

    def test_threshold_uses_training_scores_and_reports_actual_rate(self):
        scores = [float(value) for value in range(1, 11)]
        result = calibrate_threshold(scores, 0.2)
        self.assertAlmostEqual(result["score_quantile"], 0.8)
        self.assertAlmostEqual(result["threshold"], 8.2)
        self.assertEqual(result["training_flagged_rows"], 2)
        self.assertAlmostEqual(result["training_flagged_percentage"], 20.0)
        with self.assertRaises(ValueError):
            calibrate_threshold(scores, 0.0)
        with self.assertRaises(ValueError):
            calibrate_threshold(scores, 1.0)
        with self.assertRaises(BaselineError):
            calibrate_threshold([], 0.05)

    def test_training_flag_diagnostic_counts_categories_and_percentages(self):
        rows = [
            _event_row(index=0, event_id=EV1),
            _event_row(index=1, event_id=EV1),
            sample(index=2, source_line=3),
            sample(index=3, source_line=4),
            sample(index=4, source_line=5, condition_label="normal_regime_change"),
        ]
        flags = [True, False, True, False, True]
        diagnostic = training_flag_diagnostic(LATHE, "robust_mad", rows, flags, 2.5, 0.05)
        self.assertEqual(diagnostic["machine_id"], LATHE)
        self.assertEqual(diagnostic["method"], "robust_mad")
        self.assertEqual(diagnostic["train_alarm_rate"], 0.05)
        self.assertEqual(diagnostic["threshold"], 2.5)
        self.assertEqual(diagnostic["training_rows"], 5)
        self.assertEqual(diagnostic["flagged_training_rows"], 3)
        self.assertAlmostEqual(diagnostic["flagged_training_percentage"], 60.0)
        self.assertEqual(diagnostic["active_event_rows_total"], 2)
        self.assertEqual(diagnostic["active_event_rows_flagged"], 1)
        self.assertAlmostEqual(diagnostic["active_event_flagged_percentage_of_flagged_rows"], 100.0 / 3.0)
        self.assertAlmostEqual(diagnostic["active_event_flagged_percentage_of_category_rows"], 50.0)
        self.assertEqual(diagnostic["normal_rows_total"], 2)
        self.assertEqual(diagnostic["normal_rows_flagged"], 1)
        self.assertAlmostEqual(diagnostic["normal_flagged_percentage_of_flagged_rows"], 100.0 / 3.0)
        self.assertAlmostEqual(diagnostic["normal_flagged_percentage_of_category_rows"], 50.0)
        self.assertEqual(diagnostic["normal_regime_change_rows_total"], 1)
        self.assertEqual(diagnostic["normal_regime_change_rows_flagged"], 1)
        self.assertAlmostEqual(
            diagnostic["normal_regime_change_flagged_percentage_of_flagged_rows"], 100.0 / 3.0
        )
        self.assertAlmostEqual(
            diagnostic["normal_regime_change_flagged_percentage_of_category_rows"], 100.0
        )

        none = training_flag_diagnostic(LATHE, "robust_mad", rows, [False] * len(rows), 2.5)
        self.assertEqual(none["flagged_training_rows"], 0)
        self.assertEqual(none["flagged_training_percentage"], 0.0)
        self.assertEqual(none["active_event_flagged_percentage_of_category_rows"], 0.0)
        self.assertIsNone(none["active_event_flagged_percentage_of_flagged_rows"])

        bad_rows = [sample(index=0)]
        bad_rows[0]["condition_label"] = "other"
        with self.assertRaises(BaselineError):
            training_flag_diagnostic(LATHE, "robust_mad", bad_rows, [False], 2.5)
        with self.assertRaises(ValueError):
            training_flag_diagnostic(LATHE, "robust_mad", rows, [True], 2.5)

    def test_classification_metrics_handles_defined_and_undefined_cases(self):
        metrics = classification_metrics(
            [True, True, True, False, False, False, False, False],
            [True, False, True, True, False, False, False, False],
        )
        self.assertEqual(metrics["true_positive"], 2)
        self.assertEqual(metrics["false_positive"], 1)
        self.assertEqual(metrics["false_negative"], 1)
        self.assertEqual(metrics["true_negative"], 4)
        self.assertAlmostEqual(metrics["precision"], 2 / 3)
        self.assertAlmostEqual(metrics["recall"], 2 / 3)
        self.assertAlmostEqual(metrics["f1_score"], 2 / 3)
        self.assertAlmostEqual(metrics["false_positive_rate"], 1 / 5)
        no_flags = classification_metrics([True, False, False], [False, False, False])
        self.assertIsNone(no_flags["precision"])
        self.assertEqual(no_flags["recall"], 0.0)
        self.assertIsNone(no_flags["f1_score"])
        self.assertEqual(no_flags["false_positive_rate"], 0.0)
        no_active = classification_metrics([False, False], [False, False])
        self.assertIsNone(no_active["recall"])
        self.assertIsNone(no_active["f1_score"])
        with self.assertRaises(ValueError):
            classification_metrics([True], [True, False])

    def test_false_positive_episodes_merge_only_within_a_session_and_ignore_active_rows(self):
        rows = [
            sample(index=0, source_line=1),
            sample(index=5, source_line=2),
            sample(index=20, source_line=3),
            _event_row(index=8, source_line=4),
            sample(session_id=1, index=100, source_line=5),
        ]
        flags = [True, True, True, True, True]
        episodes = find_false_positive_episodes(LATHE, "robust_mad", rows, flags)
        self.assertEqual(len(episodes), 3)
        self.assertEqual([e["row_count"] for e in episodes], [2, 1, 1])
        self.assertEqual([e["session_id"] for e in episodes], [0, 0, 1])
        self.assertEqual(episodes[0]["duration_seconds"], 5.0)
        self.assertEqual(episodes[0]["start_source_line"], 1)
        self.assertEqual(episodes[0]["end_source_line"], 2)

    def test_event_detection_counts_any_flagged_sample_and_latency_with_overlap(self):
        rows = [
            sample(index=0),
            _event_row(index=1, event_id=EV1, fault_type="temperature_anomaly"),
            sample(index=2, condition_label="temperature_anomaly",
                   event_ids=[EV1, EV2], fault_types=["temperature_anomaly", "increased_current"]),
            _event_row(index=3, event_id=EV2, fault_type="increased_current"),
            sample(index=4),
        ]
        events = collect_eval_events(rows)
        self.assertEqual([e["event_id"] for e in events], [EV1, EV2])
        self.assertEqual([e["sample_count"] for e in events], [2, 2])
        self.assertEqual([e["overlap_sample_count"] for e in events], [1, 1])
        rows_one_hit = event_detection_rows(LATHE, "robust_mad", rows, events, [False, False, True, False, False])
        self.assertTrue(all(row["detected"] for row in rows_one_hit))
        self.assertEqual(rows_one_hit[0]["detection_latency_seconds"], 1.0)
        self.assertEqual(rows_one_hit[1]["detection_latency_seconds"], 0.0)
        summary = summarize_events(events, rows_one_hit)
        self.assertEqual(summary["detected_event_count"], 2)
        self.assertEqual(summary["event_recall"], 1.0)
        self.assertEqual(summary["detected_by_fault_type"]["temperature_anomaly"]["detected_event_count"], 1)
        self.assertEqual(summary["detected_by_fault_type"]["increased_current"]["detected_event_count"], 1)

        rows_second_only = event_detection_rows(LATHE, "robust_mad", rows, events,
                                                [False, False, False, True, False])
        self.assertFalse(rows_second_only[0]["detected"])
        self.assertTrue(rows_second_only[1]["detected"])
        self.assertEqual(rows_second_only[1]["detection_latency_seconds"], 1.0)
        summary_second = summarize_events(events, rows_second_only)
        self.assertEqual(summary_second["event_recall"], 0.5)
        self.assertEqual(summary_second["missed_event_ids"], [EV1])

    def test_evaluation_keeps_normal_and_normal_regime_change_separate(self):
        rows = [
            sample(index=0, source_line=1),
            sample(index=1, source_line=2, condition_label="normal_regime_change"),
            _event_row(index=2, source_line=3),
        ]
        metrics, _per_event, episodes, sensor_counts = evaluate_predictions(
            LATHE, "robust_mad", rows, [True, True, True], [["vibration"]] * 3, []
        )
        self.assertEqual(metrics["confusion"]["true_positive"], 1)
        self.assertEqual(metrics["confusion"]["false_positive"], 2)
        self.assertEqual(metrics["normal_false_positives"], 1)
        self.assertEqual(metrics["regime_change_false_positives"], 1)
        self.assertEqual(metrics["normal_false_positive_rate"], 1.0)
        self.assertEqual(metrics["regime_change_false_positive_rate"], 1.0)
        self.assertEqual(metrics["false_positive_rate"], 1.0)
        self.assertEqual(len(episodes), 1)  # both non-active false positives are in one session
        self.assertEqual(episodes[0]["row_count"], 2)
        vibration_counts = next(row for row in sensor_counts if row["sensor"] == "vibration")
        self.assertEqual(vibration_counts["flagged_total_rows"], 3)

    def test_events_may_not_cross_training_and_evaluation_sessions(self):
        rows = [
            _event_row(session_id=0, index=0, source_line=1),
            _event_row(session_id=1, index=100, source_line=2),
        ]
        with self.assertRaises(BaselineError):
            build_baseline_summary(analysis_input({LATHE: rows}))


class BaselineLeakageTests(unittest.TestCase):
    def test_labels_do_not_change_fit_threshold_scores_or_flags(self):
        plain = build_baseline_summary(
            analysis_input({LATHE: _model_rows(change_labels=False)}),
            include_evaluation_flags=True,
        )
        labeled = build_baseline_summary(
            analysis_input({LATHE: _model_rows(change_labels=True)}),
            include_evaluation_flags=True,
        )
        self.assertEqual(plain["models"], labeled["models"])
        self.assertEqual(plain["thresholds"], labeled["thresholds"])
        self.assertEqual(plain["split"]["machines"][LATHE]["train_row_count"],
                         labeled["split"]["machines"][LATHE]["train_row_count"])
        for row_plain, row_labeled in zip(plain["evaluation_flags"], labeled["evaluation_flags"]):
            for method in ("global_zscore", "robust_mad", "rolling_robust"):
                self.assertEqual(row_plain[f"score_{method}"], row_labeled[f"score_{method}"])
                self.assertEqual(row_plain[f"flagged_{method}"], row_labeled[f"flagged_{method}"])
                self.assertEqual(row_plain[f"triggered_sensors_{method}"],
                                 row_labeled[f"triggered_sensors_{method}"])
        # Labels are used only for evaluation and the post-fitting diagnostic here;
        # the labeled dataset has active event rows in evaluation.
        self.assertGreater(labeled["metrics"][LATHE]["robust_mad"]["eval_active_row_count"],
                           plain["metrics"][LATHE]["robust_mad"]["eval_active_row_count"])

    def test_training_diagnostic_uses_labels_without_changing_models_thresholds_scores_or_flags(self):
        base_rows = _model_rows(change_labels=False)
        relabeled_rows: list[dict[str, object]] = []
        for position, row in enumerate(base_rows):
            new_row = dict(row)
            if position < 24:  # sessions 0 and 1 are the training set
                if position % 2 == 0:
                    new_row.update(
                        condition_label="temperature_anomaly",
                        is_active=True,
                        active_event_count=1,
                        active_event_ids=[EV1],
                        active_fault_types=["temperature_anomaly"],
                        fault_temperature_anomaly=1,
                    )
                else:
                    new_row.update(
                        condition_label="normal_regime_change",
                        is_active=False,
                        active_event_count=0,
                        active_event_ids=[],
                        active_fault_types=[],
                        fault_temperature_anomaly=0,
                    )
            relabeled_rows.append(new_row)

        base = build_baseline_summary(
            analysis_input({LATHE: base_rows}),
            include_evaluation_flags=True,
        )
        relabeled = build_baseline_summary(
            analysis_input({LATHE: relabeled_rows}),
            include_evaluation_flags=True,
        )
        self.assertEqual(base["models"], relabeled["models"])
        self.assertEqual(base["thresholds"], relabeled["thresholds"])
        self.assertEqual(base["metrics"], relabeled["metrics"])
        self.assertEqual(base["per_event_detection"], relabeled["per_event_detection"])
        self.assertEqual(base["false_positive_episodes"], relabeled["false_positive_episodes"])
        self.assertEqual(base["threshold_sensitivity"], relabeled["threshold_sensitivity"])
        for left, right in zip(base["evaluation_flags"], relabeled["evaluation_flags"]):
            for method in ("global_zscore", "robust_mad", "rolling_robust"):
                self.assertEqual(left[f"score_{method}"], right[f"score_{method}"])
                self.assertEqual(left[f"flagged_{method}"], right[f"flagged_{method}"])
                self.assertEqual(left[f"triggered_sensors_{method}"], right[f"triggered_sensors_{method}"])
        for method in ("global_zscore", "robust_mad", "rolling_robust"):
            base_diag = next(row for row in base["training_flag_diagnostic"] if row["method"] == method)
            relabeled_diag = next(
                row for row in relabeled["training_flag_diagnostic"] if row["method"] == method
            )
            self.assertGreater(base_diag["flagged_training_rows"], 0)
            self.assertEqual(base_diag["active_event_rows_flagged"], 0)
            self.assertEqual(base_diag["normal_rows_flagged"], base_diag["flagged_training_rows"])
            self.assertEqual(base_diag["normal_regime_change_rows_flagged"], 0)
            self.assertEqual(relabeled_diag["flagged_training_rows"], base_diag["flagged_training_rows"])
            self.assertEqual(relabeled_diag["normal_rows_total"], 0)
            self.assertEqual(relabeled_diag["normal_rows_flagged"], 0)
            self.assertEqual(
                relabeled_diag["active_event_rows_flagged"]
                + relabeled_diag["normal_regime_change_rows_flagged"],
                relabeled_diag["flagged_training_rows"],
            )
            self.assertGreater(relabeled_diag["active_event_rows_total"], 0)

    def test_evaluation_sensor_values_do_not_change_training_models_or_thresholds(self):
        base_rows = _model_rows(change_labels=False)
        altered_rows = [dict(row) for row in base_rows]
        for row in altered_rows:
            if int(row["session_id"]) in (2, 3):
                row["temperature"] = float(row["temperature"]) + 25.0
                row["vibration"] = float(row["vibration"]) + 2.0
        base = build_baseline_summary(analysis_input({LATHE: base_rows}))
        altered = build_baseline_summary(analysis_input({LATHE: altered_rows}))
        self.assertEqual(base["models"], altered["models"])
        self.assertEqual(base["thresholds"], altered["thresholds"])


if __name__ == "__main__":
    unittest.main()
