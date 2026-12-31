import csv
import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import machine_intelligence.dashboard_data as dd
from machine_intelligence.schema import SENSOR_COLUMNS

LATHE = "SIM-LATHE-001"
ROUTER = "SIM-ROUTER-001"


def _csv_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    return str(value)


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")


def _write_table(path, columns, rows):
    columns = list(columns)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            unexpected = set(row) - set(columns)
            if unexpected:
                raise AssertionError(f"Unexpected fixture columns: {sorted(unexpected)}")
            writer.writerow([_csv_value(row.get(column)) for column in columns])


def _write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(record, separators=(",", ":")) for record in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _sample(
    source_line,
    session_id,
    timestamp,
    *,
    condition_label="normal",
    is_active=False,
    active_event_count=0,
    event_id=None,
    vibration=1.5,
):
    event_ids = [event_id] if event_id else []
    fault_types = ["increased_vibration"] if event_id else []
    return {
        "source_line": source_line,
        "timestamp": timestamp,
        "machine_id": LATHE,
        "machine_type": "hardinge_lathe",
        "session_id": session_id,
        "session_key": f"{LATHE}:{session_id}",
        "spindle_speed": 1200.0 + source_line,
        "vibration": vibration,
        "temperature": 36.0 + source_line * 0.1,
        "current": 8.5 + source_line * 0.05,
        "operating_load": 0.6 + source_line * 0.001,
        "condition_label": condition_label,
        "is_anomaly": 1 if is_active else 0,
        "is_active": is_active,
        "active_event_count": active_event_count,
        "active_event_ids": event_ids,
        "active_fault_types": fault_types,
        "fault_increased_vibration": 1 if event_id else 0,
        "fault_temperature_anomaly": 0,
        "fault_increased_current": 0,
        "fault_multi_sensor_fault": 0,
        "data_source": "simulated",
    }


def _build_processed_and_analysis(root):
    processed = root / "data" / "processed"
    analysis = root / "data" / "analysis"

    _write_json(processed / "manifest.json", {
        "pipeline_version": "0.1.0",
        "schema_version": 1,
        "source": {
            "path": "data/raw/event_simulated_seed42.csv",
            "sha256": "abc123",
            "size_bytes": 1234,
            "row_count": 4,
        },
        "row_count": 4,
        "active_row_count": 1,
        "event_count": 1,
        "session_count": 2,
        "machine_count": 1,
        "active_definition": "active_event_count > 0",
        "session_key_format": "<machine_id>:<session_id>",
        "machines": [{
            "machine_id": LATHE,
            "machine_type": "hardinge_lathe",
            "row_count": 4,
            "session_count": 2,
            "active_row_count": 1,
            "event_count": 1,
            "processed_file": f"samples/{LATHE}.jsonl",
        }],
    })
    _write_json(processed / "validation_report.json", {
        "is_valid": True,
        "rows_read": 4,
        "rows_parsed": 4,
        "rows_with_errors": 0,
        "error_count": 0,
        "warning_count": 1,
        "errors_by_code": {},
        "warnings_by_code": {"vibration_zero": 1},
        "missing_values": {"required_empty_cells": 0, "missing_value_tokens": 0},
        "duplicates": {"exact_row_count": 0, "machine_timestamp_count": 0},
        "machine_summary": {
            LATHE: {"machine_type": "hardinge_lathe", "rows": 4, "sessions": 2,
                    "active_rows": 1, "events": 1}
        },
    })
    _write_table(processed / "sessions.csv", dd.PROCESSED_SESSION_COLUMNS, [
        {"machine_id": LATHE, "machine_type": "hardinge_lathe", "session_id": 0,
         "session_key": f"{LATHE}:0", "row_count": 2, "active_row_count": 0,
         "start_timestamp": "2026-01-05 08:00:00.000000000",
         "end_timestamp": "2026-01-05 08:00:01.000000000",
         "first_source_line": 2, "last_source_line": 3},
        {"machine_id": LATHE, "machine_type": "hardinge_lathe", "session_id": 1,
         "session_key": f"{LATHE}:1", "row_count": 2, "active_row_count": 1,
         "start_timestamp": "2026-01-05 08:05:00.000000000",
         "end_timestamp": "2026-01-05 08:05:01.000000000",
         "first_source_line": 5, "last_source_line": 6},
    ])
    _write_jsonl(processed / "samples" / f"{LATHE}.jsonl", [
        _sample(2, 0, "2026-01-05 08:00:00.000000000", vibration=0.0),
        _sample(3, 0, "2026-01-05 08:00:01.000000000"),
        _sample(5, 1, "2026-01-05 08:05:00.000000000", condition_label="increased_vibration",
                is_active=True, active_event_count=1, event_id=f"{LATHE}-EV001"),
        _sample(6, 1, "2026-01-05 08:05:01.000000000"),
    ])

    _write_json(analysis / "phase2_summary.json", {
        "analysis": {"data_status": "simulated"},
        "dataset": {
            "row_count": 4,
            "active_row_count": 1,
            "active_percentage": 25.0,
            "inactive_row_count": 3,
            "session_count": 2,
            "event_count": 1,
            "machine_count": 1,
            "machine_ids": [LATHE],
            "validation_warning_count": 1,
            "validation_warnings_by_code": {"vibration_zero": 1},
        },
    })
    _write_table(analysis / "sessions_analysis.csv", dd.ANALYSIS_SESSION_COLUMNS, [
        {"machine_id": LATHE, "machine_type": "hardinge_lathe", "session_id": 0,
         "session_key": f"{LATHE}:0", "start_timestamp": "2026-01-05 08:00:00.000000000",
         "end_timestamp": "2026-01-05 08:00:01.000000000", "sample_count": 2,
         "duration_seconds": 1.0, "active_sample_count": 0, "active_percentage": 0.0,
         "event_count": 0, "event_ids": "", "gap_before_seconds": ""},
        {"machine_id": LATHE, "machine_type": "hardinge_lathe", "session_id": 1,
         "session_key": f"{LATHE}:1", "start_timestamp": "2026-01-05 08:05:00.000000000",
         "end_timestamp": "2026-01-05 08:05:01.000000000", "sample_count": 2,
         "duration_seconds": 1.0, "active_sample_count": 1, "active_percentage": 50.0,
         "event_count": 1, "event_ids": f"{LATHE}-EV001", "gap_before_seconds": 298.0},
    ])
    summary_rows = []
    for session_id in (0, 1):
        for sensor in SENSOR_COLUMNS:
            summary_rows.append({
                "machine_id": LATHE, "session_id": session_id,
                "session_key": f"{LATHE}:{session_id}", "sensor": sensor,
                "n": 2, "mean": 1.0, "sd": 0.1, "min": 0.5, "p05": 0.6, "p25": 0.7,
                "median": 1.0, "p75": 1.2, "p95": 1.4, "max": 1.5, "iqr": 0.5,
            })
    _write_table(analysis / "session_sensor_summary.csv", dd.SESSION_SENSOR_COLUMNS, summary_rows)
    event_row = {
        "machine_id": LATHE,
        "event_id": f"{LATHE}-EV001",
        "fault_type": "increased_vibration",
        "session_id": 1,
        "session_key": f"{LATHE}:1",
        "start_timestamp": "2026-01-05 08:05:00.000000000",
        "end_timestamp": "2026-01-05 08:05:00.000000000",
        "start_offset_seconds": 0.0,
        "end_offset_seconds": 0.0,
        "sample_count": 1,
        "duration_seconds": 0.0,
        "overlap_sample_count": 0,
        "solo_sample_count": 1,
        "always_overlapped": False,
    }
    for sensor in SENSOR_COLUMNS:
        event_row[f"mean_{sensor}"] = 1.0
    _write_table(analysis / "events_analysis.csv", dd.EVENT_COLUMNS, [event_row])
    _write_table(analysis / "event_overlaps.csv", dd.OVERLAP_COLUMNS, [])
    regime_row = {
        "machine_id": LATHE, "session_id": 0, "session_key": f"{LATHE}:0", "run_index": 1,
        "start_timestamp": "2026-01-05 08:00:00.000000000",
        "end_timestamp": "2026-01-05 08:00:01.000000000",
        "start_offset_seconds": 0.0, "sample_count": 2, "duration_seconds": 1.0,
        "active_sample_count": 0,
    }
    for sensor in SENSOR_COLUMNS:
        regime_row[f"mean_{sensor}"] = 1.0
    _write_table(analysis / "regime_runs.csv", dd.REGIME_COLUMNS, [regime_row])
    _write_table(analysis / "unusual_records.csv", dd.UNUSUAL_COLUMNS, [{
        "flag": "vibration_zero", "machine_id": LATHE, "session_id": 0,
        "session_key": f"{LATHE}:0", "source_line": 2,
        "timestamp": "2026-01-05 08:00:00.000000000", "condition_label": "normal",
        "is_active": False, "active_event_count": 0, "operating_load": 0.602,
        "vibration": 0.0,
    }])
    _write_table(analysis / "sensor_summary.csv", [
        "machine_id", "group", "sensor", "n", "mean", "sd", "min", "p05", "p25",
        "median", "p75", "p95", "max", "iqr",
    ], [])

def _build_baselines(root):
    baselines = root / "data" / "baselines"
    _write_json(baselines / "phase3_summary.json", {
        "analysis": {
            "data_status": "simulated",
            "methods": [
                {"name": "global_zscore", "label": "Global z-score (simple baseline)"},
                {"name": "robust_mad", "label": "Robust median/MAD"},
                {"name": "rolling_robust", "label": "Causal rolling robust (30 s)"},
            ],
            "caveats": ["Simulated data only."],
        },
        "dataset": {
            "row_count": 4,
            "session_count": 2,
            "machine_count": 1,
            "machine_ids": [LATHE],
            "training_row_count": 2,
            "evaluation_row_count": 2,
            "train_session_fraction": 0.5,
            "primary_train_alarm_rate": 0.05,
            "sensitivity_train_alarm_rates": [0.01, 0.02, 0.05, 0.1],
        },
        "split": {"rule": "chronological first-floor-half sessions per machine"},
    })
    metric_rows = []
    threshold_rows = []
    sensitivity_rows = []
    diagnostic_rows = []
    sensor_rows = []
    event_rows = []
    for method in dd.PHASE3_METHODS:
        metric_rows.append({
            "machine_id": LATHE, "method": method, "train_alarm_rate": 0.05,
            "threshold": 2.0, "flagged_record_count": 1, "precision": 0.5,
            "recall": 0.5, "f1_score": 0.5, "false_positive_rate": 0.25,
            "detected_events": 1, "missed_events": 0, "event_recall": 1.0,
            "false_positive_episodes": 1, "latency_median_seconds": 0.0,
        })
        threshold_rows.append({
            "machine_id": LATHE, "method": method, "train_alarm_rate": 0.05,
            "score_quantile": 0.95, "threshold": 2.0, "training_rows": 2,
            "training_flagged_rows": 1, "training_flagged_percentage": 50.0,
        })
        for budget in (0.01, 0.05):
            sensitivity_rows.append({
                "machine_id": LATHE, "method": method, "train_alarm_rate": budget,
                "threshold": 3.0 if budget == 0.01 else 2.0,
                "flagged_record_count": 1, "precision": 0.5, "recall": 0.5,
                "f1_score": 0.5, "false_positive_rate": 0.25, "detected_events": 1,
                "event_recall": 1.0, "false_positive_episodes": 1,
            })
        diagnostic_rows.append({
            "machine_id": LATHE, "method": method, "train_alarm_rate": 0.05,
            "threshold": 2.0, "training_rows": 2, "flagged_training_rows": 1,
            "flagged_training_percentage": 50.0,
        })
        sensor_rows.append({
            "machine_id": LATHE, "method": method, "sensor": "spindle_speed",
            "flagged_active_rows": 0, "flagged_non_active_rows": 0, "flagged_total_rows": 0,
        })
        event_rows.append({
            "method": method, "machine_id": LATHE, "event_id": f"{LATHE}-EV001",
            "fault_type": "increased_vibration", "session_id": 1,
            "session_key": f"{LATHE}:1", "start_timestamp": "2026-01-05 08:05:00.000000000",
            "end_timestamp": "2026-01-05 08:05:00.000000000", "sample_count": 1,
            "detected": method != "global_zscore", "flagged_event_samples": 1,
            "flagged_event_sample_percentage": 100.0, "detection_latency_seconds": 0.0,
        })
    _write_table(baselines / "method_metrics.csv", dd.BASELINE_METRIC_COLUMNS, metric_rows)
    _write_table(baselines / "baseline_thresholds.csv", dd.BASELINE_THRESHOLD_COLUMNS,
                 threshold_rows)
    _write_table(baselines / "threshold_sensitivity.csv", dd.SENSITIVITY_COLUMNS,
                 sensitivity_rows)
    _write_table(baselines / "training_flag_diagnostic.csv", dd.DIAGNOSTIC_COLUMNS,
                 diagnostic_rows)
    _write_table(baselines / "sensor_flag_counts.csv", dd.SENSOR_FLAG_COLUMNS, sensor_rows)
    _write_table(baselines / "per_event_detection.csv", dd.BASE_PER_EVENT_COLUMNS, event_rows)
    _write_table(baselines / "false_positive_episodes.csv", dd.BASE_EPISODE_COLUMNS, [{
        "method": "global_zscore", "machine_id": LATHE, "session_id": 1,
        "session_key": f"{LATHE}:1", "start_timestamp": "2026-01-05 08:05:01.000000000",
        "end_timestamp": "2026-01-05 08:05:01.000000000", "row_count": 1,
        "duration_seconds": 0.0,
    }])
    _write_table(baselines / "split_sessions.csv", dd.SPLIT_SESSION_COLUMNS, [
        {"machine_id": LATHE, "machine_type": "hardinge_lathe", "session_id": 0,
         "session_key": f"{LATHE}:0", "split": "train",
         "start_timestamp": "2026-01-05 08:00:00.000000000",
         "end_timestamp": "2026-01-05 08:00:01.000000000", "row_count": 2,
         "active_row_count": 0, "event_count": 0, "event_ids": ""},
        {"machine_id": LATHE, "machine_type": "hardinge_lathe", "session_id": 1,
         "session_key": f"{LATHE}:1", "split": "eval",
         "start_timestamp": "2026-01-05 08:05:00.000000000",
         "end_timestamp": "2026-01-05 08:05:01.000000000", "row_count": 2,
         "active_row_count": 1, "event_count": 1, "event_ids": f"{LATHE}-EV001"},
    ])
    flag_columns = list(dd.EVAL_FLAG_BASE_COLUMNS)
    for method in dd.PHASE3_METHODS:
        flag_columns += [f"score_{method}", f"flagged_{method}", f"triggered_sensors_{method}"]
    flag_rows = []
    for source_line, flagged in ((5, True), (6, False)):
        row = {
            "machine_id": LATHE, "session_id": 1, "session_key": f"{LATHE}:1",
            "source_line": source_line,
        }
        for index, method in enumerate(dd.PHASE3_METHODS):
            row[f"score_{method}"] = 3.0 - index if flagged else 1.0
            row[f"flagged_{method}"] = flagged if index == 0 else False
            row[f"triggered_sensors_{method}"] = "vibration" if flagged and index == 0 else ""
        flag_rows.append(row)
    _write_table(baselines / "evaluation_flags.csv", flag_columns, flag_rows)
    _write_table(baselines / "baseline_models.csv", (
        "machine_id", "method", "sensor", "location", "scale", "scale_type", "raw_mad",
    ), [])


def _build_ml(root):
    ml = root / "data" / "ml"
    _write_json(ml / "phase4_summary.json", {
        "analysis": {
            "data_status": "simulated",
            "methods": [
                {"name": "pca_reconstruction", "label": "PCA reconstruction error"},
                {"name": "isolation_forest", "label": "Isolation Forest"},
                {"name": "knn_distance", "label": "kNN distance"},
            ],
            "phase3_reference_methods": [
                {"name": "global_zscore", "label": "Global z-score (simple baseline)"},
                {"name": "robust_mad", "label": "Robust median/MAD"},
                {"name": "rolling_robust", "label": "Causal rolling robust (30 s)"},
            ],
            "caveats": ["Simulated data only."],
        },
        "dataset": {
            "row_count": 4,
            "session_count": 2,
            "machine_count": 1,
            "machine_ids": [LATHE],
            "training_row_count": 2,
            "evaluation_row_count": 2,
            "primary_train_alarm_rate": 0.05,
            "sensitivity_train_alarm_rates": [0.01, 0.02, 0.05, 0.1],
            "feature_count": 10,
        },
        "improvement_rule": "Strict improvement rule.",
        "improvement_checks": [
            {"machine_id": LATHE, "ml_method": "pca_reconstruction",
             "phase3_method": "global_zscore", "strict_improvement": True},
            {"machine_id": LATHE, "ml_method": "isolation_forest",
             "phase3_method": "global_zscore", "strict_improvement": False},
        ],
    })
    all_methods = dd.PHASE3_METHODS + dd.PHASE4_METHODS
    comparison_metrics = []
    comparison_thresholds = []
    comparison_sensitivity = []
    comparison_events = []
    for method in all_methods:
        source_phase = 3 if method in dd.PHASE3_METHODS else 4
        comparison_metrics.append({
            "machine_id": LATHE, "method": method, "source_phase": source_phase,
            "train_alarm_rate": 0.05, "threshold": 2.0, "flagged_record_count": 1,
            "precision": 0.5, "recall": 0.5, "f1_score": 0.5,
            "false_positive_rate": 0.25, "detected_events": 1, "missed_events": 0,
            "event_recall": 1.0, "false_positive_episodes": 1, "latency_median_seconds": 0.0,
        })
        comparison_thresholds.append({
            "machine_id": LATHE, "method": method, "source_phase": source_phase,
            "train_alarm_rate": 0.05, "score_quantile": 0.95, "threshold": 2.0,
            "training_rows": 2, "training_flagged_rows": 1,
            "training_flagged_percentage": 50.0,
        })
        for budget in (0.01, 0.05):
            comparison_sensitivity.append({
                "machine_id": LATHE, "method": method, "source_phase": source_phase,
                "train_alarm_rate": budget, "threshold": 3.0 if budget == 0.01 else 2.0,
                "flagged_record_count": 1, "precision": 0.5, "recall": 0.5,
                "f1_score": 0.5, "false_positive_rate": 0.25, "detected_events": 1,
                "event_recall": 1.0, "false_positive_episodes": 1,
            })
        comparison_events.append({
            "source_phase": source_phase, "method": method, "machine_id": LATHE,
            "event_id": f"{LATHE}-EV001", "fault_type": "increased_vibration",
            "session_id": 1, "session_key": f"{LATHE}:1",
            "start_timestamp": "2026-01-05 08:05:00.000000000",
            "end_timestamp": "2026-01-05 08:05:00.000000000", "sample_count": 1,
            "detected": method != "global_zscore", "flagged_event_samples": 1,
            "flagged_event_sample_percentage": 100.0, "detection_latency_seconds": 0.0,
        })
    _write_table(ml / "comparison_metrics.csv", dd.COMPARISON_METRIC_COLUMNS,
                 comparison_metrics)
    _write_table(ml / "comparison_thresholds.csv", dd.COMPARISON_THRESHOLD_COLUMNS,
                 comparison_thresholds)
    _write_table(ml / "comparison_threshold_sensitivity.csv",
                 dd.COMPARISON_SENSITIVITY_COLUMNS, comparison_sensitivity)
    _write_table(ml / "comparison_per_event_detection.csv", dd.COMPARISON_PER_EVENT_COLUMNS,
                 comparison_events)
    _write_table(ml / "ml_false_positive_episodes.csv", dd.BASE_EPISODE_COLUMNS, [{
        "method": "pca_reconstruction", "machine_id": LATHE, "session_id": 1,
        "session_key": f"{LATHE}:1", "start_timestamp": "2026-01-05 08:05:01.000000000",
        "end_timestamp": "2026-01-05 08:05:01.000000000", "row_count": 1,
        "duration_seconds": 0.0,
    }])
    _write_table(ml / "ml_training_flag_diagnostic.csv", dd.ML_DIAGNOSTIC_COLUMNS, [
        {"machine_id": LATHE, "method": method, "source_phase": 4,
         "train_alarm_rate": 0.05, "threshold": 2.0, "training_rows": 2,
         "flagged_training_rows": 1, "flagged_training_percentage": 50.0}
        for method in dd.PHASE4_METHODS
    ])
    _write_table(ml / "ml_pca_components.csv", dd.PCA_COLUMNS, [
        {"machine_id": LATHE, "component": 1, "retained": True,
         "explained_variance_ratio": 0.7, "cumulative_explained_variance_ratio": 0.7},
        {"machine_id": LATHE, "component": 2, "retained": False,
         "explained_variance_ratio": 0.3, "cumulative_explained_variance_ratio": 1.0},
    ])
    feature_names = [*SENSOR_COLUMNS, *(f"local_{sensor}" for sensor in SENSOR_COLUMNS)]
    _write_table(ml / "ml_scaling.csv", dd.SCALING_COLUMNS, [
        {"machine_id": LATHE, "feature": feature, "block": "level" if i < 5 else "local",
         "location": 1.0, "scale": 0.5, "scale_type": "training_median_scaled_mad"}
        for i, feature in enumerate(feature_names)
    ])
    ml_flag_columns = list(dd.EVAL_FLAG_BASE_COLUMNS)
    for method in dd.PHASE4_METHODS:
        ml_flag_columns += [
            f"score_{method}", f"flagged_{method}", f"explanation_{method}",
            f"explanation_value_{method}",
        ]
    ml_flag_rows = []
    for source_line, flagged in ((5, True), (6, False)):
        row = {
            "machine_id": LATHE, "session_id": 1, "session_key": f"{LATHE}:1",
            "source_line": source_line,
        }
        for index, method in enumerate(dd.PHASE4_METHODS):
            row[f"score_{method}"] = 3.5 - index if flagged else 1.0
            row[f"flagged_{method}"] = flagged if index == 0 else False
            row[f"explanation_{method}"] = "vibration" if flagged and index == 0 else ""
            row[f"explanation_value_{method}"] = 1.2 if flagged and index == 0 else ""
        ml_flag_rows.append(row)
    _write_table(ml / "ml_evaluation_flags.csv", ml_flag_columns, ml_flag_rows)


def _build_assets(root):
    figures = root / "reports" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    (figures / "fig1_sensor_distributions.svg").write_text(
        "<svg xmlns='http://www.w3.org/2000/svg'></svg>\n", encoding="utf-8"
    )
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "phase4_machine_learning.md").write_text("# Phase 4\n", encoding="utf-8")

def _snapshot_tree(root):
    snapshot = {}
    for path in sorted(Path(root).rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_dir():
            snapshot[relative + "/"] = ("dir",)
        elif path.is_file():
            stat = path.stat()
            snapshot[relative] = (
                stat.st_size,
                stat.st_mtime_ns,
                hashlib.sha256(path.read_bytes()).hexdigest(),
            )
    return snapshot


def build_fixture(root):
    _build_processed_and_analysis(root)
    _build_baselines(root)
    _build_ml(root)
    _build_assets(root)



class DashboardDataFixtureTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        build_fixture(self.root)
        self.data = dd.DashboardData.from_root(self.root)

    def tearDown(self):
        self._tmp.cleanup()

    def test_status_reports_complete_missing_and_malformed_groups(self):
        status = self.data.status()
        self.assertEqual(status["data_status"], "simulated")
        self.assertTrue(status["read_only"])
        self.assertTrue(status["all_available"])
        self.assertTrue(status["all_complete"])
        self.assertEqual(status["missing_groups"], [])
        self.assertEqual(status["incomplete_groups"], [])
        self.assertEqual(
            sorted(status["groups"]), ["analysis", "baselines", "ml", "processed"]
        )
        self.assertIn(
            f"samples/{LATHE}.jsonl", status["groups"]["processed"]["files"]
        )

        (self.root / "data" / "analysis" / "events_analysis.csv").unlink()
        missing_data = dd.DashboardData.from_root(self.root)
        missing_status = missing_data.status()
        self.assertFalse(missing_status["all_available"])
        self.assertFalse(missing_status["all_complete"])
        self.assertIn("analysis", missing_status["missing_groups"])
        self.assertFalse(missing_status["groups"]["analysis"]["available"])
        self.assertIn(
            "events_analysis.csv", missing_status["groups"]["analysis"]["missing_files"]
        )
        with self.assertRaises(dd.DashboardOutputUnavailable) as context:
            missing_data.events()
        self.assertEqual(context.exception.group, "analysis")
        self.assertIn("events_analysis.csv", context.exception.missing)

        (self.root / "data" / "baselines" / "phase3_summary.json").write_text(
            "{broken json", encoding="utf-8"
        )
        malformed_data = dd.DashboardData.from_root(self.root)
        malformed_status = malformed_data.status()
        self.assertIn("baselines", malformed_status["incomplete_groups"])
        self.assertTrue(malformed_status["groups"]["baselines"]["available"])
        self.assertFalse(malformed_status["groups"]["baselines"]["complete"])
        issue_files = [
            item["file"] for item in malformed_status["groups"]["baselines"]["issues"]
        ]
        self.assertIn("phase3_summary.json", issue_files)
        with self.assertRaises(dd.DashboardDataError):
            malformed_data.baselines()

    def test_overview_and_sessions_filtering_and_limits(self):
        overview = self.data.overview()
        self.assertEqual(overview["data_status"], "simulated")
        self.assertTrue(overview["read_only"])
        self.assertEqual(overview["dataset"]["row_count"], 4)
        self.assertEqual(len(overview["machines"]), 1)
        card = overview["machines"][0]
        self.assertEqual(card["machine_id"], LATHE)
        self.assertEqual(card["latest_record"]["source_line"], 6)
        self.assertEqual(card["latest_record"]["condition_label"], "normal")
        self.assertIn("spindle_speed", card["latest_record"])
        self.assertEqual(overview["provenance"]["source"]["path"],
                         "data/raw/event_simulated_seed42.csv")
        self.assertEqual(overview["phase4"]["strict_improvement_count"], 1)
        self.assertEqual(overview["phase4"]["improvement_check_count"], 2)
        self.assertIn("not live", overview["notes"]["latest_record"])
        self.assertEqual(len(self.data.overview(machine_id=LATHE)["machines"]), 1)
        with self.assertRaises(dd.DashboardFilterError):
            self.data.overview(machine_id="UNKNOWN")

        sessions = self.data.sessions()
        self.assertEqual(sessions["summary"]["session_count"], 2)
        self.assertEqual(sessions["sessions"]["total_rows"], 2)
        self.assertEqual(sessions["summary"]["active_percentage"], 25.0)
        rows = sessions["sessions"]["rows"]
        self.assertEqual(rows[0]["split"], "train")
        self.assertEqual(rows[1]["split"], "eval")
        self.assertEqual(rows[1]["event_ids"], [f"{LATHE}-EV001"])
        self.assertEqual(rows[1]["first_source_line"], 5)

        eval_sessions = self.data.sessions(split="eval")
        self.assertEqual(eval_sessions["summary"]["session_count"], 1)
        self.assertEqual(eval_sessions["sessions"]["rows"][0]["session_key"], f"{LATHE}:1")
        limited = self.data.sessions(limit=1)
        self.assertEqual(limited["sessions"]["returned_rows"], 1)
        self.assertEqual(limited["sessions"]["total_rows"], 2)
        self.assertTrue(limited["sessions"]["truncated"])
        self.assertEqual(limited["summary"]["session_count"], 2)
        with self.assertRaises(dd.DashboardFilterError):
            self.data.sessions(split="test")
        with self.assertRaises(dd.DashboardFilterError):
            self.data.sessions(machine_id="UNKNOWN")
        for bad_limit in (0, dd.MAX_ROW_LIMIT + 1, True, "10"):
            with self.assertRaises(dd.DashboardFilterError):
                self.data.sessions(limit=bad_limit)

    def test_sensor_trends_filtering_limits_and_flags(self):
        trends = self.data.sensor_trends(LATHE, 1)
        self.assertEqual(trends["filters"]["session_id"], 1)
        self.assertEqual(trends["session"]["session_key"], f"{LATHE}:1")
        self.assertEqual(trends["samples"]["total_rows"], 2)
        self.assertEqual(trends["samples"]["rows"][0]["source_line"], 5)
        self.assertTrue(trends["samples"]["rows"][0]["is_active"])
        self.assertEqual(trends["samples"]["rows"][0]["active_event_ids"], [f"{LATHE}-EV001"])
        self.assertEqual(trends["sensor_units"], "not documented")
        self.assertEqual(trends["events"]["total_rows"], 1)
        self.assertEqual(trends["regime_runs"]["total_rows"], 0)
        self.assertEqual(trends["sensor_summary"]["total_rows"], 5)
        self.assertIsNone(trends["flags"])

        limited = self.data.sensor_trends(LATHE, 1, limit=1)
        self.assertEqual(limited["samples"]["returned_rows"], 1)
        self.assertEqual(limited["samples"]["total_rows"], 2)
        self.assertTrue(limited["samples"]["truncated"])

        baseline = self.data.sensor_trends(LATHE, 1, method="global_zscore")
        flags = baseline["flags"]
        self.assertTrue(flags["available"])
        self.assertEqual(flags["source_phase"], 3)
        self.assertEqual(flags["total_rows"], 2)
        self.assertTrue(flags["rows"][0]["flagged"])
        self.assertEqual(flags["rows"][0]["triggered_sensors"], ["vibration"])
        self.assertEqual(flags["train_alarm_rate"], 0.05)

        ml = self.data.sensor_trends(LATHE, 1, method="pca_reconstruction")
        ml_flags = ml["flags"]
        self.assertEqual(ml_flags["source_phase"], 4)
        self.assertEqual(ml_flags["rows"][0]["explanation"], "vibration")
        self.assertEqual(ml_flags["rows"][0]["explanation_value"], 1.2)

        training = self.data.sensor_trends(LATHE, 0, method="global_zscore")
        self.assertFalse(training["flags"]["available"])
        self.assertEqual(training["flags"]["total_rows"], 0)
        with self.assertRaises(dd.DashboardFilterError):
            self.data.sensor_trends(LATHE, 9)
        with self.assertRaises(dd.DashboardFilterError):
            self.data.sensor_trends("UNKNOWN", 1)
        with self.assertRaises(dd.DashboardFilterError):
            self.data.sensor_trends(LATHE, 1, method="bad_method")

    def test_events_filtering_and_limits(self):
        events = self.data.events(machine_id=LATHE, fault_type="increased_vibration")
        self.assertEqual(events["tables"]["sessions"]["total_rows"], 2)
        self.assertEqual(events["tables"]["events"]["total_rows"], 1)
        event = events["tables"]["events"]["rows"][0]
        self.assertEqual(event["event_id"], f"{LATHE}-EV001")
        self.assertEqual(event["fault_type"], "increased_vibration")
        self.assertEqual(events["tables"]["event_overlaps"]["total_rows"], 0)
        self.assertEqual(events["tables"]["regime_runs"]["total_rows"], 1)

        empty = self.data.events(fault_type="temperature_anomaly")
        self.assertEqual(empty["tables"]["events"]["total_rows"], 0)
        self.assertEqual(empty["tables"]["sessions"]["total_rows"], 2)
        selected = self.data.events(machine_id=LATHE, session_id=1)
        self.assertEqual(selected["tables"]["sessions"]["total_rows"], 1)
        self.assertEqual(selected["tables"]["events"]["total_rows"], 1)
        limited = self.data.events(machine_id=LATHE, limit=1)
        self.assertEqual(limited["tables"]["sessions"]["returned_rows"], 1)
        self.assertTrue(limited["tables"]["sessions"]["truncated"])

        with self.assertRaises(dd.DashboardFilterError):
            self.data.events(session_id=1)
        with self.assertRaises(dd.DashboardFilterError):
            self.data.events(machine_id=LATHE, session_id=9)
        with self.assertRaises(dd.DashboardFilterError):
            self.data.events(fault_type="not_a_fault")
        with self.assertRaises(dd.DashboardFilterError):
            self.data.events(machine_id="UNKNOWN")
        with self.assertRaises(dd.DashboardFilterError):
            self.data.events(limit=0)

    def test_baselines_filtering_and_alarm_budget(self):
        result = self.data.baselines(
            machine_id=LATHE, method="robust_mad", train_alarm_rate=0.01
        )
        self.assertEqual(result["filters"]["machine_id"], LATHE)
        self.assertEqual(result["filters"]["method"], "robust_mad")
        self.assertEqual(result["filters"]["train_alarm_rate"], 0.01)
        self.assertEqual(result["metrics_source"], "threshold_sensitivity.csv")
        metrics = result["tables"]["metrics"]
        self.assertEqual(metrics["total_rows"], 1)
        self.assertEqual(metrics["rows"][0]["method"], "robust_mad")
        self.assertEqual(metrics["rows"][0]["threshold"], 3.0)
        self.assertEqual(result["tables"]["threshold_sensitivity"]["total_rows"], 2)
        self.assertEqual(result["tables"]["thresholds"]["total_rows"], 1)
        self.assertEqual(result["tables"]["per_event_detection"]["total_rows"], 1)
        self.assertEqual(result["tables"]["false_positive_episodes"]["total_rows"], 0)
        self.assertEqual(result["allowed_train_alarm_rates"], [0.01, 0.02, 0.05, 0.1])
        self.assertEqual(result["method_labels"]["robust_mad"], "Robust median/MAD")

        primary = self.data.baselines(machine_id=LATHE, method="global_zscore")
        self.assertEqual(primary["metrics_source"], "method_metrics.csv")
        primary_metric = primary["tables"]["metrics"]["rows"][0]
        self.assertEqual(primary_metric["latency_median_seconds"], 0.0)
        self.assertEqual(primary["tables"]["false_positive_episodes"]["total_rows"], 1)
        self.assertEqual(primary["tables"]["threshold_sensitivity"]["total_rows"], 2)

        all_methods = self.data.baselines()
        self.assertEqual(all_methods["tables"]["metrics"]["total_rows"], 3)
        self.assertEqual(all_methods["filters"]["train_alarm_rate"], 0.05)
        limited = self.data.baselines(limit=1)
        self.assertEqual(limited["tables"]["metrics"]["returned_rows"], 1)
        self.assertEqual(limited["tables"]["metrics"]["total_rows"], 3)
        self.assertTrue(limited["tables"]["metrics"]["truncated"])

        with self.assertRaises(dd.DashboardFilterError):
            self.data.baselines(method="pca_reconstruction")
        with self.assertRaises(dd.DashboardFilterError):
            self.data.baselines(train_alarm_rate=0.03)
        with self.assertRaises(dd.DashboardFilterError):
            self.data.baselines(machine_id="UNKNOWN")
        with self.assertRaises(dd.DashboardFilterError):
            self.data.baselines(limit=0)

    def test_ml_filtering_comparison_and_improvement(self):
        result = self.data.ml(
            machine_id=LATHE, method="pca_reconstruction", train_alarm_rate=0.05
        )
        self.assertEqual(result["filters"]["method"], "pca_reconstruction")
        self.assertEqual(result["metrics_source"], "comparison_metrics.csv")
        self.assertEqual(result["tables"]["metrics"]["total_rows"], 1)
        self.assertEqual(result["tables"]["metrics"]["rows"][0]["method"], "pca_reconstruction")
        self.assertEqual(result["tables"]["pca_components"]["total_rows"], 2)
        self.assertEqual(result["tables"]["scaling"]["total_rows"], 10)
        self.assertEqual(result["tables"]["per_event_detection"]["total_rows"], 1)
        self.assertEqual(result["tables"]["training_flag_diagnostic"]["total_rows"], 1)
        self.assertEqual(result["tables"]["false_positive_episodes"]["total_rows"], 1)
        self.assertEqual(result["improvement"]["strict_improvement_count"], 1)
        self.assertEqual(result["improvement"]["total_checks"], 1)
        self.assertEqual(result["allowed_methods"], list(dd.ALL_METHODS))

        isolation = self.data.ml(method="isolation_forest")
        self.assertEqual(isolation["improvement"]["strict_improvement_count"], 0)
        self.assertEqual(isolation["improvement"]["total_checks"], 1)
        self.assertEqual(isolation["tables"]["pca_components"]["total_rows"], 0)
        self.assertEqual(isolation["tables"]["scaling"]["total_rows"], 10)

        budget = self.data.ml(method="pca_reconstruction", train_alarm_rate=0.01)
        self.assertEqual(budget["metrics_source"], "comparison_threshold_sensitivity.csv")
        self.assertEqual(budget["tables"]["metrics"]["total_rows"], 1)
        self.assertEqual(budget["tables"]["metrics"]["rows"][0]["threshold"], 3.0)
        self.assertEqual(budget["tables"]["threshold_sensitivity"]["total_rows"], 2)

        all_methods = self.data.ml()
        self.assertEqual(all_methods["tables"]["metrics"]["total_rows"], 6)
        self.assertEqual(all_methods["tables"]["thresholds"]["total_rows"], 6)
        self.assertEqual(all_methods["tables"]["per_event_detection"]["total_rows"], 6)
        self.assertEqual(all_methods["improvement"]["strict_improvement_count"], 1)
        self.assertEqual(all_methods["improvement"]["total_checks"], 2)
        limited = self.data.ml(limit=1)
        self.assertEqual(limited["tables"]["metrics"]["returned_rows"], 1)
        self.assertTrue(limited["tables"]["metrics"]["truncated"])

        with self.assertRaises(dd.DashboardFilterError):
            self.data.ml(method="bad_method")
        with self.assertRaises(dd.DashboardFilterError):
            self.data.ml(train_alarm_rate=0.03)
        with self.assertRaises(dd.DashboardFilterError):
            self.data.ml(machine_id="UNKNOWN")
        with self.assertRaises(dd.DashboardFilterError):
            self.data.ml(limit=dd.MAX_ROW_LIMIT + 1)

    def test_quality_filters_and_approved_assets(self):
        quality = self.data.quality()
        self.assertEqual(quality["data_status"], "simulated")
        self.assertTrue(quality["read_only"])
        self.assertEqual(quality["provenance"]["source"]["path"],
                         "data/raw/event_simulated_seed42.csv")
        self.assertEqual(quality["validation"]["warning_count"], 1)
        self.assertEqual(quality["validation"]["warnings_by_code"], {"vibration_zero": 1})
        self.assertEqual(quality["unusual_records"]["total_rows"], 1)
        self.assertEqual(quality["unusual_records"]["rows"][0]["flag"], "vibration_zero")
        self.assertTrue(quality["outputs"]["all_complete"])
        self.assertIn("fig1_sensor_distributions.svg",
                      quality["assets"]["figures"]["available"])
        self.assertIn("phase4_machine_learning.md",
                      quality["assets"]["reports"]["available"])

        filtered = self.data.quality(flag="vibration_zero", machine_id=LATHE)
        self.assertEqual(filtered["unusual_records"]["total_rows"], 1)
        empty = self.data.quality(flag="operating_load_above_one")
        self.assertEqual(empty["unusual_records"]["total_rows"], 0)
        limited = self.data.quality(limit=1)
        self.assertEqual(limited["unusual_records"]["returned_rows"], 1)

        figure_path = self.data.asset_path("figure", "fig1_sensor_distributions.svg")
        self.assertEqual(
            figure_path,
            self.root / "reports" / "figures" / "fig1_sensor_distributions.svg",
        )
        report_path = self.data.asset_path("report", "phase4_machine_learning.md")
        self.assertEqual(report_path, self.root / "reports" / "phase4_machine_learning.md")
        with self.assertRaises(dd.DashboardOutputUnavailable):
            self.data.asset_path("figure", "fig2_session_overview.svg")
        for kind, name in (
            ("figure", "../README.md"),
            ("report", "../.gitignore"),
            ("figure", "not-approved.svg"),
            ("other", "fig1_sensor_distributions.svg"),
        ):
            with self.assertRaises(dd.DashboardFilterError):
                self.data.asset_path(kind, name)
        with self.assertRaises(dd.DashboardFilterError):
            self.data.quality(flag="unknown_flag")
        with self.assertRaises(dd.DashboardFilterError):
            self.data.quality(machine_id="UNKNOWN")

    def test_asset_path_rejects_symlink_escape(self):
        outside = self.root / "outside.txt"
        outside.write_text("outside\n", encoding="utf-8")
        link = self.root / "reports" / "figures" / "fig2_session_overview.svg"
        try:
            link.symlink_to(outside)
        except (OSError, NotImplementedError) as exc:
            if os.name != "nt":
                self.skipTest(f"Symlinks are not available: {exc}")
            outside_dir = self.root / "outside-dir"
            outside_dir.mkdir()
            (outside_dir / "data.txt").write_text("outside\n", encoding="utf-8")
            try:
                import _winapi
                _winapi.CreateJunction(str(outside_dir), str(link))
            except (OSError, ImportError, AttributeError) as junction_exc:
                self.skipTest(
                    f"Symlinks and directory junctions are not available: {junction_exc}"
                )
        with self.assertRaises(dd.DashboardFilterError):
            self.data.asset_path("figure", "fig2_session_overview.svg")

    def test_malformed_csv_raises_clear_error(self):
        path = self.root / "data" / "analysis" / "sessions_analysis.csv"
        path.write_text("machine_id,session_id\n", encoding="utf-8", newline="\n")
        with self.assertRaises(dd.DashboardDataError) as context:
            self.data.sessions()
        message = str(context.exception)
        self.assertIn("analysis/sessions_analysis.csv", message)
        self.assertIn("missing required columns", message)

    def test_malformed_jsonl_raises_with_line_number(self):
        path = self.root / "data" / "processed" / "samples" / f"{LATHE}.jsonl"
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write("{broken json\n")
        with self.assertRaises(dd.DashboardDataError) as context:
            self.data.sensor_trends(LATHE, 1)
        message = str(context.exception)
        self.assertIn(f"processed/samples/{LATHE}.jsonl line 5", message)
        self.assertIn("Cannot parse", message)

    def test_read_only_methods_do_not_create_or_modify_files(self):
        before = _snapshot_tree(self.root)
        self.data.status()
        self.data.overview()
        self.data.sessions(limit=5)
        self.data.sensor_trends(LATHE, 1, method="global_zscore", limit=5)
        self.data.sensor_trends(LATHE, 1, method="pca_reconstruction", limit=5)
        self.data.events(machine_id=LATHE)
        self.data.baselines(machine_id=LATHE, method="robust_mad", train_alarm_rate=0.01)
        self.data.ml(machine_id=LATHE, train_alarm_rate=0.05)
        self.data.quality()
        self.data.assets()
        self.data.status()
        after = _snapshot_tree(self.root)
        self.assertEqual(before, after)
        self.assertGreater(len(self.data._cache), 0)



_REAL_ROOT = Path(__file__).resolve().parents[1]
_REAL_OUTPUTS_AVAILABLE = all(
    (_REAL_ROOT / relative).is_file()
    for relative in (
        "data/processed/manifest.json",
        "data/analysis/phase2_summary.json",
        "data/baselines/phase3_summary.json",
        "data/ml/phase4_summary.json",
    )
)


@unittest.skipUnless(_REAL_OUTPUTS_AVAILABLE, "Generated Phase 1-4 outputs are not available.")
class DashboardDataRealOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = dd.DashboardData.from_root(_REAL_ROOT)

    def test_real_outputs_page_data_and_read_only_behavior(self):
        before = _snapshot_tree(_REAL_ROOT / "data")
        status = self.data.status()
        self.assertTrue(status["all_available"])
        self.assertTrue(status["all_complete"])
        self.assertEqual(status["missing_groups"], [])
        self.assertEqual(status["incomplete_groups"], [])
        self.assertEqual(len(status["groups"]["processed"]["files"]), 5)
        self.assertEqual(len(status["groups"]["analysis"]["files"]), 8)
        self.assertEqual(len(status["groups"]["baselines"]["files"]), 11)
        self.assertEqual(len(status["groups"]["ml"]["files"]), 10)

        overview = self.data.overview()
        self.assertEqual(overview["dataset"]["row_count"], 24000)
        self.assertEqual(overview["dataset"]["session_count"], 82)
        self.assertEqual(overview["dataset"]["event_count"], 34)
        self.assertEqual(overview["validation"]["warning_count"], 323)
        self.assertEqual(overview["validation"]["error_count"], 0)
        self.assertEqual({card["machine_id"] for card in overview["machines"]}, {LATHE, ROUTER})
        self.assertEqual(overview["phase4"]["strict_improvement_count"], 1)
        self.assertEqual(overview["phase4"]["improvement_check_count"], 18)

        sessions = self.data.sessions(limit=3)
        self.assertEqual(sessions["summary"]["session_count"], 82)
        self.assertEqual(sessions["sessions"]["total_rows"], 82)
        self.assertEqual(sessions["sessions"]["returned_rows"], 3)
        self.assertTrue(sessions["sessions"]["truncated"])
        self.assertEqual(self.data.sessions(split="train")["summary"]["session_count"], 40)
        self.assertEqual(self.data.sessions(split="eval")["summary"]["session_count"], 42)

        trends = self.data.sensor_trends(LATHE, 19, method="pca_reconstruction", limit=5)
        self.assertEqual(trends["samples"]["total_rows"], 272)
        self.assertEqual(trends["samples"]["returned_rows"], 5)
        self.assertTrue(trends["samples"]["truncated"])
        self.assertEqual(trends["flags"]["source_phase"], 4)
        self.assertTrue(trends["flags"]["available"])
        self.assertEqual(trends["flags"]["total_rows"], 272)

        events = self.data.events(machine_id=LATHE, fault_type="temperature_anomaly")
        self.assertEqual(events["tables"]["events"]["total_rows"], 5)
        self.assertTrue(all(
            row["fault_type"] == "temperature_anomaly"
            for row in events["tables"]["events"]["rows"]
        ))
        self.assertEqual(events["tables"]["event_overlaps"]["total_rows"], 3)

        baselines = self.data.baselines(
            machine_id=LATHE, method="robust_mad", train_alarm_rate=0.01
        )
        self.assertEqual(baselines["metrics_source"], "threshold_sensitivity.csv")
        self.assertEqual(baselines["tables"]["metrics"]["total_rows"], 1)
        self.assertEqual(baselines["tables"]["threshold_sensitivity"]["total_rows"], 4)
        self.assertEqual(baselines["tables"]["training_flag_diagnostic"]["total_rows"], 1)

        ml = self.data.ml(machine_id=ROUTER, method="pca_reconstruction")
        self.assertEqual(ml["tables"]["metrics"]["total_rows"], 1)
        self.assertEqual(ml["tables"]["pca_components"]["total_rows"], 10)
        self.assertEqual(ml["tables"]["scaling"]["total_rows"], 10)
        self.assertEqual(ml["improvement"]["strict_improvement_count"], 1)
        self.assertEqual(ml["improvement"]["total_checks"], 3)

        quality = self.data.quality(flag="vibration_zero")
        self.assertEqual(quality["validation"]["warning_count"], 323)
        self.assertEqual(quality["validation"]["warnings_by_code"],
                         {"operating_load_above_one": 319, "vibration_zero": 4})
        self.assertEqual(quality["unusual_records"]["total_rows"], 4)
        self.assertEqual(quality["assets"]["figures"]["missing"], [])
        self.assertEqual(quality["assets"]["reports"]["missing"], [])

        after = _snapshot_tree(_REAL_ROOT / "data")
        self.assertEqual(before, after)




if __name__ == "__main__":
    unittest.main()
