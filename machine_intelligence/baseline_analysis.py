"""Phase 3 runner: verify processed data, compute baselines, write JSON/CSV/SVG outputs."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from .baseline_charts import write_baseline_figures
from .baselines import METHODS, build_baseline_summary
from .behavior import AnalysisInput, load_processed
from .schema import SENSOR_COLUMNS

SPLIT_SESSION_FIELDS: tuple[str, ...] = (
    "machine_id", "machine_type", "session_id", "session_key", "split", "start_timestamp",
    "end_timestamp", "row_count", "active_row_count", "normal_row_count",
    "regime_change_row_count", "event_count", "event_ids",
)
MODEL_FIELDS: tuple[str, ...] = (
    "machine_id", "method", "sensor", "location", "scale", "scale_type", "raw_mad",
)
THRESHOLD_FIELDS: tuple[str, ...] = (
    "machine_id", "method", "train_alarm_rate", "score_quantile", "threshold",
    "training_rows", "training_flagged_rows", "training_flagged_percentage",
)
TRAINING_DIAGNOSTIC_FIELDS: tuple[str, ...] = (
    "machine_id", "method", "train_alarm_rate", "threshold", "training_rows",
    "flagged_training_rows", "flagged_training_percentage",
    "active_event_rows_total", "active_event_rows_flagged",
    "active_event_flagged_percentage_of_flagged_rows",
    "active_event_flagged_percentage_of_category_rows",
    "normal_rows_total", "normal_rows_flagged",
    "normal_flagged_percentage_of_flagged_rows",
    "normal_flagged_percentage_of_category_rows",
    "normal_regime_change_rows_total", "normal_regime_change_rows_flagged",
    "normal_regime_change_flagged_percentage_of_flagged_rows",
    "normal_regime_change_flagged_percentage_of_category_rows",
)
METRIC_FIELDS: tuple[str, ...] = (
    "machine_id", "method", "threshold", "train_alarm_rate", "training_flagged_rows",
    "training_flagged_percentage", "eval_row_count", "eval_active_row_count",
    "eval_non_active_row_count", "eval_normal_row_count", "eval_regime_change_row_count",
    "eval_session_count", "eval_event_count", "flagged_record_count", "flagged_percentage",
    "true_positive", "false_positive", "false_negative", "true_negative", "precision",
    "recall", "f1_score", "false_positive_rate", "normal_false_positives",
    "normal_false_positive_rate", "regime_change_false_positives",
    "regime_change_false_positive_rate", "detected_events", "missed_events", "event_recall",
    "median_flagged_event_sample_percentage_detected", "latency_min_seconds",
    "latency_median_seconds", "latency_max_seconds", "false_positive_episodes",
    "false_positive_episode_rate_per_1000_non_active_rows", "sessions_with_false_positive",
    "session_false_positive_rate",
)
SENSOR_FLAG_FIELDS: tuple[str, ...] = (
    "machine_id", "method", "sensor", "flagged_active_rows", "flagged_non_active_rows",
    "flagged_total_rows",
)
PER_EVENT_FIELDS: tuple[str, ...] = (
    "method", "machine_id", "event_id", "fault_type", "session_id", "session_key",
    "start_timestamp", "end_timestamp", "sample_count", "overlap_sample_count", "detected",
    "flagged_event_samples", "flagged_event_sample_percentage", "first_flagged_timestamp",
    "first_flagged_source_line", "detection_latency_seconds",
)
EPISODE_FIELDS: tuple[str, ...] = (
    "method", "machine_id", "session_id", "session_key", "start_timestamp", "end_timestamp",
    "start_source_line", "end_source_line", "row_count", "duration_seconds",
)
SENSITIVITY_FIELDS: tuple[str, ...] = (
    "machine_id", "method", "train_alarm_rate", "threshold", "training_flagged_rows",
    "training_flagged_percentage", "flagged_record_count", "true_positive", "false_positive",
    "false_negative", "true_negative", "precision", "recall", "f1_score",
    "false_positive_rate", "detected_events", "event_recall", "false_positive_episodes",
)
EVAL_FLAG_BASE_FIELDS: tuple[str, ...] = (
    "machine_id", "session_id", "session_key", "split", "source_line", "timestamp",
    "condition_label", "is_active", "active_event_count", "active_event_ids",
    "active_fault_types", *SENSOR_COLUMNS,
)
EVAL_FLAG_FIELDS: tuple[str, ...] = EVAL_FLAG_BASE_FIELDS + tuple(
    field
    for method in METHODS
    for field in (f"score_{method}", f"flagged_{method}", f"triggered_sensors_{method}")
)


@dataclass
class BaselineRunResult:
    summary: dict[str, object]
    outputs: dict[str, object]


def _csv_value(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6f}"
    if isinstance(value, (list, tuple)):
        return "|".join(str(item) for item in value)
    return str(value)


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(fields)
        for row in rows:
            writer.writerow([_csv_value(row.get(field)) for field in fields])


def _model_rows(summary: dict[str, object]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    models: dict[str, dict[str, object]] = summary["models"]  # type: ignore[assignment]
    for machine_id, machine_models in models.items():
        for method in METHODS:
            model = machine_models[method]
            sensors = model["fallback_sensors"] if method == "rolling_robust" else model["sensors"]
            for sensor in SENSOR_COLUMNS:
                params = sensors[sensor]  # type: ignore[index]
                rows.append({
                    "machine_id": machine_id,
                    "method": method,
                    "sensor": sensor,
                    "location": params["location"],
                    "scale": params["scale"],
                    "scale_type": params["scale_type"],
                    "raw_mad": params.get("raw_mad"),
                })
    return rows


def _metric_rows(summary: dict[str, object]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    metrics: dict[str, dict[str, dict[str, object]]] = summary["metrics"]  # type: ignore[assignment]
    for machine_id, machine_metrics in metrics.items():
        for method in METHODS:
            metric = machine_metrics[method]
            events = metric["events"]
            episodes = metric["false_positive_episodes"]
            latency = events["latency_seconds"]  # type: ignore[index]
            rows.append({
                "machine_id": machine_id,
                "method": method,
                "threshold": metric["threshold"],
                "train_alarm_rate": metric["train_alarm_rate"],
                "training_flagged_rows": metric["training_flagged_rows"],
                "training_flagged_percentage": metric["training_flagged_percentage"],
                "eval_row_count": metric["eval_row_count"],
                "eval_active_row_count": metric["eval_active_row_count"],
                "eval_non_active_row_count": metric["eval_non_active_row_count"],
                "eval_normal_row_count": metric["eval_normal_row_count"],
                "eval_regime_change_row_count": metric["eval_regime_change_row_count"],
                "eval_session_count": metric["eval_session_count"],
                "eval_event_count": events["eval_event_count"],  # type: ignore[index]
                "flagged_record_count": metric["flagged_record_count"],
                "flagged_percentage": metric["flagged_percentage"],
                **metric["confusion"],  # type: ignore[arg-type]
                "precision": metric["precision"],
                "recall": metric["recall"],
                "f1_score": metric["f1_score"],
                "false_positive_rate": metric["false_positive_rate"],
                "normal_false_positives": metric["normal_false_positives"],
                "normal_false_positive_rate": metric["normal_false_positive_rate"],
                "regime_change_false_positives": metric["regime_change_false_positives"],
                "regime_change_false_positive_rate": metric["regime_change_false_positive_rate"],
                "detected_events": events["detected_event_count"],  # type: ignore[index]
                "missed_events": events["missed_event_count"],  # type: ignore[index]
                "event_recall": events["event_recall"],  # type: ignore[index]
                "median_flagged_event_sample_percentage_detected": events[
                    "median_flagged_event_sample_percentage_detected"
                ],  # type: ignore[index]
                "latency_min_seconds": latency["min"],
                "latency_median_seconds": latency["median"],
                "latency_max_seconds": latency["max"],
                "false_positive_episodes": episodes["count"],  # type: ignore[index]
                "false_positive_episode_rate_per_1000_non_active_rows": episodes[
                    "rate_per_1000_non_active_rows"
                ],  # type: ignore[index]
                "sessions_with_false_positive": episodes["sessions_with_false_positive"],  # type: ignore[index]
                "session_false_positive_rate": episodes["session_false_positive_rate"],  # type: ignore[index]
            })
    return rows


def _threshold_rows(summary: dict[str, object]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    thresholds: dict[str, dict[str, dict[str, object]]] = summary["thresholds"]  # type: ignore[assignment]
    for machine_id, machine_thresholds in thresholds.items():
        for method in METHODS:
            rows.append({"machine_id": machine_id, "method": method, **machine_thresholds[method]})
    return rows


def write_baseline_outputs(
    summary: dict[str, object],
    evaluation_flags: list[dict[str, object]],
    output_dir: str | Path,
    figures_dir: str | Path,
) -> dict[str, object]:
    """Write Phase 3 JSON, CSV tables, and SVG figures deterministically."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "phase3_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    csv_paths: dict[str, Path] = {}

    def write(name: str, fields: tuple[str, ...], rows: list[dict[str, object]]) -> None:
        path = output_dir / name
        _write_csv(path, fields, rows)
        csv_paths[name] = path

    write("split_sessions.csv", SPLIT_SESSION_FIELDS, summary["split_sessions"])  # type: ignore[arg-type]
    write("baseline_models.csv", MODEL_FIELDS, _model_rows(summary))
    write("baseline_thresholds.csv", THRESHOLD_FIELDS, _threshold_rows(summary))
    write(
        "training_flag_diagnostic.csv",
        TRAINING_DIAGNOSTIC_FIELDS,
        summary["training_flag_diagnostic"],  # type: ignore[arg-type]
    )
    write("method_metrics.csv", METRIC_FIELDS, _metric_rows(summary))
    write("sensor_flag_counts.csv", SENSOR_FLAG_FIELDS, summary["sensor_flag_counts"])  # type: ignore[arg-type]
    write("per_event_detection.csv", PER_EVENT_FIELDS, summary["per_event_detection"])  # type: ignore[arg-type]
    write("false_positive_episodes.csv", EPISODE_FIELDS, summary["false_positive_episodes"])  # type: ignore[arg-type]
    write("threshold_sensitivity.csv", SENSITIVITY_FIELDS, summary["threshold_sensitivity"])  # type: ignore[arg-type]
    write("evaluation_flags.csv", EVAL_FLAG_FIELDS, evaluation_flags)
    figures = write_baseline_figures(summary, figures_dir)
    return {
        "output_dir": output_dir.as_posix(),
        "summary": summary_path.as_posix(),
        "csv": {name: path.as_posix() for name, path in csv_paths.items()},
        "figures": [path.as_posix() for path in figures],
    }


def run_baselines(
    processed_dir: str | Path,
    output_dir: str | Path,
    figures_dir: str | Path,
) -> BaselineRunResult:
    """Load verified processed outputs, compute Phase 3 baselines, and write outputs."""
    data: AnalysisInput = load_processed(processed_dir)
    computed = build_baseline_summary(data, include_evaluation_flags=True)
    evaluation_flags = computed.pop("evaluation_flags")
    outputs = write_baseline_outputs(computed, evaluation_flags, output_dir, figures_dir)  # type: ignore[arg-type]
    return BaselineRunResult(summary=computed, outputs=outputs)
