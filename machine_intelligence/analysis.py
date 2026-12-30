"""Phase 2 analysis runner: verify processed data, compute results, write outputs and figures."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from .behavior import (
    STATE_GROUPS,
    AnalysisInput,
    build_summary,
    load_processed,
)
from .charts import write_figures
from .schema import SENSOR_COLUMNS

SESSION_CSV_FIELDS: tuple[str, ...] = (
    "machine_id", "machine_type", "session_id", "session_key", "start_timestamp", "end_timestamp",
    "sample_count", "duration_seconds", "active_sample_count", "active_percentage", "event_count",
    "event_ids", "gap_before_seconds",
)
SESSION_SENSOR_CSV_FIELDS: tuple[str, ...] = (
    "machine_id", "session_id", "session_key", "sensor", "n", "mean", "sd", "min", "p05", "p25",
    "median", "p75", "p95", "max", "iqr",
)
EVENT_CSV_FIELDS: tuple[str, ...] = (
    "machine_id", "event_id", "fault_type", "session_id", "session_key", "start_timestamp",
    "end_timestamp", "start_offset_seconds", "end_offset_seconds", "sample_count", "duration_seconds",
    "overlap_sample_count", "solo_sample_count", "always_overlapped",
    *[f"mean_{sensor}" for sensor in SENSOR_COLUMNS],
)
OVERLAP_CSV_FIELDS: tuple[str, ...] = (
    "machine_id", "event_id_a", "event_id_b", "fault_type_a", "fault_type_b", "session_id",
    "session_key", "start_timestamp", "end_timestamp", "shared_sample_count",
)
REGIME_CSV_FIELDS: tuple[str, ...] = (
    "machine_id", "session_id", "session_key", "run_index", "start_timestamp", "end_timestamp",
    "start_offset_seconds", "sample_count", "duration_seconds", "active_sample_count",
    *[f"mean_{sensor}" for sensor in SENSOR_COLUMNS],
)
UNUSUAL_CSV_FIELDS: tuple[str, ...] = (
    "flag", "machine_id", "session_id", "session_key", "source_line", "timestamp",
    "condition_label", "is_active", "active_event_count", "operating_load", "vibration",
)
SENSOR_SUMMARY_CSV_FIELDS: tuple[str, ...] = (
    "machine_id", "group", "sensor", "n", "mean", "sd", "min", "p05", "p25", "median", "p75",
    "p95", "max", "iqr",
)


@dataclass
class AnalysisRunResult:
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


def write_analysis_outputs(summary: dict[str, object], output_dir: str | Path,
                           figures_dir: str | Path) -> dict[str, object]:
    """Write JSON summary, CSV tables, and SVG figures. Deterministic for a given input."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "phase2_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8", newline="\n")

    csv_paths: dict[str, Path] = {}

    def target(name: str) -> Path:
        path = output_dir / name
        csv_paths[name] = path
        return path

    _write_csv(target("sessions_analysis.csv"), SESSION_CSV_FIELDS, summary["sessions"])  # type: ignore[arg-type]
    _write_csv(target("session_sensor_summary.csv"), SESSION_SENSOR_CSV_FIELDS,
               summary["session_sensor_summary"])  # type: ignore[arg-type]

    event_rows: list[dict[str, object]] = []
    for event in summary["events"]:  # type: ignore[union-attr]
        row = dict(event)
        for sensor in SENSOR_COLUMNS:
            row[f"mean_{sensor}"] = event["sensor_means"][sensor]
        event_rows.append(row)
    _write_csv(target("events_analysis.csv"), EVENT_CSV_FIELDS, event_rows)

    _write_csv(target("event_overlaps.csv"), OVERLAP_CSV_FIELDS, summary["overlap_pairs"])  # type: ignore[arg-type]

    regime_rows: list[dict[str, object]] = []
    for run in summary["regime_runs"]:  # type: ignore[union-attr]
        row = dict(run)
        for sensor in SENSOR_COLUMNS:
            row[f"mean_{sensor}"] = run["sensor_means"][sensor]
        regime_rows.append(row)
    _write_csv(target("regime_runs.csv"), REGIME_CSV_FIELDS, regime_rows)

    _write_csv(target("unusual_records.csv"), UNUSUAL_CSV_FIELDS, summary["unusual_records"])  # type: ignore[arg-type]

    sensor_rows: list[dict[str, object]] = []
    machines: dict[str, dict[str, object]] = summary["machines"]  # type: ignore[assignment]
    for machine_id, info in machines.items():
        for group in STATE_GROUPS:
            for sensor in SENSOR_COLUMNS:
                described = info["sensor_summary"][group][sensor]  # type: ignore[index]
                row: dict[str, object] = {"machine_id": machine_id, "group": group, "sensor": sensor}
                if described is not None:
                    row.update(described)
                sensor_rows.append(row)
    _write_csv(target("sensor_summary.csv"), SENSOR_SUMMARY_CSV_FIELDS, sensor_rows)

    figures = write_figures(summary, figures_dir)
    return {
        "output_dir": output_dir.as_posix(),
        "summary": summary_path.as_posix(),
        "csv": {name: path.as_posix() for name, path in csv_paths.items()},
        "figures": [path.as_posix() for path in figures],
    }


def run_analysis(processed_dir: str | Path, output_dir: str | Path,
                 figures_dir: str | Path) -> AnalysisRunResult:
    """Load verified processed outputs, compute Phase 2 results, and write outputs."""
    data: AnalysisInput = load_processed(processed_dir)
    summary = build_summary(data)
    outputs = write_analysis_outputs(summary, output_dir, figures_dir)
    return AnalysisRunResult(summary=summary, outputs=outputs)
