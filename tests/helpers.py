"""Small synthetic CSV fixtures for tests (not derived from the raw dataset)."""

from __future__ import annotations

import csv
from datetime import datetime, timedelta
from pathlib import Path

from machine_intelligence.ingestion import ingest_csv
from machine_intelligence.schema import EXPECTED_COLUMNS, FAULT_TYPES
from machine_intelligence.validation import ValidationReport, validate_dataset


def timestamp_at(seconds: int, day: int = 5) -> str:
    base = datetime(2026, 1, day, 8, 0, 0)
    value = base + timedelta(seconds=seconds)
    return value.strftime("%Y-%m-%d %H:%M:%S") + ".000000000"


def make_row(**overrides: str) -> dict[str, str]:
    row = {
        "timestamp": timestamp_at(0),
        "machine_id": "SIM-LATHE-001",
        "machine_type": "hardinge_lathe",
        "spindle_speed": "1200.0",
        "vibration": "1.5",
        "temperature": "36.0",
        "current": "8.5",
        "operating_load": "0.6",
        "condition_label": "normal",
        "is_anomaly": "0",
        "session_id": "0",
        "active_event_count": "0",
        "active_event_ids": "",
        "active_fault_types": "",
        "fault_increased_vibration": "0",
        "fault_temperature_anomaly": "0",
        "fault_increased_current": "0",
        "fault_multi_sensor_fault": "0",
        "data_source": "simulated",
    }
    row.update(overrides)
    return row


def event_row(event_ids: list[str], fault_types: list[str], **overrides: str) -> dict[str, str]:
    default_label = fault_types[0] if fault_types else "normal"
    row = make_row(
        condition_label=overrides.pop("condition_label", default_label),
        is_anomaly="1",
        active_event_count=str(len(event_ids)),
        active_event_ids="|".join(event_ids),
        active_fault_types="|".join(fault_types),
    )
    for fault_type in FAULT_TYPES:
        row[f"fault_{fault_type}"] = "1" if fault_type in fault_types else "0"
    row.update(overrides)
    return row


def valid_lathe_rows() -> list[dict[str, str]]:
    """6 valid rows: 2 sessions, 2 events, 3 active rows, 1 normal_regime_change row."""
    ev1 = "SIM-LATHE-001-EV001"
    ev2 = "SIM-LATHE-001-EV002"
    return [
        make_row(timestamp=timestamp_at(0)),
        event_row([ev1], ["temperature_anomaly"], timestamp=timestamp_at(1)),
        event_row(
            [ev1, ev2],
            ["temperature_anomaly", "increased_current"],
            condition_label="temperature_anomaly",
            timestamp=timestamp_at(2),
        ),
        event_row([ev2], ["increased_current"], timestamp=timestamp_at(3)),
        make_row(timestamp=timestamp_at(4), condition_label="normal_regime_change"),
        make_row(timestamp=timestamp_at(120), session_id="1"),
    ]


def write_csv(path: Path, rows: list[dict[str, str]], columns: tuple[str, ...] = EXPECTED_COLUMNS) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def load_report(path: Path) -> ValidationReport:
    return validate_dataset(ingest_csv(path))
