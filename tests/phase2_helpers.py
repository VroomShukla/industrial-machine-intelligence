"""Synthetic processed-sample fixtures for Phase 2 tests (not derived from the raw dataset)."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from machine_intelligence.behavior import AnalysisInput

LATHE = "SIM-LATHE-001"
ROUTER = "SIM-ROUTER-001"
MACHINE_TYPES = {LATHE: "hardinge_lathe", ROUTER: "shopsabre_router"}
BASE_DATETIME = datetime(2026, 1, 5, 8, 0, 0)
BASE_NS = 1_767_600_000_000_000_000  # arbitrary fixed naive epoch nanoseconds for tests


def sample(
    *,
    machine_id: str = LATHE,
    session_id: int = 0,
    index: int = 0,
    source_line: int | None = None,
    sensors: dict[str, float] | None = None,
    condition_label: str = "normal",
    event_ids: list[str] | None = None,
    fault_types: list[str] | None = None,
    active_event_count: int | None = None,
    is_active: bool | None = None,
    is_anomaly: int | None = None,
) -> dict[str, object]:
    ids = list(event_ids or [])
    types = list(fault_types or [])
    count = len(ids) if active_event_count is None else active_event_count
    active = count > 0 if is_active is None else is_active
    timestamp_ns = BASE_NS + index * 1_000_000_000
    timestamp = (BASE_DATETIME + timedelta(seconds=index)).strftime("%Y-%m-%d %H:%M:%S") + ".000000000"
    values = {
        "spindle_speed": 1000.0 + index,
        "vibration": 1.0 + index * 0.1,
        "temperature": 30.0 + index,
        "current": 8.0 + index * 0.1,
        "operating_load": 0.5 + index * 0.01,
    }
    if sensors:
        values.update(sensors)
    return {
        "source_line": (source_line if source_line is not None else 10 + index),
        "timestamp": timestamp,
        "timestamp_ns": timestamp_ns,
        "machine_id": machine_id,
        "machine_type": MACHINE_TYPES.get(machine_id, "unknown"),
        "session_id": session_id,
        "session_key": f"{machine_id}:{session_id}",
        "spindle_speed": values["spindle_speed"],
        "vibration": values["vibration"],
        "temperature": values["temperature"],
        "current": values["current"],
        "operating_load": values["operating_load"],
        "condition_label": condition_label,
        "is_anomaly": (1 if active else 0) if is_anomaly is None else is_anomaly,
        "is_active": active,
        "active_event_count": count,
        "active_event_ids": ids,
        "active_fault_types": types,
        "fault_increased_vibration": 1 if "increased_vibration" in types else 0,
        "fault_temperature_anomaly": 1 if "temperature_anomaly" in types else 0,
        "fault_increased_current": 1 if "increased_current" in types else 0,
        "fault_multi_sensor_fault": 1 if "multi_sensor_fault" in types else 0,
        "data_source": "simulated",
    }


def analysis_input(
    machines: dict[str, list[dict[str, object]]],
    sessions: list[dict[str, object]] | None = None,
    raw_sha256: str = "test-sha256",
) -> AnalysisInput:
    """Build an AnalysisInput directly (without files) for pure calculation tests."""
    if sessions is None:
        sessions = []
        for machine_id, samples in machines.items():
            blocks: dict[str, list[dict[str, object]]] = {}
            for record in samples:
                blocks.setdefault(str(record["session_key"]), []).append(record)
            for key, records in blocks.items():
                sessions.append({
                    "machine_id": machine_id,
                    "machine_type": MACHINE_TYPES.get(machine_id, "unknown"),
                    "session_id": records[0]["session_id"],
                    "session_key": key,
                    "row_count": len(records),
                    "active_row_count": sum(1 for r in records if r["is_active"]),
                    "start_timestamp": records[0]["timestamp"],
                    "end_timestamp": records[-1]["timestamp"],
                    "first_source_line": records[0]["source_line"],
                    "last_source_line": records[-1]["source_line"],
                })
    machine_types = {machine_id: frames[0]["machine_type"] for machine_id, frames in machines.items()}
    return AnalysisInput(
        processed_dir=Path("unused"),
        manifest={"source": {"sha256": raw_sha256}, "validation": {"warning_count": 0, "warnings_by_code": {}}},
        manifest_sha256="manifest-sha",
        raw_sha256=raw_sha256,
        machines=machines,
        machine_types=machine_types,
        sessions=sessions,
    )


def two_session_lathe() -> list[dict[str, object]]:
    """Small mixed dataset: normals, regime change, two overlapping events, a gap, unusual rows."""
    ev1, ev2 = "SIM-LATHE-001-EV001", "SIM-LATHE-001-EV002"
    return [
        sample(index=0, sensors={"vibration": 1.0}, source_line=2),
        sample(index=1, sensors={"vibration": 1.2}, source_line=3),
        sample(index=2, sensors={"vibration": 1.1}, source_line=4),
        # Overlap: EV001 (temperature_anomaly) + EV002 (increased_current)
        sample(index=3, sensors={"vibration": 2.0, "temperature": 40.0, "current": 11.0},
               condition_label="temperature_anomaly",
               event_ids=[ev1, ev2], fault_types=["temperature_anomaly", "increased_current"],
               source_line=5),
        sample(index=4, sensors={"vibration": 2.2, "temperature": 41.0, "current": 12.0},
               condition_label="increased_current",
               event_ids=[ev1, ev2], fault_types=["temperature_anomaly", "increased_current"],
               source_line=6),
        # EV002 alone
        sample(index=5, sensors={"vibration": 1.5, "current": 10.0},
               condition_label="increased_current",
               event_ids=[ev2], fault_types=["increased_current"], source_line=7),
        # Regime change: 3 contiguous rows, inactive
        sample(index=6, sensors={"spindle_speed": 1300.0}, condition_label="normal_regime_change", source_line=8),
        sample(index=7, sensors={"spindle_speed": 1305.0}, condition_label="normal_regime_change", source_line=9),
        sample(index=8, sensors={"spindle_speed": 1310.0}, condition_label="normal_regime_change", source_line=10),
        # Gap of 292 s, then session 1
        sample(session_id=1, index=300, source_line=11,
               sensors={"spindle_speed": 1000.0, "vibration": 1.0, "temperature": 30.0,
                        "current": 8.0, "operating_load": 0.5}),
        sample(session_id=1, index=301, source_line=12,
               sensors={"spindle_speed": 1001.0, "vibration": 1.0, "temperature": 30.0,
                        "current": 8.1, "operating_load": 1.02}),
        sample(session_id=1, index=302, source_line=13,
               sensors={"spindle_speed": 1002.0, "vibration": 0.0, "temperature": 30.0,
                        "current": 8.2, "operating_load": 0.5}),
    ]
