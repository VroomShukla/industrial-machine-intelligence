"""Processing: split by machine, group sessions, and build typed output records.

Sessions are keyed by (machine_id, session_id) and are never merged across
timestamp gaps. Original labels and flags are preserved. No records are dropped.
"""

from __future__ import annotations

from dataclasses import dataclass

from .schema import ACTIVE_DEFINITION
from .validation import ParsedRecord, ValidationReport


class ProcessingError(Exception):
    """Raised when processing is requested for a dataset that is not valid."""


def session_key(machine_id: str, session_id: int) -> str:
    return f"{machine_id}:{session_id}"


def sample_to_processed(record: ParsedRecord) -> dict[str, object]:
    """Convert one validated row to the documented typed processed record."""
    return {
        "source_line": record.source_line,
        "timestamp": record.timestamp,
        "timestamp_ns": record.timestamp_ns,
        "machine_id": record.machine_id,
        "machine_type": record.machine_type,
        "session_id": record.session_id,
        "session_key": session_key(record.machine_id, record.session_id),
        "spindle_speed": record.spindle_speed,
        "vibration": record.vibration,
        "temperature": record.temperature,
        "current": record.current,
        "operating_load": record.operating_load,
        "condition_label": record.condition_label,
        "is_anomaly": record.is_anomaly,
        "is_active": record.active_event_count > 0,
        "active_event_count": record.active_event_count,
        "active_event_ids": list(record.active_event_ids),
        "active_fault_types": list(record.active_fault_types),
        "fault_increased_vibration": record.fault_increased_vibration,
        "fault_temperature_anomaly": record.fault_temperature_anomaly,
        "fault_increased_current": record.fault_increased_current,
        "fault_multi_sensor_fault": record.fault_multi_sensor_fault,
        "data_source": record.data_source,
    }


@dataclass(frozen=True)
class ProcessedDataset:
    samples_by_machine: dict[str, list[dict[str, object]]]
    machine_types: dict[str, str]
    sessions: list[dict[str, object]]
    machines: list[dict[str, object]]
    total_rows: int
    active_rows: int
    event_count: int
    active_definition: str = ACTIVE_DEFINITION


def build_processed(report: ValidationReport) -> ProcessedDataset:
    """Build processed structures from a valid report. Raises on validation errors."""
    if not report.is_valid:
        raise ProcessingError("Cannot process a dataset with validation errors.")
    if not report.parsed_rows:
        raise ProcessingError("No rows are available to process.")

    rows_by_machine: dict[str, list[ParsedRecord]] = {}
    for record in report.parsed_rows:
        rows_by_machine.setdefault(record.machine_id, []).append(record)

    samples_by_machine: dict[str, list[dict[str, object]]] = {}
    machine_types: dict[str, str] = {}
    sessions: list[dict[str, object]] = []
    machines: list[dict[str, object]] = []
    all_event_ids: set[str] = set()

    for machine_id, records in rows_by_machine.items():
        samples = [sample_to_processed(record) for record in records]
        samples_by_machine[machine_id] = samples
        machine_type = records[0].machine_type
        machine_types[machine_id] = machine_type

        # Group contiguous rows by session_id. Validation guarantees 1 s steps
        # inside a session and no reappearing session IDs within a machine.
        session_blocks: list[list[ParsedRecord]] = []
        for record in records:
            if not session_blocks or session_blocks[-1][0].session_id != record.session_id:
                session_blocks.append([record])
            else:
                session_blocks[-1].append(record)

        for block in session_blocks:
            first, last = block[0], block[-1]
            sessions.append({
                "machine_id": machine_id,
                "machine_type": machine_type,
                "session_id": first.session_id,
                "session_key": session_key(machine_id, first.session_id),
                "row_count": len(block),
                "active_row_count": sum(1 for rec in block if rec.active_event_count > 0),
                "start_timestamp": first.timestamp,
                "end_timestamp": last.timestamp,
                "first_source_line": first.source_line,
                "last_source_line": last.source_line,
            })

        machine_event_ids = {event_id for rec in records for event_id in rec.active_event_ids if event_id}
        all_event_ids.update(machine_event_ids)
        machines.append({
            "machine_id": machine_id,
            "machine_type": machine_type,
            "row_count": len(records),
            "session_count": len(session_blocks),
            "active_row_count": sum(1 for rec in records if rec.active_event_count > 0),
            "event_count": len(machine_event_ids),
        })

    total_rows = sum(len(samples) for samples in samples_by_machine.values())
    active_rows = sum(1 for samples in samples_by_machine.values() for sample in samples if sample["is_active"])
    return ProcessedDataset(
        samples_by_machine=samples_by_machine,
        machine_types=machine_types,
        sessions=sessions,
        machines=machines,
        total_rows=total_rows,
        active_rows=active_rows,
        event_count=len(all_event_ids),
    )
