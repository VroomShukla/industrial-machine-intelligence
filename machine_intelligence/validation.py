"""Row, timestamp, session, and event validation with separate warnings and errors.

Rules come from docs/data_dictionary.md and reports/phase0_data_audit.md.
No sensor valid ranges are invented. Sensor values are only checked as finite
numbers; known unusual values are warnings.
"""

from __future__ import annotations

import calendar
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime

from .ingestion import RawDataset
from .schema import (
    ACTIVE_FAULT_LABELS,
    BINARY_FLAG_COLUMNS,
    CONDITION_LABELS,
    DOCUMENTED_DATA_SOURCES,
    DOCUMENTED_MACHINE_TYPES,
    DOCUMENTED_MACHINES,
    EVENT_FIELD_COLUMNS,
    EXPECTED_COLUMNS,
    FAULT_FLAG_COLUMNS,
    FAULT_TYPES,
    INACTIVE_CONDITION_LABELS,
    REQUIRED_NONEMPTY_COLUMNS,
    SENSOR_COLUMNS,
)

ERROR = "error"
WARNING = "warning"
ONE_SECOND_NS = 1_000_000_000

TIMESTAMP_PATTERN = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2}) (\d{2}):(\d{2}):(\d{2})\.(\d{9})$"
)
DECIMAL_PATTERN = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")
UNSIGNED_INT_PATTERN = re.compile(r"^\d+$")
MISSING_TOKENS = frozenset({"na", "nan", "null", "none", "n/a"})


def parse_timestamp_ns(text: str) -> int:
    """Parse YYYY-MM-DD HH:MM:SS.nnnnnnnnn into integer nanoseconds.

    The timestamp is naive. Epoch arithmetic treats the fields as UTC only to
    compute exact differences; it does not assign a timezone to the data.
    """
    match = TIMESTAMP_PATTERN.match(text)
    if not match:
        raise ValueError("expected format YYYY-MM-DD HH:MM:SS.nnnnnnnnn")
    year, month, day, hour, minute, second, frac = match.groups()
    dt = datetime(int(year), int(month), int(day), int(hour), int(minute), int(second))
    seconds = calendar.timegm((dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second, 0, 0, 0))
    return seconds * ONE_SECOND_NS + int(frac)


def parse_decimal(text: str) -> float:
    """Parse a strict finite decimal number (no nan, inf, or underscores)."""
    if not DECIMAL_PATTERN.match(text):
        raise ValueError("not a decimal number")
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("not finite")
    return value


@dataclass(frozen=True)
class Issue:
    severity: str
    code: str
    message: str
    line: int | None = None
    column: str | None = None
    value: str | None = None

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
        }
        if self.line is not None:
            result["line"] = self.line
        if self.column is not None:
            result["column"] = self.column
        if self.value is not None:
            result["value"] = self.value
        return result


@dataclass(frozen=True)
class ParsedRecord:
    """A row with all 19 fields parsed to documented types."""

    source_line: int
    timestamp: str
    timestamp_ns: int
    machine_id: str
    machine_type: str
    spindle_speed: float
    vibration: float
    temperature: float
    current: float
    operating_load: float
    condition_label: str
    is_anomaly: int
    session_id: int
    active_event_count: int
    active_event_ids: tuple[str, ...]
    active_fault_types: tuple[str, ...]
    fault_increased_vibration: int
    fault_temperature_anomaly: int
    fault_increased_current: int
    fault_multi_sensor_fault: int
    data_source: str


@dataclass
class ValidationReport:
    source_path: str
    source_sha256: str
    source_size_bytes: int
    header: tuple[str, ...]
    rows_read: int
    issues: list[Issue] = field(default_factory=list)
    empty_cells_by_column: dict[str, int] = field(default_factory=dict)
    required_empty_cells: int = 0
    missing_value_token_count: int = 0
    duplicate_exact_row_count: int = 0
    duplicate_exact_row_examples: list[int] = field(default_factory=list)
    duplicate_machine_timestamp_count: int = 0
    duplicate_machine_timestamp_examples: list[int] = field(default_factory=list)
    parsed_rows: list[ParsedRecord] = field(default_factory=list)
    machine_summary: dict[str, dict[str, object]] = field(default_factory=dict)

    @property
    def errors(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.severity == ERROR]

    @property
    def warnings(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.severity == WARNING]

    @property
    def is_valid(self) -> bool:
        return not any(issue.severity == ERROR for issue in self.issues)

    @property
    def rows_with_errors(self) -> int:
        return len({issue.line for issue in self.errors if issue.line is not None})

    def errors_by_code(self) -> dict[str, int]:
        return dict(sorted(Counter(issue.code for issue in self.errors).items()))

    def warnings_by_code(self) -> dict[str, int]:
        return dict(sorted(Counter(issue.code for issue in self.warnings).items()))

    def to_dict(self) -> dict[str, object]:
        def sort_key(issue: Issue) -> tuple[int, int, str]:
            return (
                0 if issue.line is None else issue.line,
                0 if issue.severity == ERROR else 1,
                issue.code,
            )

        return {
            "source": {
                "path": self.source_path,
                "sha256": self.source_sha256,
                "size_bytes": self.source_size_bytes,
            },
            "header": list(self.header),
            "is_valid": self.is_valid,
            "rows_read": self.rows_read,
            "rows_parsed": len(self.parsed_rows),
            "rows_with_errors": self.rows_with_errors,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "errors_by_code": self.errors_by_code(),
            "warnings_by_code": self.warnings_by_code(),
            "missing_values": {
                "empty_cells_by_column": self.empty_cells_by_column,
                "required_empty_cells": self.required_empty_cells,
                "missing_value_tokens": self.missing_value_token_count,
            },
            "duplicates": {
                "exact_row_count": self.duplicate_exact_row_count,
                "exact_row_examples": self.duplicate_exact_row_examples,
                "machine_timestamp_count": self.duplicate_machine_timestamp_count,
                "machine_timestamp_examples": self.duplicate_machine_timestamp_examples,
            },
            "machine_summary": self.machine_summary,
            "issues": [issue.to_dict() for issue in sorted(self.issues, key=sort_key)],
        }


def validate_dataset(raw: RawDataset) -> ValidationReport:
    """Validate all rows and return a report. Never discards or rewrites data."""
    report = ValidationReport(
        source_path=raw.path.as_posix(),
        source_sha256=raw.sha256,
        source_size_bytes=raw.size_bytes,
        header=raw.header,
        rows_read=len(raw.records),
    )
    empty_counts: dict[str, int] = {col: 0 for col in EXPECTED_COLUMNS}
    for col in raw.header:
        empty_counts.setdefault(col, 0)

    def err(code: str, message: str, line: int | None = None, column: str | None = None,
            value: str | None = None) -> None:
        report.issues.append(Issue(ERROR, code, message, line, column, value))

    def warn(code: str, message: str, line: int | None = None, column: str | None = None,
             value: str | None = None) -> None:
        report.issues.append(Issue(WARNING, code, message, line, column, value))

    if raw.bom_present:
        warn("utf8_bom_present", "File starts with a UTF-8 byte order mark; it was accepted.")
    if not raw.records:
        err("no_data_rows", "File contains a header but no data rows.")

    # --- Header checks ---
    header = raw.header
    header_counts = Counter(header)
    for name in header:
        if header_counts[name] > 1:
            err("duplicate_column_name", f"Header contains duplicate column {name!r}.", column=name)
            header_counts[name] = 0  # report once
    missing_columns = [col for col in EXPECTED_COLUMNS if col not in header]
    for col in missing_columns:
        err("missing_required_column", f"Required column {col!r} is missing.", column=col)
    extra_columns = list(dict.fromkeys(col for col in header if col not in EXPECTED_COLUMNS))
    for col in extra_columns:
        err("unexpected_column", f"Unexpected column {col!r} is not in the documented schema.", column=col)
    has_duplicate_columns = len(set(header)) != len(header)
    header_ok = not missing_columns and not extra_columns and not has_duplicate_columns
    if header_ok and tuple(header) != EXPECTED_COLUMNS:
        warn("column_order_mismatch", "Column order differs from the documented order; rows are mapped by name.")

    unexpected_data_sources: set[str] = set()

    def validate_row(row: dict[str, str], line: int) -> ParsedRecord | None:
        missing_token = False
        for col in EXPECTED_COLUMNS:
            value = row[col]
            if value != "" and value.strip().lower() in MISSING_TOKENS:
                err("missing_value_token", f"Column {col!r} contains a missing-value token.", line, col, value)
                report.missing_value_token_count += 1
                missing_token = True
        if missing_token:
            return None

        ok = True
        timestamp_raw = row["timestamp"]
        timestamp_ns: int | None = None
        if timestamp_raw == "":
            err("missing_required_value", "Required column 'timestamp' is empty.", line, "timestamp", "")
            ok = False
        else:
            try:
                timestamp_ns = parse_timestamp_ns(timestamp_raw)
            except ValueError as exc:
                err("invalid_timestamp", f"Invalid timestamp: {exc}.", line, "timestamp", timestamp_raw)
                ok = False

        machine_id = row["machine_id"]
        machine_type = row["machine_type"]
        condition_label = row["condition_label"]
        data_source = row["data_source"]
        for col in ("machine_id", "machine_type", "condition_label", "data_source"):
            if row[col] == "":
                err("missing_required_value", f"Required column {col!r} is empty.", line, col, "")
                ok = False

        sensor_values: dict[str, float | None] = {}
        for col in SENSOR_COLUMNS:
            value_raw = row[col]
            if value_raw == "":
                err("missing_required_value", f"Required column {col!r} is empty.", line, col, "")
                sensor_values[col] = None
                ok = False
                continue
            try:
                sensor_values[col] = parse_decimal(value_raw)
            except ValueError:
                err("invalid_numeric", f"Column {col!r} is not a finite decimal number.", line, col, value_raw)
                sensor_values[col] = None
                ok = False

        def parse_uint(col: str) -> int | None:
            value_raw = row[col]
            if value_raw == "":
                err("missing_required_value", f"Required column {col!r} is empty.", line, col, "")
                return None
            if not UNSIGNED_INT_PATTERN.match(value_raw):
                err("invalid_integer", f"Column {col!r} is not a non-negative integer.", line, col, value_raw)
                return None
            return int(value_raw)

        session_id = parse_uint("session_id")
        active_event_count = parse_uint("active_event_count")
        if session_id is None or active_event_count is None:
            ok = False

        flags: dict[str, int | None] = {}
        for col in BINARY_FLAG_COLUMNS:
            value_raw = row[col]
            if value_raw == "":
                err("missing_required_value", f"Required column {col!r} is empty.", line, col, "")
                flags[col] = None
                ok = False
            elif value_raw not in ("0", "1"):
                err("invalid_binary_flag", f"Column {col!r} must be '0' or '1'; got {value_raw!r}.", line, col, value_raw)
                flags[col] = None
                ok = False
            else:
                flags[col] = int(value_raw)

        if not ok or timestamp_ns is None or session_id is None or active_event_count is None:
            return None
        sensor = {col: float(sensor_values[col]) for col in SENSOR_COLUMNS}  # type: ignore[arg-type]

        # --- Event identifiers and fault types ---
        ids_raw = row["active_event_ids"]
        types_raw = row["active_fault_types"]
        event_ids = tuple(ids_raw.split("|")) if ids_raw != "" else ()
        fault_types = tuple(types_raw.split("|")) if types_raw != "" else ()
        if any(part == "" for part in event_ids):
            err("invalid_event_ids_format", "active_event_ids contains an empty segment.", line, "active_event_ids", ids_raw)
        if any(part == "" for part in fault_types):
            err("invalid_fault_types_format", "active_fault_types contains an empty segment.", line, "active_fault_types", types_raw)
        if len(set(event_ids)) != len(event_ids):
            err("duplicate_active_event_id", "active_event_ids lists the same event ID more than once.", line, "active_event_ids", ids_raw)
        if len(set(fault_types)) != len(fault_types):
            err("duplicate_active_fault_type", "active_fault_types lists the same fault type more than once.", line, "active_fault_types", types_raw)

        event_id_re = re.compile(rf"^{re.escape(machine_id)}-EV\d{{3}}$")
        for event_id in event_ids:
            if event_id == "":
                continue
            if not event_id_re.match(event_id):
                err("invalid_event_id", f"Event ID {event_id!r} does not match '<machine_id>-EV<NNN>'.", line, "active_event_ids", event_id)
        for fault_type in fault_types:
            if fault_type == "":
                continue
            if fault_type not in FAULT_TYPES:
                err("unknown_fault_type", f"Fault type {fault_type!r} is not documented.", line, "active_fault_types", fault_type)

        if active_event_count != len(event_ids):
            err("active_event_count_mismatch_ids",
                f"active_event_count={active_event_count} but active_event_ids has {len(event_ids)} entries.",
                line, "active_event_count", str(active_event_count))
        if active_event_count != len(fault_types):
            err("active_event_count_mismatch_types",
                f"active_event_count={active_event_count} but active_fault_types has {len(fault_types)} entries.",
                line, "active_event_count", str(active_event_count))
        if active_event_count > 2:
            warn("unexpected_active_event_count",
                 "active_event_count is outside the Phase 0 observed range 0-2; no upper limit is implied.",
                 line, "active_event_count", str(active_event_count))

        is_active = active_event_count > 0
        if flags["is_anomaly"] != int(is_active):
            err("is_anomaly_active_mismatch",
                f"is_anomaly={flags['is_anomaly']} but active_event_count={active_event_count}; active means active_event_count > 0.",
                line, "is_anomaly", str(flags["is_anomaly"]))

        if condition_label not in CONDITION_LABELS:
            warn("unexpected_condition_label",
                 f"Condition label {condition_label!r} is not in the documented set.", line, "condition_label", condition_label)
        if is_active:
            if condition_label not in fault_types:
                err("condition_label_not_active_fault_type",
                    f"Active row has condition_label={condition_label!r}, which is not one of its active fault types {list(fault_types)}.",
                    line, "condition_label", condition_label)
        elif condition_label in ACTIVE_FAULT_LABELS:
            err("condition_label_active_mismatch",
                f"Inactive row has fault condition_label={condition_label!r}.", line, "condition_label", condition_label)

        for fault_type in FAULT_TYPES:
            flag_col = FAULT_FLAG_COLUMNS[fault_type]
            expected = 1 if fault_type in fault_types else 0
            if flags[flag_col] != expected:
                err("fault_flag_mismatch",
                    f"{flag_col}={flags[flag_col]} but active_fault_types implies {expected}.",
                    line, flag_col, str(flags[flag_col]))

        if data_source not in DOCUMENTED_DATA_SOURCES and data_source not in unexpected_data_sources:
            warn("unexpected_data_source",
                 f"data_source={data_source!r} is not the documented value 'simulated'; verify provenance.",
                 line, "data_source", data_source)
            unexpected_data_sources.add(data_source)

        # --- Values that are unusual but have no documented valid range ---
        if sensor["operating_load"] > 1.0:
            warn("operating_load_above_one",
                 "operating_load > 1.0. No valid range is documented; flagged because Phase 0 asks how to interpret values above 1.0.",
                 line, "operating_load", row["operating_load"])
        if sensor["vibration"] == 0.0:
            warn("vibration_zero",
                 "vibration is exactly 0. No valid range is documented; flagged because Phase 0 asks how to interpret zero values.",
                 line, "vibration", row["vibration"])
        for col in SENSOR_COLUMNS:
            if sensor[col] < 0:
                warn("negative_sensor_value",
                     f"{col} is negative. No valid range is documented.", line, col, row[col])

        return ParsedRecord(
            source_line=line,
            timestamp=timestamp_raw,
            timestamp_ns=timestamp_ns,
            machine_id=machine_id,
            machine_type=machine_type,
            spindle_speed=sensor["spindle_speed"],
            vibration=sensor["vibration"],
            temperature=sensor["temperature"],
            current=sensor["current"],
            operating_load=sensor["operating_load"],
            condition_label=condition_label,
            is_anomaly=int(flags["is_anomaly"]),
            session_id=session_id,
            active_event_count=active_event_count,
            active_event_ids=event_ids,
            active_fault_types=fault_types,
            fault_increased_vibration=int(flags["fault_increased_vibration"]),
            fault_temperature_anomaly=int(flags["fault_temperature_anomaly"]),
            fault_increased_current=int(flags["fault_increased_current"]),
            fault_multi_sensor_fault=int(flags["fault_multi_sensor_fault"]),
            data_source=data_source,
        )

    # --- Row loop ---
    seen_full_rows: dict[tuple[str, ...], int] = {}
    parsed_rows: list[ParsedRecord] = []
    for record in raw.records:
        fields = record.fields
        line = record.line_number
        if len(fields) != len(header):
            err("wrong_field_count", f"Row has {len(fields)} fields; expected {len(header)}.", line)
            continue
        for name, value in zip(header, fields):
            if value == "":
                empty_counts[name] = empty_counts.get(name, 0) + 1
        row_key = tuple(fields)
        if row_key in seen_full_rows:
            report.duplicate_exact_row_count += 1
            if len(report.duplicate_exact_row_examples) < 5:
                report.duplicate_exact_row_examples.append(line)
            err("duplicate_exact_row", f"Exact duplicate of CSV line {seen_full_rows[row_key]}.", line)
        else:
            seen_full_rows[row_key] = line
        if not header_ok:
            continue
        parsed = validate_row(dict(zip(header, fields)), line)
        if parsed is not None:
            parsed_rows.append(parsed)

    report.parsed_rows = parsed_rows
    report.empty_cells_by_column = empty_counts
    report.required_empty_cells = sum(empty_counts.get(col, 0) for col in REQUIRED_NONEMPTY_COLUMNS)

    # --- Duplicate (machine_id, timestamp) ---
    seen_mt: dict[tuple[str, str], int] = {}
    for rec in parsed_rows:
        key = (rec.machine_id, rec.timestamp)
        if key in seen_mt:
            report.duplicate_machine_timestamp_count += 1
            if len(report.duplicate_machine_timestamp_examples) < 5:
                report.duplicate_machine_timestamp_examples.append(rec.source_line)
            err("duplicate_timestamp",
                f"Duplicate (machine_id, timestamp); first seen at line {seen_mt[key]}.", rec.source_line, "timestamp", rec.timestamp)
        else:
            seen_mt[key] = rec.source_line

    # --- Machine identity checks ---
    machine_types: dict[str, str] = {}
    seen_unknown_machines: set[str] = set()
    seen_unknown_types: set[str] = set()
    for rec in parsed_rows:
        if rec.machine_id not in machine_types:
            machine_types[rec.machine_id] = rec.machine_type
        elif machine_types[rec.machine_id] != rec.machine_type:
            err("machine_type_conflict",
                f"machine_id {rec.machine_id!r} maps to both {machine_types[rec.machine_id]!r} and {rec.machine_type!r}.",
                rec.source_line, "machine_type", rec.machine_type)
        if rec.machine_id not in DOCUMENTED_MACHINES and rec.machine_id not in seen_unknown_machines:
            warn("unexpected_machine_id", f"machine_id {rec.machine_id!r} is not in the documented Phase 0 set.",
                 rec.source_line, "machine_id", rec.machine_id)
            seen_unknown_machines.add(rec.machine_id)
        if rec.machine_id in DOCUMENTED_MACHINES and rec.machine_type != DOCUMENTED_MACHINES[rec.machine_id]:
            err("documented_machine_mapping_mismatch",
                f"Documented machine_id {rec.machine_id!r} requires machine_type {DOCUMENTED_MACHINES[rec.machine_id]!r}.",
                rec.source_line, "machine_type", rec.machine_type)
        if rec.machine_type not in DOCUMENTED_MACHINE_TYPES and rec.machine_type not in seen_unknown_types:
            warn("unexpected_machine_type", f"machine_type {rec.machine_type!r} is not in the documented Phase 0 set.",
                 rec.source_line, "machine_type", rec.machine_type)
            seen_unknown_types.add(rec.machine_type)

    last_machine: str | None = None
    seen_machine_blocks: set[str] = set()
    warned_interleaved: set[str] = set()
    for rec in parsed_rows:
        if rec.machine_id != last_machine:
            if last_machine is not None:
                seen_machine_blocks.add(last_machine)
            if rec.machine_id in seen_machine_blocks and rec.machine_id not in warned_interleaved:
                warn("machine_rows_interleaved",
                     f"Rows for machine {rec.machine_id!r} appear in more than one non-adjacent block.",
                     rec.source_line, "machine_id", rec.machine_id)
                warned_interleaved.add(rec.machine_id)
            last_machine = rec.machine_id

    # --- Timestamp ordering and session boundaries, separately per machine ---
    by_machine: dict[str, list[ParsedRecord]] = {}
    for rec in parsed_rows:
        by_machine.setdefault(rec.machine_id, []).append(rec)

    for machine_id, records in by_machine.items():
        previous: ParsedRecord | None = None
        closed_sessions: set[int] = set()
        for rec in records:
            if previous is None:
                previous = rec
                continue
            delta = rec.timestamp_ns - previous.timestamp_ns
            if delta < 0:
                err("timestamp_decreasing",
                    f"Timestamp is earlier than line {previous.source_line} for the same machine.",
                    rec.source_line, "timestamp", rec.timestamp)
            elif delta > 0:
                if rec.session_id == previous.session_id:
                    if delta != ONE_SECOND_NS:
                        err("in_session_step_not_1s",
                            f"Rows in the same session are {delta / 1e9:.9f} s apart; expected exactly 1.000000000 s.",
                            rec.source_line, "timestamp", rec.timestamp)
                else:
                    if rec.session_id in closed_sessions:
                        err("session_id_not_contiguous",
                            f"session_id {rec.session_id} for machine {machine_id!r} reappears after another session (line {previous.source_line} has session_id {previous.session_id}).",
                            rec.source_line, "session_id", str(rec.session_id))
                    if delta <= ONE_SECOND_NS:
                        warn("session_boundary_without_gap",
                             f"Session changed from {previous.session_id} to {rec.session_id} with only {delta / 1e9:.9f} s between timestamps.",
                             rec.source_line, "timestamp", rec.timestamp)
            if rec.session_id != previous.session_id:
                closed_sessions.add(previous.session_id)
            previous = rec

    # --- Event type consistency across single-event and overlapping rows ---
    eligible: list[ParsedRecord] = []
    for rec in parsed_rows:
        if rec.active_event_count != len(rec.active_event_ids) or rec.active_event_count != len(rec.active_fault_types):
            continue
        if rec.active_event_count not in (1, 2):
            continue
        event_id_re = re.compile(rf"^{re.escape(rec.machine_id)}-EV\d{{3}}$")
        if not all(event_id_re.match(event_id) for event_id in rec.active_event_ids):
            continue
        if not all(fault_type in FAULT_TYPES for fault_type in rec.active_fault_types):
            continue
        if len(set(rec.active_event_ids)) != len(rec.active_event_ids) or len(set(rec.active_fault_types)) != len(rec.active_fault_types):
            continue
        eligible.append(rec)

    known_types: dict[str, str] = {}
    known_lines: dict[str, int] = {}
    pending: list[ParsedRecord] = []
    reported_conflicts: set[tuple[int, str]] = set()
    for rec in eligible:
        if rec.active_event_count == 1:
            event_id, fault_type = rec.active_event_ids[0], rec.active_fault_types[0]
            if event_id in known_types and known_types[event_id] != fault_type:
                err("event_type_conflict",
                    f"Event {event_id} has fault type {known_types[event_id]!r} from line {known_lines[event_id]} and {fault_type!r} here.",
                    rec.source_line, "active_fault_types", fault_type)
            else:
                known_types[event_id] = fault_type
                known_lines[event_id] = rec.source_line
        else:
            pending.append(rec)

    changed = True
    while changed:
        changed = False
        for rec in pending:
            first_id, second_id = rec.active_event_ids
            first_type, second_type = rec.active_fault_types
            first_known = known_types.get(first_id)
            second_known = known_types.get(second_id)
            if first_known is not None and second_known is not None:
                continue
            if first_known is not None:
                if first_known != first_type:
                    key = (rec.source_line, "event_type_conflict")
                    if key not in reported_conflicts:
                        err("event_type_conflict",
                            f"Event {first_id} has type {first_known!r}, but the row lists {first_type!r} first.",
                            rec.source_line, "active_fault_types", "|".join(rec.active_fault_types))
                        reported_conflicts.add(key)
                elif second_id not in known_types:
                    known_types[second_id] = second_type
                    known_lines[second_id] = rec.source_line
                    changed = True
            elif second_known is not None:
                if second_known != second_type:
                    key = (rec.source_line, "event_type_conflict")
                    if key not in reported_conflicts:
                        err("event_type_conflict",
                            f"Event {second_id} has type {second_known!r}, but the row lists {second_type!r} second.",
                            rec.source_line, "active_fault_types", "|".join(rec.active_fault_types))
                        reported_conflicts.add(key)
                elif first_id not in known_types:
                    known_types[first_id] = first_type
                    known_lines[first_id] = rec.source_line
                    changed = True

    for rec in pending:
        first_id, second_id = rec.active_event_ids
        first_type, second_type = rec.active_fault_types
        if first_id in known_types and second_id in known_types:
            expected = (known_types[first_id], known_types[second_id])
            if (first_type, second_type) != expected:
                key = (rec.source_line, "fault_type_order_mismatch")
                if key not in reported_conflicts:
                    err("fault_type_order_mismatch",
                        f"active_fault_types {list(rec.active_fault_types)} do not match event ID order types {list(expected)}.",
                        rec.source_line, "active_fault_types", "|".join(rec.active_fault_types))
                    reported_conflicts.add(key)
        else:
            for event_id in (first_id, second_id):
                if event_id not in known_types:
                    key = (rec.source_line, "event_type_unresolved")
                    if key not in reported_conflicts:
                        warn("event_type_unresolved",
                             f"Event {event_id} has no single-event row and its fault type could not be inferred from overlaps.",
                             rec.source_line, "active_event_ids", event_id)
                        reported_conflicts.add(key)

    # --- Summary per machine (from parsed rows) ---
    for machine_id, records in by_machine.items():
        sessions = {rec.session_id for rec in records}
        active_rows = sum(1 for rec in records if rec.active_event_count > 0)
        event_ids = {event_id for rec in records for event_id in rec.active_event_ids if event_id}
        report.machine_summary[machine_id] = {
            "machine_type": machine_types.get(machine_id, records[0].machine_type),
            "rows": len(records),
            "sessions": len(sessions),
            "active_rows": active_rows,
            "events": len(event_ids),
        }
    return report
