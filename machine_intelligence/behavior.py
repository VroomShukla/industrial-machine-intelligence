"""Phase 2 machine behavior analysis over the Phase 1 processed outputs.

The analysis reads only processed files (per-machine JSONL, sessions.csv,
manifest.json), verifies their checksums and session consistency, and keeps
the two machines separate. Sessions are keyed by (machine_id, session_id);
no calculation joins samples across timestamp gaps.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from . import stats
from .schema import ACTIVE_DEFINITION, FAULT_TYPES, SENSOR_COLUMNS, SESSION_KEY_FORMAT
from .storage import SESSION_FIELDS, sha256_file

ANALYSIS_VERSION = "0.1.0"
ANALYSIS_PHASE = 2
DATA_STATUS = "simulated"
ONE_SECOND_NS = 1_000_000_000
OVERLAP_EVENT_COUNT = 2

STATE_GROUPS: tuple[str, ...] = (
    "all",
    "inactive",
    "normal",
    "normal_regime_change",
    "active",
    "active_single_event",
    "active_double_event",
)
COMPARISON_GROUPS: tuple[str, ...] = (
    "inactive",
    "normal_regime_change",
    "active",
    "active_single_event",
    "active_double_event",
)


class BehaviorError(Exception):
    """Raised when processed inputs are missing, inconsistent, or not analyzable."""


@dataclass(frozen=True)
class AnalysisInput:
    processed_dir: Path
    manifest: dict[str, object]
    manifest_sha256: str
    raw_sha256: str
    machines: dict[str, list[dict[str, object]]]
    machine_types: dict[str, str]
    sessions: list[dict[str, object]]


def _pct(part: float, whole: float) -> float | None:
    return (100.0 * part / whole) if whole else None


def _min_med_max(values: list[float] | list[int]) -> dict[str, float | int] | None:
    if not values:
        return None
    return {"min": min(values), "median": stats.median(values), "max": max(values)}


def _block_info(records: list[dict[str, object]]) -> dict[str, object]:
    first, last = records[0], records[-1]
    return {
        "machine_id": first["machine_id"],
        "machine_type": first["machine_type"],
        "session_id": first["session_id"],
        "session_key": first["session_key"],
        "row_count": len(records),
        "active_row_count": sum(1 for rec in records if rec["is_active"]),
        "start_timestamp": first["timestamp"],
        "end_timestamp": last["timestamp"],
        "first_source_line": first["source_line"],
        "last_source_line": last["source_line"],
    }


def _derive_session_blocks(machines: dict[str, list[dict[str, object]]]) -> dict[str, dict[str, object]]:
    blocks: dict[str, dict[str, object]] = {}
    for samples in machines.values():
        current_key: str | None = None
        current: list[dict[str, object]] = []
        for record in samples:
            key = str(record["session_key"])
            if key != current_key:
                if current_key is not None:
                    blocks[current_key] = _block_info(current)
                if key in blocks:
                    raise BehaviorError(f"Session {key} reappears after another session in the processed samples.")
                current_key = key
                current = []
            current.append(record)
        if current_key is not None:
            blocks[current_key] = _block_info(current)
    return blocks


def load_processed(processed_dir: str | Path) -> AnalysisInput:
    """Load and verify Phase 1 processed outputs. Does not read the raw CSV."""
    processed_dir = Path(processed_dir)
    manifest_path = processed_dir / "manifest.json"
    if not manifest_path.is_file():
        raise BehaviorError(
            f"Processed manifest not found at {manifest_path.as_posix()}. "
            "Run 'python -m machine_intelligence run' first."
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BehaviorError(f"Cannot read processed manifest {manifest_path.as_posix()}: {exc}") from exc
    if not isinstance(manifest, dict) or not isinstance(manifest.get("machines"), list):
        raise BehaviorError("Processed manifest has an unexpected format.")

    processed_files = manifest.get("processed_files", {})
    if isinstance(processed_files, dict):
        for relative, info in processed_files.items():
            path = processed_dir / relative
            if not path.is_file():
                raise BehaviorError(f"Processed file listed in the manifest is missing: {path.as_posix()}")
            expected = info.get("sha256") if isinstance(info, dict) else None
            if expected and sha256_file(path) != expected:
                raise BehaviorError(
                    f"Checksum mismatch for processed file {relative}. Regenerate it with "
                    "'python -m machine_intelligence run'."
                )

    machines: dict[str, list[dict[str, object]]] = {}
    machine_types: dict[str, str] = {}
    for entry in manifest["machines"]:
        if not isinstance(entry, dict):
            raise BehaviorError("Processed manifest contains an invalid machine entry.")
        machine_id = str(entry.get("machine_id", ""))
        machine_type = str(entry.get("machine_type", ""))
        relative = str(entry.get("processed_file", ""))
        if not machine_id or not relative:
            raise BehaviorError("Processed manifest machine entry is missing machine_id or processed_file.")
        path = processed_dir / relative
        if not path.is_file():
            raise BehaviorError(f"Processed samples file is missing: {path.as_posix()}")
        samples: list[dict[str, object]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise BehaviorError(f"Invalid JSON in {relative} line {line_number}: {exc}") from exc
                if record.get("machine_id") != machine_id:
                    raise BehaviorError(f"{relative} line {line_number} has a different machine_id.")
                if not record.get("session_key"):
                    raise BehaviorError(f"{relative} line {line_number} is missing session_key.")
                count = record.get("active_event_count")
                if count not in (0, 1, OVERLAP_EVENT_COUNT):
                    raise BehaviorError(
                        f"{relative} line {line_number} has active_event_count={count!r}; "
                        "Phase 2 analysis is defined for 0, 1, or 2 active events."
                    )
                if record.get("is_active") != (count > 0):
                    raise BehaviorError(
                        f"{relative} line {line_number} has is_active inconsistent with active_event_count."
                    )
                if len(record.get("active_event_ids", [])) != count or len(record.get("active_fault_types", [])) != count:
                    raise BehaviorError(
                        f"{relative} line {line_number} has active event fields inconsistent with active_event_count."
                    )
                samples.append(record)
        expected_rows = entry.get("row_count")
        if expected_rows is not None and len(samples) != expected_rows:
            raise BehaviorError(
                f"{relative} has {len(samples)} samples but the manifest row_count is {expected_rows}."
            )
        machines[machine_id] = samples
        machine_types[machine_id] = machine_type

    if not machines:
        raise BehaviorError("Processed manifest lists no machines.")
    if manifest.get("row_count") is not None and sum(len(v) for v in machines.values()) != manifest["row_count"]:
        raise BehaviorError("Total processed sample count does not match the manifest row_count.")

    sessions_path = processed_dir / "sessions.csv"
    if not sessions_path.is_file():
        raise BehaviorError(f"Processed sessions table is missing: {sessions_path.as_posix()}")
    with sessions_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != SESSION_FIELDS:
            raise BehaviorError("sessions.csv has unexpected columns.")
        raw_sessions = list(reader)
    sessions: list[dict[str, object]] = []
    seen_keys: set[str] = set()
    for raw in raw_sessions:
        row: dict[str, object] = dict(raw)
        for field in ("session_id", "row_count", "active_row_count", "first_source_line", "last_source_line"):
            try:
                row[field] = int(str(row[field]))
            except ValueError as exc:
                raise BehaviorError(f"sessions.csv has a non-integer {field}.") from exc
        key = str(row["session_key"])
        if key in seen_keys:
            raise BehaviorError(f"sessions.csv lists session {key} more than once.")
        seen_keys.add(key)
        sessions.append(row)

    derived = _derive_session_blocks(machines)
    if list(derived) != [str(s["session_key"]) for s in sessions]:
        raise BehaviorError("sessions.csv does not match the session blocks in the processed samples.")
    for row in sessions:
        expected = derived[str(row["session_key"])]
        for field in ("machine_id", "machine_type", "session_id", "row_count", "active_row_count",
                      "start_timestamp", "end_timestamp", "first_source_line", "last_source_line"):
            if row[field] != expected[field]:
                raise BehaviorError(
                    f"sessions.csv mismatch for {row['session_key']} field {field}: "
                    f"{row[field]!r} != {expected[field]!r}."
                )

    source = manifest.get("source", {})
    raw_sha256 = str(source.get("sha256", "")) if isinstance(source, dict) else ""
    return AnalysisInput(
        processed_dir=processed_dir,
        manifest=manifest,
        manifest_sha256=sha256_file(manifest_path),
        raw_sha256=raw_sha256,
        machines=machines,
        machine_types=machine_types,
        sessions=sessions,
    )


def _group_rows(rows: list[dict[str, object]]) -> dict[str, list[dict[str, object]]]:
    return {
        "all": rows,
        "inactive": [r for r in rows if not r["is_active"]],
        "normal": [r for r in rows if r["condition_label"] == "normal"],
        "normal_regime_change": [r for r in rows if r["condition_label"] == "normal_regime_change"],
        "active": [r for r in rows if r["is_active"]],
        "active_single_event": [r for r in rows if r["active_event_count"] == 1],
        "active_double_event": [r for r in rows if r["active_event_count"] == OVERLAP_EVENT_COUNT],
    }


def _summarize_rows(rows: list[dict[str, object]]) -> dict[str, dict[str, float | int] | None]:
    if not rows:
        return {sensor: None for sensor in SENSOR_COLUMNS}
    return {sensor: stats.describe([float(r[sensor]) for r in rows]) for sensor in SENSOR_COLUMNS}


def _correlation_matrix(rows: list[dict[str, object]]) -> dict[str, dict[str, float | None]]:
    matrix: dict[str, dict[str, float | None]] = {}
    for a in SENSOR_COLUMNS:
        matrix[a] = {}
    for i, a in enumerate(SENSOR_COLUMNS):
        for j, b in enumerate(SENSOR_COLUMNS):
            if i == j:
                matrix[a][b] = 1.0 if len(rows) >= 2 else None
            else:
                matrix[a][b] = stats.pearson(
                    [float(r[a]) for r in rows], [float(r[b]) for r in rows]
                )
    return matrix


def _analyse_sessions(data: AnalysisInput) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    samples_by_key: dict[str, list[dict[str, object]]] = {}
    for samples in data.machines.values():
        for record in samples:
            samples_by_key.setdefault(str(record["session_key"]), []).append(record)

    session_rows: list[dict[str, object]] = []
    session_sensor_rows: list[dict[str, object]] = []
    previous_end_ns: dict[str, int] = {}

    for session in data.sessions:
        key = str(session["session_key"])
        samples = samples_by_key[key]
        first, last = samples[0], samples[-1]
        n = len(samples)
        start_ns, end_ns = int(first["timestamp_ns"]), int(last["timestamp_ns"])
        duration = (end_ns - start_ns) / 1e9
        if abs(duration - (n - 1)) > 1e-6:
            raise BehaviorError(f"Session {key} does not have contiguous 1 Hz samples.")
        active = sum(1 for r in samples if r["is_active"])
        event_ids = sorted({eid for r in samples for eid in r["active_event_ids"]})
        previous = previous_end_ns.get(str(session["machine_id"]))
        gap = None if previous is None else (start_ns - previous) / 1e9
        if gap is not None and gap <= 0:
            raise BehaviorError(f"Session {key} does not start after the previous session of the same machine.")
        previous_end_ns[str(session["machine_id"])] = end_ns
        session_rows.append({
            "machine_id": session["machine_id"],
            "machine_type": session["machine_type"],
            "session_id": session["session_id"],
            "session_key": key,
            "start_timestamp": session["start_timestamp"],
            "end_timestamp": session["end_timestamp"],
            "start_timestamp_ns": start_ns,
            "end_timestamp_ns": end_ns,
            "sample_count": n,
            "duration_seconds": duration,
            "active_sample_count": active,
            "active_percentage": _pct(active, n),
            "event_count": len(event_ids),
            "event_ids": event_ids,
            "gap_before_seconds": gap,
        })
        for sensor in SENSOR_COLUMNS:
            row: dict[str, object] = {
                "machine_id": session["machine_id"],
                "session_id": session["session_id"],
                "session_key": key,
                "sensor": sensor,
            }
            row.update(stats.describe([float(r[sensor]) for r in samples]))
            session_sensor_rows.append(row)

    machine_summary: dict[str, object] = {}
    for machine_id, machine_type in data.machine_types.items():
        rows = [r for r in session_rows if r["machine_id"] == machine_id]
        gaps = [float(r["gap_before_seconds"]) for r in rows if r["gap_before_seconds"] is not None]
        eventful = [r for r in rows if int(r["event_count"]) > 0]
        counts_by_events = Counter(int(r["event_count"]) for r in rows)
        session_medians: dict[str, dict[str, float]] = {}
        for sensor in SENSOR_COLUMNS:
            medians = [
                float(r["median"]) for r in session_sensor_rows
                if r["machine_id"] == machine_id and r["sensor"] == sensor
            ]
            session_medians[sensor] = {
                "min": min(medians), "median": stats.median(medians), "max": max(medians),
            }
        gap_summary: dict[str, object] = {"count": len(gaps), "total_seconds": sum(gaps)}
        gap_summary.update(_min_med_max(gaps) or {"min": None, "median": None, "max": None})
        machine_summary[machine_id] = {
            "session_count": len(rows),
            "sample_count": _min_med_max([int(r["sample_count"]) for r in rows]),
            "duration_seconds": _min_med_max([float(r["duration_seconds"]) for r in rows]),
            "active_percentage_all_sessions": _min_med_max([float(r["active_percentage"]) for r in rows]),
            "sessions_with_events": len(eventful),
            "sessions_with_events_percentage": _pct(len(eventful), len(rows)),
            "sessions_by_event_count": {str(k): counts_by_events[k] for k in sorted(counts_by_events)},
            "eventful_session_active_percentage": _min_med_max(
                [float(r["active_percentage"]) for r in eventful]
            ),
            "gap_before_seconds": gap_summary,
            "first_session_start": rows[0]["start_timestamp"],
            "last_session_end": rows[-1]["end_timestamp"],
            "wall_span_seconds": (
                (int(rows[-1]["end_timestamp_ns"]) - int(rows[0]["start_timestamp_ns"])) / 1e9
            ),
            "session_median_value_ranges": session_medians,
            "sessions_with_events_list": [r["session_id"] for r in eventful],
        }
    return session_rows, session_sensor_rows, machine_summary


def _analyse_events(
    data: AnalysisInput,
    session_rows: list[dict[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object], dict[str, object], dict[str, str]]:
    machine_order = {machine_id: i for i, machine_id in enumerate(data.machines)}
    sessions_by_key = {str(s["session_key"]): s for s in session_rows}

    event_rows: dict[str, list[dict[str, object]]] = {}
    event_types: dict[str, str] = {}
    for samples in data.machines.values():
        for record in samples:
            for event_id, fault_type in zip(record["active_event_ids"], record["active_fault_types"]):
                known = event_types.get(event_id)
                if known is not None and known != fault_type:
                    raise BehaviorError(f"Event {event_id} has conflicting fault types in the processed samples.")
                event_types[event_id] = fault_type
                event_rows.setdefault(event_id, []).append(record)

    events: list[dict[str, object]] = []
    ordered_ids = sorted(
        event_rows,
        key=lambda e: (machine_order.get(str(event_rows[e][0]["machine_id"]), 99), e),
    )
    for event_id in ordered_ids:
        records = sorted(event_rows[event_id], key=lambda r: int(r["timestamp_ns"]))
        machines = {r["machine_id"] for r in records}
        keys = {r["session_key"] for r in records}
        if len(machines) != 1 or len(keys) != 1:
            raise BehaviorError(f"Event {event_id} spans more than one machine or session.")
        for previous, current in zip(records, records[1:]):
            if int(current["timestamp_ns"]) - int(previous["timestamp_ns"]) != ONE_SECOND_NS:
                raise BehaviorError(f"Event {event_id} is not a contiguous 1 Hz span.")
        first, last = records[0], records[-1]
        n = len(records)
        session = sessions_by_key[str(first["session_key"])]
        session_start = int(session["start_timestamp_ns"])
        overlap_records = [r for r in records if r["active_event_count"] == OVERLAP_EVENT_COUNT]
        overlap_start = overlap_end = None
        if overlap_records:
            overlap_start = (int(overlap_records[0]["timestamp_ns"]) - session_start) / 1e9
            overlap_end = (int(overlap_records[-1]["timestamp_ns"]) - session_start) / 1e9
        events.append({
            "machine_id": first["machine_id"],
            "machine_type": first["machine_type"],
            "event_id": event_id,
            "fault_type": event_types[event_id],
            "session_id": first["session_id"],
            "session_key": first["session_key"],
            "start_timestamp": first["timestamp"],
            "end_timestamp": last["timestamp"],
            "start_timestamp_ns": int(first["timestamp_ns"]),
            "end_timestamp_ns": int(last["timestamp_ns"]),
            "start_offset_seconds": (int(first["timestamp_ns"]) - session_start) / 1e9,
            "end_offset_seconds": (int(last["timestamp_ns"]) - session_start) / 1e9,
            "sample_count": n,
            "duration_seconds": (int(last["timestamp_ns"]) - int(first["timestamp_ns"])) / 1e9,
            "overlap_sample_count": len(overlap_records),
            "solo_sample_count": n - len(overlap_records),
            "always_overlapped": len(overlap_records) == n,
            "overlap_start_offset_seconds": overlap_start,
            "overlap_end_offset_seconds": overlap_end,
            "sensor_means": {
                sensor: stats.mean([float(r[sensor]) for r in records]) for sensor in SENSOR_COLUMNS
            },
        })

    pair_rows: dict[tuple[str, str], list[dict[str, object]]] = {}
    for samples in data.machines.values():
        for record in samples:
            if record["active_event_count"] == OVERLAP_EVENT_COUNT:
                ids = tuple(sorted(str(v) for v in record["active_event_ids"]))
                pair_rows.setdefault(ids, []).append(record)
    overlap_pairs: list[dict[str, object]] = []
    for ids in sorted(pair_rows, key=lambda p: (machine_order.get(str(pair_rows[p][0]["machine_id"]), 99), p)):
        records = pair_rows[ids]
        if len({r["session_key"] for r in records}) != 1:
            raise BehaviorError(f"Overlap pair {ids} spans more than one session.")
        first, last = records[0], records[-1]
        overlap_pairs.append({
            "machine_id": first["machine_id"],
            "event_id_a": ids[0],
            "event_id_b": ids[1],
            "fault_type_a": event_types[ids[0]],
            "fault_type_b": event_types[ids[1]],
            "session_id": first["session_id"],
            "session_key": first["session_key"],
            "start_timestamp": first["timestamp"],
            "end_timestamp": last["timestamp"],
            "shared_sample_count": len(records),
        })

    active_rows_total = sum(1 for samples in data.machines.values() for r in samples if r["is_active"])
    double_rows = sum(len(v) for v in pair_rows.values())
    event_sample_total = sum(int(e["sample_count"]) for e in events)
    if double_rows != sum(
        1 for samples in data.machines.values() for r in samples
        if r["active_event_count"] == OVERLAP_EVENT_COUNT
    ):
        raise BehaviorError("Overlap pair counts do not match double-event sample counts.")
    if event_sample_total != sum(
        int(r["active_event_count"]) for samples in data.machines.values() for r in samples
    ):
        raise BehaviorError("Event sample totals do not match active_event_count sums.")

    per_machine: dict[str, object] = {}
    for machine_id, samples in data.machines.items():
        machine_events = [e for e in events if e["machine_id"] == machine_id]
        machine_sessions = [s for s in session_rows if s["machine_id"] == machine_id]
        active_rows = sum(1 for r in samples if r["is_active"])
        machine_double = sum(1 for r in samples if r["active_event_count"] == OVERLAP_EVENT_COUNT)
        by_type = {ft: sum(1 for e in machine_events if e["fault_type"] == ft) for ft in FAULT_TYPES}
        per_machine[machine_id] = {
            "event_count": len(machine_events),
            "events_by_type": by_type,
            "event_sample_count": sum(int(e["sample_count"]) for e in machine_events),
            "event_sample_count_stats": _min_med_max([int(e["sample_count"]) for e in machine_events]),
            "event_duration_seconds_stats": _min_med_max(
                [float(e["duration_seconds"]) for e in machine_events]
            ),
            "double_event_rows": machine_double,
            "double_event_share_of_active_percentage": _pct(machine_double, active_rows),
            "overlap_pair_count": sum(1 for p in overlap_pairs if p["machine_id"] == machine_id),
            "always_overlapped_events": [e["event_id"] for e in machine_events if e["always_overlapped"]],
            "sessions_with_events": sum(1 for s in machine_sessions if int(s["event_count"]) > 0),
            "sessions_with_one_event": sum(1 for s in machine_sessions if int(s["event_count"]) == 1),
            "sessions_with_two_events": sum(1 for s in machine_sessions if int(s["event_count"]) == 2),
            "events_by_type_sorted": [
                {
                    "fault_type": ft,
                    "event_count": by_type[ft],
                    "sample_counts": [
                        int(e["sample_count"]) for e in machine_events if e["fault_type"] == ft
                    ],
                }
                for ft in FAULT_TYPES
            ],
            "single_event_rows_by_type": {
                ft: sum(
                    1 for r in samples
                    if r["active_event_count"] == 1 and r["active_fault_types"][0] == ft
                )
                for ft in FAULT_TYPES
            },
        }

    global_summary: dict[str, object] = {
        "event_count": len(events),
        "events_by_type": {
            ft: sum(1 for e in events if e["fault_type"] == ft) for ft in FAULT_TYPES
        },
        "event_sample_count_total": event_sample_total,
        "active_rows_with_any_event": active_rows_total,
        "double_event_rows": double_rows,
        "overlap_pair_count": len(overlap_pairs),
        "overlap_share_of_active_percentage": _pct(double_rows, active_rows_total),
        "overlap_share_of_event_samples_percentage": _pct(double_rows, event_sample_total),
        "always_overlapped_events": [e["event_id"] for e in events if e["always_overlapped"]],
        "sessions_with_events": sum(1 for s in session_rows if int(s["event_count"]) > 0),
        "sessions_with_one_event": sum(1 for s in session_rows if int(s["event_count"]) == 1),
        "sessions_with_two_events": sum(1 for s in session_rows if int(s["event_count"]) == 2),
        "event_sample_count_stats": _min_med_max([int(e["sample_count"]) for e in events]),
        "event_duration_seconds_stats": _min_med_max([float(e["duration_seconds"]) for e in events]),
    }
    return events, overlap_pairs, global_summary, per_machine, event_types


def _state_comparisons(groups: dict[str, list[dict[str, object]]]) -> dict[str, object]:
    normal_rows = groups["normal"]
    inactive_rows = groups["inactive"]
    if not normal_rows or not inactive_rows:
        return {name: {sensor: None for sensor in SENSOR_COLUMNS} for name in COMPARISON_GROUPS}
    normal = {sensor: stats.describe([float(r[sensor]) for r in normal_rows]) for sensor in SENSOR_COLUMNS}
    inactive = {sensor: stats.describe([float(r[sensor]) for r in inactive_rows]) for sensor in SENSOR_COLUMNS}
    result: dict[str, object] = {}
    for name in COMPARISON_GROUPS:
        rows = groups[name]
        entry: dict[str, object] = {}
        for sensor in SENSOR_COLUMNS:
            if not rows:
                entry[sensor] = None
                continue
            values = [float(r[sensor]) for r in rows]
            group_mean = stats.mean(values)
            group_median = stats.median(values)
            n_stat, i_stat = normal[sensor], inactive[sensor]
            entry[sensor] = {
                "n": len(values),
                "mean": group_mean,
                "median": group_median,
                "mean_diff_vs_normal": group_mean - n_stat["mean"],
                "median_diff_vs_normal": group_median - n_stat["median"],
                "standardized_mean_diff_vs_normal": (
                    (group_mean - n_stat["mean"]) / n_stat["sd"] if n_stat["sd"] else None
                ),
                "mean_diff_vs_inactive": group_mean - i_stat["mean"],
                "median_diff_vs_inactive": group_median - i_stat["median"],
                "standardized_mean_diff_vs_inactive": (
                    (group_mean - i_stat["mean"]) / i_stat["sd"] if i_stat["sd"] else None
                ),
            }
        result[name] = entry
    return result


def _single_event_type_effects(
    rows: list[dict[str, object]],
    normal_rows: list[dict[str, object]],
) -> dict[str, object]:
    baseline = (
        {sensor: stats.describe([float(r[sensor]) for r in normal_rows]) for sensor in SENSOR_COLUMNS}
        if normal_rows else {}
    )
    result: dict[str, object] = {}
    for fault_type in FAULT_TYPES:
        group = [
            r for r in rows
            if r["active_event_count"] == 1 and r["active_fault_types"] and r["active_fault_types"][0] == fault_type
        ]
        entry: dict[str, object] = {"sample_count": len(group), "sensors": {}}
        for sensor in SENSOR_COLUMNS:
            if not group or sensor not in baseline:
                entry["sensors"][sensor] = None
                continue
            values = [float(r[sensor]) for r in group]
            described = stats.describe(values)
            base = baseline[sensor]
            entry["sensors"][sensor] = {
                "n": described["n"],
                "mean": described["mean"],
                "sd": described["sd"],
                "median": described["median"],
                "normal_mean": base["mean"],
                "normal_sd": base["sd"],
                "mean_diff": described["mean"] - base["mean"],
                "median_diff": described["median"] - base["median"],
                "standardized_mean_diff": (
                    (described["mean"] - base["mean"]) / base["sd"] if base["sd"] else None
                ),
            }
        result[fault_type] = entry
    return result


def _variance_by_session(samples: list[dict[str, object]]) -> dict[str, object]:
    by_session: dict[str, list[dict[str, object]]] = {}
    for record in samples:
        by_session.setdefault(str(record["session_key"]), []).append(record)
    result: dict[str, object] = {}
    for sensor in SENSOR_COLUMNS:
        groups = [[float(r[sensor]) for r in records] for records in by_session.values()]
        result[sensor] = stats.variance_decomposition(groups)
    return result


def _lag1_normal(samples: list[dict[str, object]]) -> dict[str, object]:
    by_session: dict[str, list[dict[str, object]]] = {}
    for record in samples:
        by_session.setdefault(str(record["session_key"]), []).append(record)
    runs: list[list[dict[str, object]]] = []
    for records in by_session.values():
        current: list[dict[str, object]] = []
        for record in records:
            if not record["is_active"] and record["condition_label"] == "normal":
                current.append(record)
            else:
                if len(current) >= 2:
                    runs.append(current)
                current = []
        if len(current) >= 2:
            runs.append(current)
    return {
        sensor: stats.lag1_autocorrelation([[float(r[sensor]) for r in run] for run in runs])
        for sensor in SENSOR_COLUMNS
    }


def _histograms(samples: list[dict[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    total = len(samples)
    for sensor in SENSOR_COLUMNS:
        hist = stats.histogram([float(r[sensor]) for r in samples], bins=30)
        result[sensor] = {
            "bin_edges": hist["bin_edges"],
            "counts": hist["counts"],
            "percent": [100.0 * count / total for count in hist["counts"]],
        }
    return result


def _analyse_regime(
    data: AnalysisInput,
    session_rows: list[dict[str, object]],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    sessions_by_key = {str(s["session_key"]): s for s in session_rows}
    all_runs: list[dict[str, object]] = []
    per_machine: dict[str, object] = {}
    for machine_id, samples in data.machines.items():
        runs: list[list[dict[str, object]]] = []
        current: list[dict[str, object]] = []
        for record in samples:
            if record["condition_label"] == "normal_regime_change":
                if current and (
                    current[-1]["session_key"] != record["session_key"]
                    or int(record["timestamp_ns"]) - int(current[-1]["timestamp_ns"]) != ONE_SECOND_NS
                ):
                    runs.append(current)
                    current = []
                current.append(record)
            elif current:
                runs.append(current)
                current = []
        if current:
            runs.append(current)
        regime_rows = [r for r in samples if r["condition_label"] == "normal_regime_change"]
        normal_rows = [r for r in samples if r["condition_label"] == "normal"]
        normal_stats = (
            {sensor: stats.describe([float(r[sensor]) for r in normal_rows]) for sensor in SENSOR_COLUMNS}
            if normal_rows else {}
        )
        run_means: list[dict[str, float]] = []
        for index, run in enumerate(runs, 1):
            first, last = run[0], run[-1]
            session = sessions_by_key[str(first["session_key"])]
            session_start = int(session["start_timestamp_ns"])
            means = {sensor: stats.mean([float(r[sensor]) for r in run]) for sensor in SENSOR_COLUMNS}
            run_means.append(means)
            all_runs.append({
                "machine_id": machine_id,
                "session_id": first["session_id"],
                "session_key": first["session_key"],
                "run_index": index,
                "start_timestamp": first["timestamp"],
                "end_timestamp": last["timestamp"],
                "start_offset_seconds": (int(first["timestamp_ns"]) - session_start) / 1e9,
                "sample_count": len(run),
                "duration_seconds": (int(last["timestamp_ns"]) - int(first["timestamp_ns"])) / 1e9,
                "active_sample_count": sum(1 for r in run if r["is_active"]),
                "sensor_means": means,
            })
        regime_stats = (
            {sensor: stats.describe([float(r[sensor]) for r in regime_rows]) for sensor in SENSOR_COLUMNS}
            if regime_rows else {}
        )
        vs_normal: dict[str, object] = {}
        above: dict[str, int] = {}
        below: dict[str, int] = {}
        for sensor in SENSOR_COLUMNS:
            if sensor in normal_stats and sensor in regime_stats:
                n_stat, r_stat = normal_stats[sensor], regime_stats[sensor]
                vs_normal[sensor] = {
                    "normal_mean": n_stat["mean"],
                    "normal_sd": n_stat["sd"],
                    "regime_mean": r_stat["mean"],
                    "regime_sd": r_stat["sd"],
                    "mean_diff": r_stat["mean"] - n_stat["mean"],
                    "standardized_mean_diff": (
                        (r_stat["mean"] - n_stat["mean"]) / n_stat["sd"] if n_stat["sd"] else None
                    ),
                }
                above[sensor] = sum(1 for m in run_means if m[sensor] > n_stat["mean"])
                below[sensor] = sum(1 for m in run_means if m[sensor] < n_stat["mean"])
            else:
                vs_normal[sensor] = None
        event_sessions = {
            int(s["session_id"]) for s in session_rows
            if s["machine_id"] == machine_id and int(s["event_count"]) > 0
        }
        per_machine[machine_id] = {
            "row_count": len(regime_rows),
            "run_count": len(runs),
            "run_sample_counts": sorted({len(run) for run in runs}),
            "run_sample_count_stats": _min_med_max([len(run) for run in runs]),
            "session_ids": [int(run[0]["session_id"]) for run in runs],
            "active_sample_count": sum(1 for r in regime_rows if r["is_active"]),
            "is_anomaly_sample_count": sum(1 for r in regime_rows if r["is_anomaly"] == 1),
            "vs_normal": vs_normal,
            "runs_above_normal_mean": above,
            "runs_below_normal_mean": below,
            "event_sessions_overlap": sorted({int(run[0]["session_id"]) for run in runs} & event_sessions),
        }
    return all_runs, per_machine


def _analyse_unusual(data: AnalysisInput) -> tuple[list[dict[str, object]], dict[str, object]]:
    records: list[dict[str, object]] = []
    per_machine: dict[str, object] = {}
    for machine_id, samples in data.machines.items():
        load_rows = [r for r in samples if float(r["operating_load"]) > 1.0]
        zero_rows = [r for r in samples if float(r["vibration"]) == 0.0]
        flagged_lines: set[int] = set()
        for record in samples:
            flags: list[str] = []
            if float(record["operating_load"]) > 1.0:
                flags.append("operating_load_above_one")
            if float(record["vibration"]) == 0.0:
                flags.append("vibration_zero")
            for flag in flags:
                flagged_lines.add(int(record["source_line"]))
                records.append({
                    "flag": flag,
                    "machine_id": machine_id,
                    "session_id": record["session_id"],
                    "session_key": record["session_key"],
                    "source_line": record["source_line"],
                    "timestamp": record["timestamp"],
                    "condition_label": record["condition_label"],
                    "is_active": record["is_active"],
                    "active_event_count": record["active_event_count"],
                    "operating_load": record["operating_load"],
                    "vibration": record["vibration"],
                })

        def summarize(rows: list[dict[str, object]], label: str, sensor: str) -> dict[str, object]:
            values = [float(r[sensor]) for r in rows]
            labels = Counter(str(r["condition_label"]) for r in rows)
            sessions = Counter(int(r["session_id"]) for r in rows)
            return {
                "count": len(rows),
                "share_of_machine_rows_percentage": _pct(len(rows), len(samples)),
                "min_value": min(values) if values else None,
                "max_value": max(values) if values else None,
                "active_count": sum(1 for r in rows if r["is_active"]),
                "inactive_count": sum(1 for r in rows if not r["is_active"]),
                "by_condition_label": {k: labels[k] for k in sorted(labels)},
                "session_sample_counts": {str(k): sessions[k] for k in sorted(sessions)},
                "session_count": len(sessions),
                "description": label,
            }

        kept = [r for r in samples if int(r["source_line"]) not in flagged_lines]
        sensitivity: dict[str, object] = {}
        for sensor in SENSOR_COLUMNS:
            mean_all = stats.mean([float(r[sensor]) for r in samples])
            mean_kept = stats.mean([float(r[sensor]) for r in kept]) if kept else None
            sensitivity[sensor] = {
                "mean_all": mean_all,
                "mean_without_flagged_rows": mean_kept,
                "difference": (mean_kept - mean_all) if mean_kept is not None else None,
                "percent_change": (
                    _pct(mean_kept - mean_all, mean_all) if mean_kept is not None and mean_all else None
                ),
            }
        per_machine[machine_id] = {
            "operating_load_above_one": summarize(
                load_rows, "operating_load > 1.0; no valid range is documented", "operating_load"
            ),
            "vibration_zero": summarize(
                zero_rows, "vibration == 0.0; no valid range is documented", "vibration"
            ),
            "flagged_row_count": len(flagged_lines),
            "sensitivity_removing_flagged_rows": sensitivity,
        }
    return records, per_machine


def _machine_comparison(
    machines_out: dict[str, dict[str, object]],
) -> dict[str, object]:
    comparison: dict[str, object] = {
        "note": (
            "Stored sensor values have undocumented units and may use machine-specific scales. "
            "Compare values within one machine; do not treat raw values as directly comparable "
            "physical measurements."
        ),
        "machines": {},
    }
    for machine_id, info in machines_out.items():
        session_summary = info["session_summary"]
        events_info = info["events"]
        comparison["machines"][machine_id] = {  # type: ignore[index]
            "machine_type": info["machine_type"],
            "row_count": info["row_count"],
            "session_count": session_summary["session_count"],  # type: ignore[index]
            "active_row_count": info["active_row_count"],
            "active_percentage": info["active_percentage"],
            "event_count": events_info["event_count"],  # type: ignore[index]
            "events_by_type": events_info["events_by_type"],  # type: ignore[index]
            "sessions_with_events": session_summary["sessions_with_events"],  # type: ignore[index]
            "sessions_with_events_percentage": session_summary["sessions_with_events_percentage"],  # type: ignore[index]
            "double_event_share_of_active_percentage": events_info["double_event_share_of_active_percentage"],  # type: ignore[index]
            "always_overlapped_events": events_info["always_overlapped_events"],  # type: ignore[index]
            "sensor_all_rows": {
                sensor: {
                    key: info["sensor_summary"]["all"][sensor][key]  # type: ignore[index]
                    for key in ("min", "p25", "median", "p75", "max")
                }
                for sensor in SENSOR_COLUMNS
            },
            "sensor_normal_rows": {
                sensor: {
                    key: info["sensor_summary"]["normal"][sensor][key]  # type: ignore[index]
                    for key in ("min", "p25", "median", "p75", "max")
                }
                for sensor in SENSOR_COLUMNS
            },
        }
    ranges = {
        machine_id: {
            "min": info["sensor_summary"]["all"]["spindle_speed"]["min"],  # type: ignore[index]
            "max": info["sensor_summary"]["all"]["spindle_speed"]["max"],  # type: ignore[index]
        }
        for machine_id, info in machines_out.items()
    }
    values = list(ranges.values())
    overlap = any(
        not (a["max"] < b["min"] or b["max"] < a["min"])  # type: ignore[operator]
        for i, a in enumerate(values) for b in values[i + 1:]
    )
    comparison["spindle_speed_stored_range_overlap"] = overlap
    comparison["spindle_speed_stored_ranges"] = ranges
    return comparison


def build_summary(data: AnalysisInput) -> dict[str, object]:
    """Compute all Phase 2 analysis tables and summaries from verified processed data."""
    session_rows, session_sensor_rows, session_summary = _analyse_sessions(data)
    events, overlap_pairs, event_summary, event_per_machine, _event_types = _analyse_events(data, session_rows)
    regime_runs, regime_per_machine = _analyse_regime(data, session_rows)
    unusual_records, unusual_per_machine = _analyse_unusual(data)

    machines_out: dict[str, dict[str, object]] = {}
    for machine_id, samples in data.machines.items():
        groups = _group_rows(samples)
        active_rows = sum(1 for r in samples if r["is_active"])
        machines_out[machine_id] = {
            "machine_type": data.machine_types[machine_id],
            "row_count": len(samples),
            "active_row_count": active_rows,
            "active_percentage": _pct(active_rows, len(samples)),
            "inactive_row_count": len(samples) - active_rows,
            "normal_row_count": len(groups["normal"]),
            "normal_regime_change_row_count": len(groups["normal_regime_change"]),
            "session_summary": session_summary[machine_id],
            "events": event_per_machine[machine_id],
            "sensor_summary": {name: _summarize_rows(rows) for name, rows in groups.items()},
            "state_comparisons": _state_comparisons(groups),
            "single_event_type_effects": _single_event_type_effects(samples, groups["normal"]),
            "correlations": {
                "all_rows": _correlation_matrix(samples),
                "normal_rows": _correlation_matrix(groups["normal"]),
            },
            "variance_decomposition": _variance_by_session(samples),
            "lag1_autocorrelation_normal": _lag1_normal(samples),
            "histograms": _histograms(samples),
            "regime_change": regime_per_machine[machine_id],
            "unusual_values": unusual_per_machine[machine_id],
        }

    total_rows = sum(len(samples) for samples in data.machines.values())
    active_total = sum(1 for samples in data.machines.values() for r in samples if r["is_active"])
    validation = data.manifest.get("validation", {})
    if not isinstance(validation, dict):
        validation = {}
    dataset = {
        "row_count": total_rows,
        "active_row_count": active_total,
        "active_percentage": _pct(active_total, total_rows),
        "inactive_row_count": total_rows - active_total,
        "session_count": len(session_rows),
        "event_count": len(events),
        "machine_count": len(data.machines),
        "machine_ids": list(data.machines),
        "validation_warning_count": validation.get("warning_count"),
        "validation_warnings_by_code": validation.get("warnings_by_code", {}),
    }
    return {
        "analysis": {
            "name": "Machine Behavior Analysis",
            "phase": ANALYSIS_PHASE,
            "analysis_version": ANALYSIS_VERSION,
            "data_status": DATA_STATUS,
            "active_definition": ACTIVE_DEFINITION,
            "session_key_format": SESSION_KEY_FORMAT,
            "source": {
                "raw_sha256": data.raw_sha256,
                "processed_manifest_sha256": data.manifest_sha256,
                "processed_dir": data.processed_dir.as_posix(),
                "raw_row_count": data.manifest.get("row_count"),
            },
            "definitions": {
                "session_duration": "last sample timestamp minus first sample timestamp = sample_count - 1 seconds (1 Hz)",
                "event_duration": "last event sample timestamp minus first event sample timestamp = event sample_count - 1 seconds",
                "quantile_method": "linear interpolation between order statistics at index (n - 1) * p",
                "sample_sd": "sample standard deviation with n - 1 denominator",
                "standardized_mean_difference": "(group mean - normal mean) / normal sample SD, within one machine",
                "normal_baseline": "rows with condition_label == 'normal' (inactive, no active event)",
                "variance_decomposition_eta_squared": "between-session sum of squares / total sum of squares, one-way with sessions as groups",
                "lag1_autocorrelation": "Pearson correlation of adjacent 1 Hz values inside normal-only runs within a session",
                "overlap": "row with active_event_count == 2",
            },
        },
        "dataset": dataset,
        "sessions": session_rows,
        "session_sensor_summary": session_sensor_rows,
        "events": events,
        "overlap_pairs": overlap_pairs,
        "event_summary": event_summary,
        "regime_runs": regime_runs,
        "unusual_records": unusual_records,
        "machines": machines_out,
        "comparison": _machine_comparison(machines_out),
    }
