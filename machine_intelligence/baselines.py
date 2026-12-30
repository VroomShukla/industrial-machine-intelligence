"""Phase 3 statistical baselines over verified Phase 1 processed outputs.

The module keeps the two simulated machines separate. For each machine it
splits sessions chronologically, fits unsupervised baselines on the training
sessions only, fixes thresholds from training scores only, and evaluates on
the later sessions. Synthetic labels are not used for fitting, scoring, or
threshold selection. They are used for evaluation and for one post-fitting
diagnostic of training rows flagged at the fixed threshold.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import stats
from .behavior import AnalysisInput, BehaviorError
from .schema import ACTIVE_DEFINITION, FAULT_TYPES, SENSOR_COLUMNS

BASELINE_VERSION = "0.1.0"
BASELINE_PHASE = 3
DATA_STATUS = "simulated"

METHODS: tuple[str, ...] = ("global_zscore", "robust_mad", "rolling_robust")
METHOD_LABELS: dict[str, str] = {
    "global_zscore": "Global z-score (simple baseline)",
    "robust_mad": "Robust median/MAD",
    "rolling_robust": "Causal rolling robust (30 s)",
}
METHOD_DESCRIPTIONS: dict[str, str] = {
    "global_zscore": (
        "Simple baseline: per-machine, per-sensor training mean and sample SD. "
        "Score is the maximum absolute z-score over the five sensors. Threshold is "
        "the training score quantile at the fixed alarm budget."
    ),
    "robust_mad": (
        "Per-machine, per-sensor training median and scaled MAD (1.4826 x MAD). "
        "Score is the maximum absolute robust z-score over the five sensors. "
        "Threshold is the training score quantile at the fixed alarm budget."
    ),
    "rolling_robust": (
        "Causal within-session comparison: each sample is compared with the median "
        "and scaled MAD of up to the previous 30 samples of the same sensor in the "
        "same session. At least 10 prior samples are required; shorter histories use "
        "the training robust median and scale. Score is the maximum over sensors. "
        "Threshold is the training rolling-score quantile at the fixed alarm budget. "
        "Histories reset at every session boundary and never cross a timestamp gap."
    ),
}

TRAIN_SESSION_FRACTION = 0.5
PRIMARY_TRAIN_ALARM_RATE = 0.05
SENSITIVITY_TRAIN_ALARM_RATES: tuple[float, ...] = (0.01, 0.02, 0.05, 0.10)
ROLLING_WINDOW_SAMPLES = 30
ROLLING_MIN_HISTORY = 10
MAD_SCALE = 1.4826
EPISODE_MERGE_GAP_SECONDS = 10.0
EPSILON_SCALE = 1e-9
ONE_SECOND_NS = 1_000_000_000


class BaselineError(Exception):
    """Raised when Phase 3 inputs or evaluation structures are not usable."""


@dataclass(frozen=True)
class SensorParameters:
    location: float
    scale: float
    raw_mad: float | None = None
    scale_type: str = "sample_sd"


@dataclass(frozen=True)
class MachineBaselineModel:
    machine_id: str
    zscore: dict[str, SensorParameters]
    robust: dict[str, SensorParameters]


def _pct(part: float, whole: float) -> float | None:
    return (100.0 * part / whole) if whole else None


def _ratio(part: float, whole: float) -> float | None:
    return (part / whole) if whole else None


def _is_active(row: dict[str, object]) -> bool:
    count = int(row.get("active_event_count", 0))  # type: ignore[arg-type]
    is_active = bool(row.get("is_active", count > 0))
    if is_active != (count > 0):
        raise BaselineError("Row has is_active inconsistent with active_event_count.")
    return count > 0


def _sensor_values(rows: list[dict[str, object]], sensor: str) -> list[float]:
    return [float(row[sensor]) for row in rows]


def fit_machine_model(machine_id: str, training_rows: list[dict[str, object]]) -> MachineBaselineModel:
    """Fit all per-sensor training parameters using sensors only (no labels)."""
    if not training_rows:
        raise BaselineError(f"No training rows for machine {machine_id}.")
    zscore: dict[str, SensorParameters] = {}
    robust: dict[str, SensorParameters] = {}
    for sensor in SENSOR_COLUMNS:
        values = _sensor_values(training_rows, sensor)
        center = stats.mean(values)
        sd = stats.sample_sd(values, center)
        median = stats.median(values)
        raw_mad = stats.median([abs(value - median) for value in values])
        scaled_mad = MAD_SCALE * raw_mad
        zscore[sensor] = SensorParameters(
            location=center,
            scale=sd if sd > 0 else EPSILON_SCALE,
            raw_mad=None,
            scale_type="sample_sd",
        )
        robust[sensor] = SensorParameters(
            location=median,
            scale=scaled_mad if scaled_mad > 0 else EPSILON_SCALE,
            raw_mad=raw_mad,
            scale_type="scaled_mad",
        )
    return MachineBaselineModel(machine_id=machine_id, zscore=zscore, robust=robust)


def score_static_sensor_scores(
    rows: list[dict[str, object]],
    parameters: dict[str, SensorParameters],
) -> list[dict[str, float]]:
    """Return per-sensor absolute standardized deviations for each row."""
    result: list[dict[str, float]] = []
    for row in rows:
        scores: dict[str, float] = {}
        for sensor in SENSOR_COLUMNS:
            params = parameters[sensor]
            scores[sensor] = abs(float(row[sensor]) - params.location) / params.scale
        result.append(scores)
    return result


def score_rolling_sensor_scores(
    session_blocks: list[tuple[str, list[dict[str, object]]]],
    fallback: dict[str, SensorParameters],
    window: int = ROLLING_WINDOW_SAMPLES,
    min_history: int = ROLLING_MIN_HISTORY,
) -> list[dict[str, float]]:
    """Return causal within-session robust deviations, using only prior samples.

    History resets for every session block. A sample is never compared with a
    future sample or with a sample from another session. If the local MAD is
    zero, the training robust scale is used; if the history is shorter than
    min_history, the training robust median and scale are used for that sample.
    """
    if window < 1:
        raise BaselineError("Rolling window must be at least 1 sample.")
    if min_history < 1:
        raise BaselineError("Rolling minimum history must be at least 1 sample.")
    result: list[dict[str, float]] = []
    for _session_key, block in session_blocks:
        history: dict[str, list[float]] = {sensor: [] for sensor in SENSOR_COLUMNS}
        for row in block:
            scores: dict[str, float] = {}
            for sensor in SENSOR_COLUMNS:
                value = float(row[sensor])
                prior = history[sensor][-window:]
                if len(prior) >= min_history:
                    location = stats.median(prior)
                    local_mad = stats.median([abs(item - location) for item in prior])
                    scale = MAD_SCALE * local_mad
                    if scale <= 0:
                        scale = fallback[sensor].scale
                else:
                    location = fallback[sensor].location
                    scale = fallback[sensor].scale
                scores[sensor] = abs(value - location) / scale
                history[sensor].append(value)
            result.append(scores)
    return result


def max_sensor_score(sensor_scores: dict[str, float]) -> float:
    return max(sensor_scores[sensor] for sensor in SENSOR_COLUMNS)


def calibrate_threshold(scores: list[float], train_alarm_rate: float) -> dict[str, float | int]:
    """Set a score threshold from training scores only.

    The threshold is the linear-interpolated quantile at 1 - train_alarm_rate.
    A row is flagged when score > threshold.
    """
    if not 0.0 < train_alarm_rate < 1.0:
        raise ValueError("train_alarm_rate must be strictly between 0 and 1.")
    if not scores:
        raise BaselineError("Cannot calibrate a threshold without training scores.")
    score_quantile = 1.0 - train_alarm_rate
    threshold = stats.quantile(scores, score_quantile)
    flagged = sum(1 for score in scores if score > threshold)
    return {
        "train_alarm_rate": train_alarm_rate,
        "score_quantile": score_quantile,
        "threshold": threshold,
        "training_flagged_rows": flagged,
        "training_flagged_percentage": _pct(flagged, len(scores)),
    }


def training_flag_diagnostic(
    machine_id: str,
    method: str,
    rows: list[dict[str, object]],
    flags: list[bool],
    threshold: float,
    train_alarm_rate: float = PRIMARY_TRAIN_ALARM_RATE,
) -> dict[str, object]:
    """Describe the label composition of training rows flagged at a fixed threshold.

    This is a post-fitting diagnostic only. The flags must already be fixed by
    the trained model and threshold; labels are read only to classify the
    flagged rows afterward. It does not fit, filter, score, select thresholds,
    or change any existing result.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}.")
    if len(rows) != len(flags):
        raise ValueError("rows and flags must have equal length.")
    totals = {"active_event": 0, "normal": 0, "normal_regime_change": 0}
    flagged = {"active_event": 0, "normal": 0, "normal_regime_change": 0}
    for row, flag in zip(rows, flags):
        if _is_active(row):
            category = "active_event"
        else:
            label = str(row.get("condition_label"))
            if label not in ("normal", "normal_regime_change"):
                raise BaselineError(
                    "Non-active training row has label "
                    f"{label!r}; expected normal or normal_regime_change."
                )
            category = label
        totals[category] += 1
        if flag:
            flagged[category] += 1
    total_flagged = sum(flagged.values())
    result: dict[str, object] = {
        "machine_id": machine_id,
        "method": method,
        "train_alarm_rate": train_alarm_rate,
        "threshold": threshold,
        "training_rows": len(rows),
        "flagged_training_rows": total_flagged,
        "flagged_training_percentage": _pct(total_flagged, len(rows)),
    }
    for category in ("active_event", "normal", "normal_regime_change"):
        result[f"{category}_rows_total"] = totals[category]
        result[f"{category}_rows_flagged"] = flagged[category]
        result[f"{category}_flagged_percentage_of_flagged_rows"] = _pct(
            flagged[category], total_flagged
        )
        result[f"{category}_flagged_percentage_of_category_rows"] = _pct(
            flagged[category], totals[category]
        )
    return result


def split_sessions_into_blocks(samples: list[dict[str, object]]) -> list[tuple[str, list[dict[str, object]]]]:
    """Group contiguous rows by session_key, rejecting a reappearing session."""
    blocks: list[tuple[str, list[dict[str, object]]]] = []
    seen: set[str] = set()
    current_key: str | None = None
    for row in samples:
        key = str(row.get("session_key", ""))
        if not key:
            raise BaselineError("Row is missing session_key.")
        if key != current_key:
            if key in seen:
                raise BaselineError(f"Session {key} reappears after another session.")
            seen.add(key)
            blocks.append((key, []))
            current_key = key
        blocks[-1][1].append(row)
    if not blocks:
        raise BaselineError("Machine has no samples.")
    return blocks


def split_train_eval_blocks(
    blocks: list[tuple[str, list[dict[str, object]]]],
    train_fraction: float = TRAIN_SESSION_FRACTION,
) -> tuple[list[tuple[str, list[dict[str, object]]]], list[tuple[str, list[dict[str, object]]]]]:
    """Chronological session-level split; no session is divided."""
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be strictly between 0 and 1.")
    if len(blocks) < 2:
        raise BaselineError("At least two sessions per machine are required for a training/evaluation split.")
    n_train = int(math.floor(len(blocks) * train_fraction))
    n_train = max(1, min(len(blocks) - 1, n_train))
    return blocks[:n_train], blocks[n_train:]


def flatten_blocks(blocks: list[tuple[str, list[dict[str, object]]]]) -> list[dict[str, object]]:
    return [row for _key, block in blocks for row in block]


def classification_metrics(
    true_active: list[bool],
    flags: list[bool],
) -> dict[str, float | int | None]:
    """Row-level confusion counts and metrics."""
    if len(true_active) != len(flags):
        raise ValueError("true_active and flags must have equal length.")
    tp = sum(1 for truth, flag in zip(true_active, flags) if truth and flag)
    fp = sum(1 for truth, flag in zip(true_active, flags) if not truth and flag)
    fn = sum(1 for truth, flag in zip(true_active, flags) if truth and not flag)
    tn = sum(1 for truth, flag in zip(true_active, flags) if not truth and not flag)
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    if precision is None or recall is None:
        f1 = None
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2.0 * precision * recall / (precision + recall)
    return {
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "false_positive_rate": _ratio(fp, fp + tn),
    }


def collect_eval_events(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Collect distinct events from evaluation rows, checking session integrity."""
    raw: dict[str, dict[str, object]] = {}
    for index, row in enumerate(rows):
        event_ids = list(row.get("active_event_ids", []))  # type: ignore[arg-type]
        fault_types = list(row.get("active_fault_types", []))  # type: ignore[arg-type]
        if len(event_ids) != len(fault_types):
            raise BaselineError("active_event_ids and active_fault_types have different lengths.")
        for event_id in event_ids:
            event_id = str(event_id)
            entry = raw.get(event_id)
            if entry is None:
                entry = {"event_id": event_id, "row_indices": [], "fault_type": None, "session_keys": set()}
                raw[event_id] = entry
            entry["row_indices"].append(index)  # type: ignore[union-attr]
            entry["session_keys"].add(str(row["session_key"]))  # type: ignore[union-attr]
        for event_id, fault_type in zip(event_ids, fault_types):
            entry = raw[str(event_id)]
            existing = entry["fault_type"]
            if existing is not None and existing != fault_type:
                raise BaselineError(f"Event {event_id} has conflicting fault types.")
            entry["fault_type"] = fault_type
    events: list[dict[str, object]] = []
    for event_id, entry in raw.items():
        session_keys = entry["session_keys"]
        if len(session_keys) != 1:  # type: ignore[arg-type]
            raise BaselineError(f"Event {event_id} spans more than one session.")
        indices = list(entry["row_indices"])  # type: ignore[arg-type]
        if len(indices) != len(set(indices)):
            raise BaselineError(f"Event {event_id} appears twice on the same row.")
        indices.sort()
        event_rows = [rows[index] for index in indices]
        first, last = event_rows[0], event_rows[-1]
        timestamps = [int(item["timestamp_ns"]) for item in event_rows]
        if any(b - a != ONE_SECOND_NS for a, b in zip(timestamps, timestamps[1:])):
            raise BaselineError(f"Event {event_id} is not a contiguous 1 Hz span.")
        events.append({
            "event_id": event_id,
            "fault_type": entry["fault_type"],
            "session_id": first["session_id"],
            "session_key": first["session_key"],
            "start_timestamp": first["timestamp"],
            "end_timestamp": last["timestamp"],
            "start_timestamp_ns": timestamps[0],
            "end_timestamp_ns": timestamps[-1],
            "source_line": first["source_line"],
            "sample_count": len(event_rows),
            "overlap_sample_count": sum(1 for row in event_rows if int(row["active_event_count"]) == 2),
            "row_indices": indices,
            "first_index": indices[0],
        })
    events.sort(key=lambda event: (int(event["first_index"]), str(event["event_id"])))
    return events


def artifact_events(rows: list[dict[str, object]]) -> set[str]:
    """Event IDs present in a row set, for split-overlap checks."""
    return {
        str(event_id)
        for row in rows
        for event_id in list(row.get("active_event_ids", []))  # type: ignore[arg-type]
    }


def event_detection_rows(
    machine_id: str,
    method: str,
    rows: list[dict[str, object]],
    events: list[dict[str, object]],
    flags: list[bool],
) -> list[dict[str, object]]:
    """Build per-event detection rows. An event is detected if any event sample is flagged."""
    result: list[dict[str, object]] = []
    for event in events:
        indices = list(event["row_indices"])  # type: ignore[arg-type]
        flagged_indices = [index for index in indices if flags[index]]
        detected = bool(flagged_indices)
        first_flagged = rows[flagged_indices[0]] if flagged_indices else None
        latency = (
            (int(first_flagged["timestamp_ns"]) - int(event["start_timestamp_ns"])) / 1e9
            if first_flagged is not None
            else None
        )
        result.append({
            "method": method,
            "machine_id": machine_id,
            "event_id": event["event_id"],
            "fault_type": event["fault_type"],
            "session_id": event["session_id"],
            "session_key": event["session_key"],
            "start_timestamp": event["start_timestamp"],
            "end_timestamp": event["end_timestamp"],
            "sample_count": event["sample_count"],
            "overlap_sample_count": event["overlap_sample_count"],
            "detected": detected,
            "flagged_event_samples": len(flagged_indices),
            "flagged_event_sample_percentage": _pct(len(flagged_indices), int(event["sample_count"])),
            "first_flagged_timestamp": first_flagged["timestamp"] if first_flagged is not None else None,
            "first_flagged_source_line": first_flagged["source_line"] if first_flagged is not None else None,
            "detection_latency_seconds": latency,
        })
    return result


def summarize_events(
    events: list[dict[str, object]],
    per_event_rows: list[dict[str, object]],
) -> dict[str, object]:
    detected = [row for row in per_event_rows if row["detected"]]
    missed_ids = [str(row["event_id"]) for row in per_event_rows if not row["detected"]]
    by_type: dict[str, dict[str, object]] = {}
    for fault_type in FAULT_TYPES:
        rows_for_type = [row for row in per_event_rows if row["fault_type"] == fault_type]
        detected_for_type = [row for row in rows_for_type if row["detected"]]
        by_type[fault_type] = {
            "event_count": len(rows_for_type),
            "detected_event_count": len(detected_for_type),
            "event_recall": _ratio(len(detected_for_type), len(rows_for_type)),
        }
    latencies = [
        float(row["detection_latency_seconds"]) for row in detected
        if row["detection_latency_seconds"] is not None
    ]
    flagged_percentages = [
        float(row["flagged_event_sample_percentage"]) for row in detected
        if row["flagged_event_sample_percentage"] is not None
    ]
    return {
        "eval_event_count": len(events),
        "detected_event_count": len(detected),
        "missed_event_count": len(missed_ids),
        "event_recall": _ratio(len(detected), len(events)),
        "missed_event_ids": missed_ids,
        "detected_by_fault_type": by_type,
        "latency_seconds": {
            "min": min(latencies) if latencies else None,
            "median": stats.median(latencies) if latencies else None,
            "max": max(latencies) if latencies else None,
        },
        "median_flagged_event_sample_percentage_detected": (
            stats.median(flagged_percentages) if flagged_percentages else None
        ),
    }


def find_false_positive_episodes(
    machine_id: str,
    method: str,
    rows: list[dict[str, object]],
    flags: list[bool],
    merge_gap_seconds: float = EPISODE_MERGE_GAP_SECONDS,
) -> list[dict[str, object]]:
    """Merge flagged non-active rows into episodes within each session.

    Two flagged non-active rows in the same session belong to the same episode
    when their timestamp gap is at most merge_gap_seconds. Rows from different
    sessions are never merged.
    """
    if merge_gap_seconds < 0:
        raise ValueError("merge_gap_seconds must be non-negative.")
    by_session: dict[str, list[dict[str, object]]] = {}
    for row, flag in zip(rows, flags):
        if flag and not _is_active(row):
            by_session.setdefault(str(row["session_key"]), []).append(row)
    episodes: list[dict[str, object]] = []
    for session_key, session_rows in by_session.items():
        ordered = sorted(session_rows, key=lambda row: (int(row["timestamp_ns"]), int(row["source_line"])))
        current: list[dict[str, object]] = []
        for row in ordered:
            if current:
                gap = (int(row["timestamp_ns"]) - int(current[-1]["timestamp_ns"])) / 1e9
                if gap > merge_gap_seconds:
                    episodes.append(_episode(machine_id, method, current))
                    current = []
            current.append(row)
        if current:
            episodes.append(_episode(machine_id, method, current))
    return episodes


def _episode(machine_id: str, method: str, rows: list[dict[str, object]]) -> dict[str, object]:
    first, last = rows[0], rows[-1]
    return {
        "method": method,
        "machine_id": machine_id,
        "session_id": first["session_id"],
        "session_key": first["session_key"],
        "start_timestamp": first["timestamp"],
        "end_timestamp": last["timestamp"],
        "start_source_line": first["source_line"],
        "end_source_line": last["source_line"],
        "row_count": len(rows),
        "duration_seconds": (int(last["timestamp_ns"]) - int(first["timestamp_ns"])) / 1e9,
    }


def evaluate_predictions(
    machine_id: str,
    method: str,
    rows: list[dict[str, object]],
    flags: list[bool],
    triggered_sensors: list[list[str]],
    events: list[dict[str, object]],
) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """Evaluate one method on one machine's evaluation rows."""
    if not (len(rows) == len(flags) == len(triggered_sensors)):
        raise ValueError("rows, flags, and triggered_sensors must have equal length.")
    active = [_is_active(row) for row in rows]
    core = classification_metrics(active, flags)
    tp = int(core["true_positive"])  # type: ignore[arg-type]
    fp = int(core["false_positive"])  # type: ignore[arg-type]
    non_active = [row for row in rows if not _is_active(row)]
    normal_rows = [row for row in non_active if row.get("condition_label") == "normal"]
    regime_rows = [row for row in non_active if row.get("condition_label") == "normal_regime_change"]
    normal_fp = sum(
        1 for row, flag in zip(rows, flags)
        if flag and not _is_active(row) and row.get("condition_label") == "normal"
    )
    regime_fp = sum(
        1 for row, flag in zip(rows, flags)
        if flag and not _is_active(row) and row.get("condition_label") == "normal_regime_change"
    )
    per_event = event_detection_rows(machine_id, method, rows, events, flags)
    event_summary = summarize_events(events, per_event)
    episodes = find_false_positive_episodes(machine_id, method, rows, flags)
    session_keys = {str(row["session_key"]) for row in rows}
    sessions_with_fp = {
        str(row["session_key"]) for row, flag in zip(rows, flags)
        if flag and not _is_active(row)
    }
    sensor_counts: dict[str, dict[str, int]] = {
        sensor: {"flagged_active_rows": 0, "flagged_non_active_rows": 0, "flagged_total_rows": 0}
        for sensor in SENSOR_COLUMNS
    }
    for row, flag, sensors in zip(rows, flags, triggered_sensors):
        if not flag:
            continue
        active_row = _is_active(row)
        for sensor in sensors:
            if sensor not in sensor_counts:
                raise BaselineError(f"Unknown sensor in triggered sensors: {sensor}.")
            sensor_counts[sensor]["flagged_total_rows"] += 1
            if active_row:
                sensor_counts[sensor]["flagged_active_rows"] += 1
            else:
                sensor_counts[sensor]["flagged_non_active_rows"] += 1
    metrics: dict[str, object] = {
        "machine_id": machine_id,
        "method": method,
        "eval_row_count": len(rows),
        "eval_active_row_count": sum(active),
        "eval_non_active_row_count": len(rows) - sum(active),
        "eval_normal_row_count": len(normal_rows),
        "eval_regime_change_row_count": len(regime_rows),
        "eval_session_count": len(session_keys),
        "confusion": {
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": int(core["false_negative"]),  # type: ignore[arg-type]
            "true_negative": int(core["true_negative"]),  # type: ignore[arg-type]
        },
        "flagged_record_count": tp + fp,
        "flagged_percentage": _pct(tp + fp, len(rows)),
        "precision": core["precision"],
        "recall": core["recall"],
        "f1_score": core["f1_score"],
        "false_positive_rate": core["false_positive_rate"],
        "normal_false_positives": normal_fp,
        "normal_false_positive_rate": _ratio(normal_fp, len(normal_rows)),
        "regime_change_false_positives": regime_fp,
        "regime_change_false_positive_rate": _ratio(regime_fp, len(regime_rows)),
        "events": event_summary,
        "false_positive_episodes": {
            "count": len(episodes),
            "rate_per_1000_non_active_rows": (
                1000.0 * len(episodes) / len(non_active) if non_active else None
            ),
            "sessions_with_false_positive": len(sessions_with_fp),
            "session_false_positive_rate": _ratio(len(sessions_with_fp), len(session_keys)),
        },
        "flagged_sensor_triggered_rows": sensor_counts,
    }
    return metrics, per_event, episodes, [
        {"machine_id": machine_id, "method": method, "sensor": sensor, **counts}
        for sensor, counts in sensor_counts.items()
    ]


def _threshold_flags(sensor_scores: list[dict[str, float]], threshold: float) -> tuple[list[bool], list[list[str]]]:
    flags: list[bool] = []
    triggered: list[list[str]] = []
    for scores in sensor_scores:
        row_triggered = [sensor for sensor in SENSOR_COLUMNS if scores[sensor] > threshold]
        flags.append(bool(row_triggered))
        triggered.append(row_triggered)
    return flags, triggered


def _session_rows(blocks: list[tuple[str, list[dict[str, object]]]], split: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for session_key, block in blocks:
        first, last = block[0], block[-1]
        event_ids = sorted({
            str(event_id) for row in block for event_id in list(row.get("active_event_ids", []))  # type: ignore[arg-type]
        })
        rows.append({
            "machine_id": first["machine_id"],
            "machine_type": first["machine_type"],
            "session_id": first["session_id"],
            "session_key": session_key,
            "split": split,
            "start_timestamp": first["timestamp"],
            "end_timestamp": last["timestamp"],
            "row_count": len(block),
            "active_row_count": sum(1 for row in block if _is_active(row)),
            "normal_row_count": sum(1 for row in block if row.get("condition_label") == "normal"),
            "regime_change_row_count": sum(
                1 for row in block if row.get("condition_label") == "normal_regime_change"
            ),
            "event_count": len(event_ids),
            "event_ids": event_ids,
        })
    return rows


def build_baseline_summary(
    data: AnalysisInput,
    include_evaluation_flags: bool = False,
) -> dict[str, object]:
    """Compute Phase 3 splits, baselines, thresholds, and evaluation tables.

    Set include_evaluation_flags=True to add a row-level evaluation_flags list
    for the CSV output. The JSON summary omits that large list by default.
    """
    if not data.machines:
        raise BaselineError("Processed data contains no machines.")
    models_out: dict[str, object] = {}
    thresholds_out: dict[str, object] = {}
    metrics_out: dict[str, object] = {}
    split_out: dict[str, object] = {}
    split_session_rows: list[dict[str, object]] = []
    per_event_all: list[dict[str, object]] = []
    episodes_all: list[dict[str, object]] = []
    sensitivity_all: list[dict[str, object]] = []
    sensor_counts_all: list[dict[str, object]] = []
    training_diagnostic_all: list[dict[str, object]] = []
    evaluation_flag_rows: list[dict[str, object]] = []

    for machine_id, samples in data.machines.items():
        blocks = split_sessions_into_blocks(samples)
        train_blocks, eval_blocks = split_train_eval_blocks(blocks)
        train_rows = flatten_blocks(train_blocks)
        eval_rows = flatten_blocks(eval_blocks)
        train_events = artifact_events(train_rows)
        eval_events_ids = artifact_events(eval_rows)
        shared_events = train_events & eval_events_ids
        if shared_events:
            raise BaselineError(
                f"Events cross the training/evaluation session split for {machine_id}: {sorted(shared_events)}."
            )
        model = fit_machine_model(machine_id, train_rows)
        eval_events = collect_eval_events(eval_rows)

        train_sensor_scores = {
            "global_zscore": score_static_sensor_scores(train_rows, model.zscore),
            "robust_mad": score_static_sensor_scores(train_rows, model.robust),
            "rolling_robust": score_rolling_sensor_scores(train_blocks, model.robust),
        }
        eval_sensor_scores = {
            "global_zscore": score_static_sensor_scores(eval_rows, model.zscore),
            "robust_mad": score_static_sensor_scores(eval_rows, model.robust),
            "rolling_robust": score_rolling_sensor_scores(eval_blocks, model.robust),
        }
        if any(len(scores) != len(train_rows) for scores in train_sensor_scores.values()):
            raise BaselineError("Training score count does not match training row count.")
        if any(len(scores) != len(eval_rows) for scores in eval_sensor_scores.values()):
            raise BaselineError("Evaluation score count does not match evaluation row count.")
        train_method_scores = {
            method: [max_sensor_score(scores) for scores in train_sensor_scores[method]]
            for method in METHODS
        }
        model_entry: dict[str, object] = {
            "global_zscore": {
                "description": METHOD_DESCRIPTIONS["global_zscore"],
                "sensors": {
                    sensor: {
                        "location": model.zscore[sensor].location,
                        "scale": model.zscore[sensor].scale,
                        "scale_type": model.zscore[sensor].scale_type,
                    }
                    for sensor in SENSOR_COLUMNS
                },
            },
            "robust_mad": {
                "description": METHOD_DESCRIPTIONS["robust_mad"],
                "sensors": {
                    sensor: {
                        "location": model.robust[sensor].location,
                        "scale": model.robust[sensor].scale,
                        "raw_mad": model.robust[sensor].raw_mad,
                        "scale_type": model.robust[sensor].scale_type,
                    }
                    for sensor in SENSOR_COLUMNS
                },
            },
            "rolling_robust": {
                "description": METHOD_DESCRIPTIONS["rolling_robust"],
                "window_samples": ROLLING_WINDOW_SAMPLES,
                "min_history_samples": ROLLING_MIN_HISTORY,
                "fallback_sensors": {
                    sensor: {
                        "location": model.robust[sensor].location,
                        "scale": model.robust[sensor].scale,
                        "raw_mad": model.robust[sensor].raw_mad,
                        "scale_type": "training_robust_fallback",
                    }
                    for sensor in SENSOR_COLUMNS
                },
            },
        }
        models_out[machine_id] = model_entry

        thresholds_machine: dict[str, object] = {}
        metrics_machine: dict[str, object] = {}
        for method in METHODS:
            threshold_info = calibrate_threshold(train_method_scores[method], PRIMARY_TRAIN_ALARM_RATE)
            thresholds_machine[method] = {
                **threshold_info,
                "training_rows": len(train_rows),
            }
            threshold = float(threshold_info["threshold"])
            flags, triggered = _threshold_flags(eval_sensor_scores[method], threshold)
            metrics, per_event, episodes, sensor_counts = evaluate_predictions(
                machine_id, method, eval_rows, flags, triggered, eval_events
            )
            metrics["threshold"] = threshold
            metrics["train_alarm_rate"] = PRIMARY_TRAIN_ALARM_RATE
            metrics["training_flagged_rows"] = threshold_info["training_flagged_rows"]
            metrics["training_flagged_percentage"] = threshold_info["training_flagged_percentage"]
            metrics_machine[method] = metrics
            per_event_all.extend(per_event)
            episodes_all.extend(episodes)
            sensor_counts_all.extend(sensor_counts)

            for rate in SENSITIVITY_TRAIN_ALARM_RATES:
                rate_info = calibrate_threshold(train_method_scores[method], rate)
                rate_threshold = float(rate_info["threshold"])
                rate_flags, rate_triggered = _threshold_flags(eval_sensor_scores[method], rate_threshold)
                rate_metrics, _rate_events, rate_episodes, _rate_sensors = evaluate_predictions(
                    machine_id, method, eval_rows, rate_flags, rate_triggered, eval_events
                )
                sensitivity_all.append({
                    "machine_id": machine_id,
                    "method": method,
                    "train_alarm_rate": rate,
                    "threshold": rate_threshold,
                    "training_flagged_rows": rate_info["training_flagged_rows"],
                    "training_flagged_percentage": rate_info["training_flagged_percentage"],
                    "flagged_record_count": rate_metrics["flagged_record_count"],
                    "true_positive": rate_metrics["confusion"]["true_positive"],  # type: ignore[index]
                    "false_positive": rate_metrics["confusion"]["false_positive"],  # type: ignore[index]
                    "false_negative": rate_metrics["confusion"]["false_negative"],  # type: ignore[index]
                    "true_negative": rate_metrics["confusion"]["true_negative"],  # type: ignore[index]
                    "precision": rate_metrics["precision"],
                    "recall": rate_metrics["recall"],
                    "f1_score": rate_metrics["f1_score"],
                    "false_positive_rate": rate_metrics["false_positive_rate"],
                    "detected_events": rate_metrics["events"]["detected_event_count"],  # type: ignore[index]
                    "event_recall": rate_metrics["events"]["event_recall"],  # type: ignore[index]
                    "false_positive_episodes": len(rate_episodes),
                })

            # Post-fitting diagnostic: reuse the fixed 5% threshold and training
            # scores. Labels are read only to describe flagged training rows.
            train_flags, _train_triggered = _threshold_flags(train_sensor_scores[method], threshold)
            diagnostic = training_flag_diagnostic(
                machine_id,
                method,
                train_rows,
                train_flags,
                threshold,
                PRIMARY_TRAIN_ALARM_RATE,
            )
            if diagnostic["flagged_training_rows"] != threshold_info["training_flagged_rows"]:
                raise BaselineError(
                    f"Training diagnostic flagged count mismatch for {machine_id}/{method}."
                )
            training_diagnostic_all.append(diagnostic)
        thresholds_out[machine_id] = thresholds_machine
        metrics_out[machine_id] = metrics_machine
        if include_evaluation_flags:
            for index, row in enumerate(eval_rows):
                flag_row: dict[str, object] = {
                    "machine_id": machine_id,
                    "session_id": row["session_id"],
                    "session_key": row["session_key"],
                    "split": "eval",
                    "source_line": row["source_line"],
                    "timestamp": row["timestamp"],
                    "condition_label": row["condition_label"],
                    "is_active": _is_active(row),
                    "active_event_count": row["active_event_count"],
                    "active_event_ids": list(row["active_event_ids"]),  # type: ignore[arg-type]
                    "active_fault_types": list(row["active_fault_types"]),  # type: ignore[arg-type]
                }
                for sensor in SENSOR_COLUMNS:
                    flag_row[sensor] = row[sensor]
                for method in METHODS:
                    threshold = float(thresholds_machine[method]["threshold"])  # type: ignore[index]
                    sensor_scores = eval_sensor_scores[method][index]
                    triggered = [
                        sensor for sensor in SENSOR_COLUMNS
                        if sensor_scores[sensor] > threshold
                    ]
                    flag_row[f"score_{method}"] = max_sensor_score(sensor_scores)
                    flag_row[f"flagged_{method}"] = bool(triggered)
                    flag_row[f"triggered_sensors_{method}"] = triggered
                evaluation_flag_rows.append(flag_row)
        split_session_rows.extend(_session_rows(train_blocks, "train"))
        split_session_rows.extend(_session_rows(eval_blocks, "eval"))
        split_out[machine_id] = {
            "machine_type": data.machine_types.get(machine_id, ""),
            "session_count": len(blocks),
            "train_session_count": len(train_blocks),
            "eval_session_count": len(eval_blocks),
            "train_session_ids": [int(block[1][0]["session_id"]) for block in train_blocks],
            "eval_session_ids": [int(block[1][0]["session_id"]) for block in eval_blocks],
            "train_row_count": len(train_rows),
            "eval_row_count": len(eval_rows),
            "train_active_rows": sum(1 for row in train_rows if _is_active(row)),
            "eval_active_rows": sum(1 for row in eval_rows if _is_active(row)),
            "train_event_count": len(train_events),
            "eval_event_count": len(eval_events_ids),
            "train_normal_rows": sum(1 for row in train_rows if row.get("condition_label") == "normal"),
            "train_regime_change_rows": sum(
                1 for row in train_rows if row.get("condition_label") == "normal_regime_change"
            ),
            "eval_normal_rows": sum(1 for row in eval_rows if row.get("condition_label") == "normal"),
            "eval_regime_change_rows": sum(
                1 for row in eval_rows if row.get("condition_label") == "normal_regime_change"
            ),
        }

    total_rows = sum(len(samples) for samples in data.machines.values())
    total_eval_rows = sum(int(info["eval_row_count"]) for info in split_out.values())  # type: ignore[index]
    total_train_rows = sum(int(info["train_row_count"]) for info in split_out.values())  # type: ignore[index]
    summary: dict[str, object] = {
        "analysis": {
            "name": "Statistical Baselines",
            "phase": BASELINE_PHASE,
            "analysis_version": BASELINE_VERSION,
            "data_status": DATA_STATUS,
            "active_definition": ACTIVE_DEFINITION,
            "source": {
                "raw_sha256": data.raw_sha256,
                "processed_manifest_sha256": data.manifest_sha256,
                "processed_dir": data.processed_dir.as_posix(),
                "raw_row_count": data.manifest.get("row_count"),
            },
            "methods": [
                {"name": method, "label": METHOD_LABELS[method], "description": METHOD_DESCRIPTIONS[method]}
                for method in METHODS
            ],
            "definitions": {
                "training_evaluation_split": (
                    "Chronological session split per machine: first floor(0.5 * session_count) sessions "
                    "in session order are training; the remaining sessions are evaluation. Sessions are "
                    "never split and no sensor values are pooled across machines."
                ),
                "evaluation_positive": "is_active / active_event_count > 0 (synthetic active-event annotation)",
                "evaluation_negative": (
                    "any non-active row; normal and normal_regime_change are both non-active, with "
                    "false-positive rates reported separately for each label"
                ),
                "threshold_selection": (
                    "Per-machine, per-method threshold = linear-interpolated quantile of training scores "
                    "at 1 - train_alarm_rate. Primary train_alarm_rate = 0.05; sensitivity rates are 0.01, "
                    "0.02, 0.05, and 0.10. Only training scores and thresholds are used; training labels are "
                    "never read by fitting, scoring, or threshold selection."
                ),
                "score": "maximum absolute standardized deviation over the five sensors",
                "mad_scale": "scaled MAD = 1.4826 * median(|x - median(x)|); zero scales use a small positive fallback",
                "rolling_window": (
                    "previous up to 30 samples of the same sensor in the same session; minimum 10 prior "
                    "samples; global training robust fallback for shorter histories; history resets per session"
                ),
                "flagged_row": "score > threshold (strictly greater)",
                "row_metrics": "precision, recall, F1, false-positive rate from row-level confusion counts",
                "event_detection": (
                    "an event is detected when at least one flagged row falls inside its contiguous event span; "
                    "event recall is detected events / evaluation events; latency is first flagged event sample "
                    "minus event start"
                ),
                "false_positive_episode": (
                    "flagged non-active rows in the same evaluation session are merged into one episode when "
                    "the timestamp gap between consecutive false-positive rows is at most 10 seconds; episodes "
                    "never cross sessions"
                ),
                "normal_regime_change": (
                    "inactive rows (active_event_count = 0) treated as evaluation negatives, never as active "
                    "events; flagged counts and false-positive rates are reported separately from normal rows"
                ),
                "training_flag_diagnostic": (
                    "post-fitting diagnostic after models and the primary 5% threshold are fixed; "
                    "classifies training rows flagged at that threshold into active-event rows, "
                    "non-active normal rows, and non-active normal_regime_change rows, with counts, "
                    "share of flagged rows, and flag rate within each category; labels are read only "
                    "after fitting and threshold selection and do not change models, scores, thresholds, or flags"
                ),
            },
            "caveats": [
                "Simulated data only; not real ShopSabre, WinCNC, or Hardinge telemetry.",
                "Synthetic event labels are annotations, not confirmed physical faults.",
                "Training sessions contain active-event rows; labels are not used in fitting, so high training "
                "quantiles can be influenced by active rows. Sensitivity rates are reported without using evaluation data.",
                "The training-threshold diagnostic uses synthetic training labels only after fitting and threshold "
                "selection to describe flagged training rows; it does not establish that active rows caused the "
                "threshold or what a label-filtered threshold would produce.",
                "No machine learning, predictive-maintenance claim, dashboard, or controller connection is included.",
            ],
        },
        "dataset": {
            "row_count": total_rows,
            "session_count": len(split_session_rows),
            "machine_count": len(data.machines),
            "machine_ids": list(data.machines),
            "training_row_count": total_train_rows,
            "evaluation_row_count": total_eval_rows,
            "train_session_fraction": TRAIN_SESSION_FRACTION,
            "primary_train_alarm_rate": PRIMARY_TRAIN_ALARM_RATE,
            "sensitivity_train_alarm_rates": list(SENSITIVITY_TRAIN_ALARM_RATES),
            "rolling_window_samples": ROLLING_WINDOW_SAMPLES,
            "rolling_min_history_samples": ROLLING_MIN_HISTORY,
            "episode_merge_gap_seconds": EPISODE_MERGE_GAP_SECONDS,
        },
        "split": {
            "rule": "chronological first-floor-half sessions per machine; no session split",
            "machines": split_out,
        },
        "split_sessions": split_session_rows,
        "models": models_out,
        "thresholds": thresholds_out,
        "training_flag_diagnostic": training_diagnostic_all,
        "metrics": metrics_out,
        "per_event_detection": per_event_all,
        "false_positive_episodes": episodes_all,
        "sensor_flag_counts": sensor_counts_all,
        "threshold_sensitivity": sensitivity_all,
    }
    if include_evaluation_flags:
        summary["evaluation_flags"] = evaluation_flag_rows
    return summary


def summarize_sensitivity_by_machine(
    summary: dict[str, object],
    machine_id: str,
    method: str,
) -> list[dict[str, object]]:
    """Convenience helper for tests and reports: sensitivity rows for one machine/method."""
    return [
        row for row in summary["threshold_sensitivity"]  # type: ignore[union-attr]
        if row["machine_id"] == machine_id and row["method"] == method
    ]
