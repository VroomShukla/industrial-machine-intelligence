"""Read-only data access layer for the Phase 5 dashboard.

The dashboard reads the Phase 1-4 generated outputs under ``data/processed``,
``data/analysis``, ``data/baselines``, and ``data/ml``.  It never writes files,
creates on-disk caches, or changes existing outputs.  All cached data lives in
memory for the lifetime of a ``DashboardData`` instance.

All values come from the simulated dataset.  The module keeps the simulated
status explicit, does not invent sensor units, and does not recalculate Phase
3 or Phase 4 scores, thresholds, or metrics.
"""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Callable

from .schema import FAULT_TYPES, SENSOR_COLUMNS

DATA_STATUS = "simulated"
READ_ONLY = True
PRIMARY_TRAIN_ALARM_RATE = 0.05
DEFAULT_ROW_LIMIT = 1000
MAX_ROW_LIMIT = 5000

PHASE3_METHODS = ("global_zscore", "robust_mad", "rolling_robust")
PHASE4_METHODS = ("pca_reconstruction", "isolation_forest", "knn_distance")
ALL_METHODS = PHASE3_METHODS + PHASE4_METHODS
METHOD_LABELS = {
    "global_zscore": "Global z-score (simple baseline)",
    "robust_mad": "Robust median/MAD",
    "rolling_robust": "Causal rolling robust (30 s)",
    "pca_reconstruction": "PCA reconstruction error",
    "isolation_forest": "Isolation Forest",
    "knn_distance": "kNN distance",
}
UNUSUAL_FLAG_TYPES = ("operating_load_above_one", "vibration_zero")

DEFAULT_PROCESSED_DIR = Path("data/processed")
DEFAULT_ANALYSIS_DIR = Path("data/analysis")
DEFAULT_BASELINES_DIR = Path("data/baselines")
DEFAULT_ML_DIR = Path("data/ml")
DEFAULT_FIGURES_DIR = Path("reports/figures")
DEFAULT_REPORTS_DIR = Path("reports")

PROCESSED_FILES = ("manifest.json", "validation_report.json", "sessions.csv")
FALLBACK_SAMPLE_FILES = (
    "samples/SIM-LATHE-001.jsonl",
    "samples/SIM-ROUTER-001.jsonl",
)
ANALYSIS_FILES = (
    "phase2_summary.json",
    "sessions_analysis.csv",
    "session_sensor_summary.csv",
    "events_analysis.csv",
    "event_overlaps.csv",
    "regime_runs.csv",
    "unusual_records.csv",
    "sensor_summary.csv",
)
BASELINES_FILES = (
    "phase3_summary.json",
    "split_sessions.csv",
    "baseline_models.csv",
    "baseline_thresholds.csv",
    "training_flag_diagnostic.csv",
    "method_metrics.csv",
    "sensor_flag_counts.csv",
    "per_event_detection.csv",
    "false_positive_episodes.csv",
    "threshold_sensitivity.csv",
    "evaluation_flags.csv",
)
ML_FILES = (
    "phase4_summary.json",
    "comparison_metrics.csv",
    "comparison_thresholds.csv",
    "comparison_threshold_sensitivity.csv",
    "comparison_per_event_detection.csv",
    "ml_false_positive_episodes.csv",
    "ml_training_flag_diagnostic.csv",
    "ml_evaluation_flags.csv",
    "ml_pca_components.csv",
    "ml_scaling.csv",
)

APPROVED_FIGURES = (
    "fig1_sensor_distributions.svg",
    "fig2_session_overview.svg",
    "fig3_event_timeline.svg",
    "fig4_state_profiles.svg",
    "fig5_event_type_effects.svg",
    "fig6_machine_comparison.svg",
    "phase3_event_detection.svg",
    "phase3_method_metrics.svg",
    "phase4_comparison_metrics.svg",
    "phase4_event_detection.svg",
    "phase4_threshold_sensitivity.svg",
)
APPROVED_REPORTS = (
    "phase0_data_audit.md",
    "phase0_project_inventory.md",
    "phase1_data_foundation.md",
    "phase2_machine_behavior.md",
    "phase3_statistical_baselines.md",
    "phase4_machine_learning.md",
)


class DashboardDataError(Exception):
    """Raised when dashboard output data is malformed or cannot be read."""


class DashboardFilterError(DashboardDataError):
    """Raised when a caller supplies an unknown or invalid filter value."""


class DashboardOutputUnavailable(DashboardDataError):
    """Raised when required output files for a page are missing."""

    def __init__(self, group: str, missing: list[str] | tuple[str, ...]):
        self.group = group
        self.missing = tuple(missing)
        missing_text = ", ".join(self.missing)
        super().__init__(
            f"Dashboard data group '{group}' is missing or incomplete: {missing_text}. "
            "Run the completed Phase 1-4 commands first."
        )


PROCESSED_SESSION_COLUMNS = (
    "machine_id", "machine_type", "session_id", "session_key", "row_count", "active_row_count",
    "start_timestamp", "end_timestamp", "first_source_line", "last_source_line",
)
SAMPLE_REQUIRED_FIELDS = (
    "source_line", "timestamp", "machine_id", "machine_type", "session_id", "session_key",
    "spindle_speed", "vibration", "temperature", "current", "operating_load",
    "condition_label", "is_active", "active_event_count", "active_event_ids",
    "active_fault_types", "data_source",
)
ANALYSIS_SESSION_COLUMNS = (
    "machine_id", "machine_type", "session_id", "session_key", "start_timestamp", "end_timestamp",
    "sample_count", "duration_seconds", "active_sample_count", "active_percentage",
    "event_count", "event_ids", "gap_before_seconds",
)
SESSION_SENSOR_COLUMNS = (
    "machine_id", "session_id", "session_key", "sensor", "n", "mean", "sd", "min", "p05",
    "p25", "median", "p75", "p95", "max", "iqr",
)
EVENT_COLUMNS = (
    "machine_id", "event_id", "fault_type", "session_id", "session_key", "start_timestamp",
    "end_timestamp", "start_offset_seconds", "end_offset_seconds", "sample_count",
    "duration_seconds", "overlap_sample_count", "solo_sample_count", "always_overlapped",
    *(f"mean_{sensor}" for sensor in SENSOR_COLUMNS),
)
OVERLAP_COLUMNS = (
    "machine_id", "event_id_a", "event_id_b", "fault_type_a", "fault_type_b", "session_id",
    "session_key", "start_timestamp", "end_timestamp", "shared_sample_count",
)
REGIME_COLUMNS = (
    "machine_id", "session_id", "session_key", "run_index", "start_timestamp", "end_timestamp",
    "start_offset_seconds", "sample_count", "duration_seconds", "active_sample_count",
    *(f"mean_{sensor}" for sensor in SENSOR_COLUMNS),
)
UNUSUAL_COLUMNS = (
    "flag", "machine_id", "session_id", "session_key", "source_line", "timestamp",
    "condition_label", "is_active", "active_event_count", "operating_load", "vibration",
)
BASELINE_METRIC_COLUMNS = (
    "machine_id", "method", "train_alarm_rate", "threshold", "flagged_record_count",
    "precision", "recall", "f1_score", "false_positive_rate", "detected_events",
    "missed_events", "event_recall", "false_positive_episodes", "latency_median_seconds",
)
BASELINE_THRESHOLD_COLUMNS = (
    "machine_id", "method", "train_alarm_rate", "score_quantile", "threshold", "training_rows",
    "training_flagged_rows", "training_flagged_percentage",
)
SENSITIVITY_COLUMNS = (
    "machine_id", "method", "train_alarm_rate", "threshold", "flagged_record_count",
    "precision", "recall", "f1_score", "false_positive_rate", "detected_events",
    "event_recall", "false_positive_episodes",
)
DIAGNOSTIC_COLUMNS = (
    "machine_id", "method", "train_alarm_rate", "threshold", "training_rows",
    "flagged_training_rows", "flagged_training_percentage",
)
SENSOR_FLAG_COLUMNS = (
    "machine_id", "method", "sensor", "flagged_active_rows", "flagged_non_active_rows",
    "flagged_total_rows",
)
BASE_PER_EVENT_COLUMNS = (
    "method", "machine_id", "event_id", "fault_type", "session_id", "session_key",
    "start_timestamp", "end_timestamp", "sample_count", "detected", "flagged_event_samples",
    "flagged_event_sample_percentage", "detection_latency_seconds",
)
BASE_EPISODE_COLUMNS = (
    "method", "machine_id", "session_id", "session_key", "start_timestamp", "end_timestamp",
    "row_count", "duration_seconds",
)
SPLIT_SESSION_COLUMNS = (
    "machine_id", "machine_type", "session_id", "session_key", "split", "start_timestamp",
    "end_timestamp", "row_count", "active_row_count", "event_count", "event_ids",
)
EVAL_FLAG_BASE_COLUMNS = ("machine_id", "session_id", "session_key", "source_line")
COMPARISON_METRIC_COLUMNS = BASELINE_METRIC_COLUMNS + ("source_phase",)
COMPARISON_THRESHOLD_COLUMNS = BASELINE_THRESHOLD_COLUMNS + ("source_phase",)
COMPARISON_SENSITIVITY_COLUMNS = SENSITIVITY_COLUMNS + ("source_phase",)
COMPARISON_PER_EVENT_COLUMNS = BASE_PER_EVENT_COLUMNS + ("source_phase",)
ML_DIAGNOSTIC_COLUMNS = DIAGNOSTIC_COLUMNS + ("source_phase",)
PCA_COLUMNS = (
    "machine_id", "component", "retained", "explained_variance_ratio",
    "cumulative_explained_variance_ratio", *SENSOR_COLUMNS,
    *(f"local_{sensor}" for sensor in SENSOR_COLUMNS),
)
SCALING_COLUMNS = ("machine_id", "feature", "block", "location", "scale", "scale_type")

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON constant {value!r} is not allowed")


def _parse_csv_value(value: str) -> Any:
    if value == "":
        return None
    if value == "true":
        return True
    if value == "false":
        return False
    if _INT_RE.match(value):
        try:
            return int(value)
        except ValueError:
            return value
    if _FLOAT_RE.match(value):
        try:
            parsed = float(value)
        except ValueError:
            return value
        if math.isfinite(parsed):
            return parsed
    return value


def _load_json_file(path: Path, label: str) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle, parse_constant=_reject_json_constant)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise DashboardDataError(f"Cannot parse {label}: {exc}") from exc
    if not isinstance(payload, dict):
        raise DashboardDataError(f"{label} must contain a JSON object.")
    return payload


def _load_csv_file(path: Path, label: str, required_columns: tuple[str, ...]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = list(reader.fieldnames or [])
            if not fieldnames:
                raise DashboardDataError(f"{label} has no header row.")
            if any(not str(name).strip() for name in fieldnames):
                raise DashboardDataError(f"{label} has a blank column name.")
            if len(set(fieldnames)) != len(fieldnames):
                raise DashboardDataError(f"{label} has duplicate column names.")
            missing = [column for column in required_columns if column not in fieldnames]
            if missing:
                raise DashboardDataError(
                    f"{label} is missing required columns: {', '.join(missing)}."
                )
            for line_number, raw in enumerate(reader, 2):
                if None in raw:
                    raise DashboardDataError(f"{label} line {line_number} has too many values.")
                if any(value is None for value in raw.values()):
                    raise DashboardDataError(f"{label} line {line_number} has too few values.")
                rows.append({key: _parse_csv_value(value) for key, value in raw.items()})
    except DashboardDataError:
        raise
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise DashboardDataError(f"Cannot parse {label}: {exc}") from exc
    return rows


def _load_jsonl_file(path: Path, label: str, required_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line, parse_constant=_reject_json_constant)
                except (json.JSONDecodeError, ValueError) as exc:
                    raise DashboardDataError(
                        f"Cannot parse {label} line {line_number}: {exc}"
                    ) from exc
                if not isinstance(record, dict):
                    raise DashboardDataError(f"{label} line {line_number} must contain a JSON object.")
                missing = [field for field in required_fields if field not in record]
                if missing:
                    raise DashboardDataError(
                        f"{label} line {line_number} is missing required fields: {', '.join(missing)}."
                    )
                records.append(record)
    except DashboardDataError:
        raise
    except (OSError, UnicodeDecodeError) as exc:
        raise DashboardDataError(f"Cannot parse {label}: {exc}") from exc
    return records


def _safe_relative(relative: str, label: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise DashboardDataError(f"{label} has an empty relative path.")
    path = Path(relative)
    if path.is_absolute() or path.drive:
        raise DashboardDataError(f"{label} must use a relative path.")
    if not path.parts or any(part in ("", ".", "..") for part in path.parts):
        raise DashboardDataError(f"{label} contains an unsafe relative path.")
    return path


def _split_pipe(value: Any) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    return [part for part in str(value).split("|") if part]


def _check_limit(limit: Any) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise DashboardFilterError("limit must be an integer.")
    if limit < 1 or limit > MAX_ROW_LIMIT:
        raise DashboardFilterError(f"limit must be between 1 and {MAX_ROW_LIMIT}.")
    return limit


def _row_block(rows: list[dict[str, Any]], limit: int) -> dict[str, Any]:
    limited = rows[:limit]
    return {
        "rows": limited,
        "total_rows": len(rows),
        "returned_rows": len(limited),
        "truncated": len(limited) < len(rows),
        "limit": limit,
    }

def _validate_machine_id(machine_id: Any, known: set[str]) -> str | None:
    if machine_id is None:
        return None
    if not isinstance(machine_id, str) or not machine_id:
        raise DashboardFilterError("machine_id must be a non-empty string.")
    if machine_id not in known:
        expected = ", ".join(sorted(known)) or "none"
        raise DashboardFilterError(f"Unknown machine_id {machine_id!r}. Expected one of: {expected}.")
    return machine_id


def _validate_session_id(session_id: Any) -> int | None:
    if session_id is None:
        return None
    if isinstance(session_id, bool) or not isinstance(session_id, int) or session_id < 0:
        raise DashboardFilterError("session_id must be a non-negative integer.")
    return session_id


def _validate_method(method: Any, allowed: tuple[str, ...]) -> str | None:
    if method is None:
        return None
    if not isinstance(method, str) or method not in allowed:
        expected = ", ".join(allowed)
        raise DashboardFilterError(f"Unknown method {method!r}. Expected one of: {expected}.")
    return method


def _validate_budget(value: Any, allowed: list[float]) -> float:
    if value is None or isinstance(value, bool):
        raise DashboardFilterError("train_alarm_rate must be a numeric alarm budget.")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise DashboardFilterError("train_alarm_rate must be a numeric alarm budget.") from exc
    if not math.isfinite(numeric):
        raise DashboardFilterError("train_alarm_rate must be finite.")
    for rate in allowed:
        if math.isclose(numeric, rate, rel_tol=1e-9, abs_tol=1e-12):
            return rate
    expected = ", ".join(f"{rate:g}" for rate in allowed)
    raise DashboardFilterError(
        f"Unsupported train_alarm_rate {value!r}. Expected one of: {expected}."
    )


def _budget_matches(row: dict[str, Any], budget: float) -> bool:
    try:
        value = float(row.get("train_alarm_rate"))
    except (TypeError, ValueError):
        return False
    return math.isclose(value, budget, rel_tol=1e-9, abs_tol=1e-12)


def _require_keys(obj: dict[str, Any], keys: tuple[str, ...], label: str) -> None:
    missing = [key for key in keys if key not in obj]
    if missing:
        raise DashboardDataError(f"{label} is missing required keys: {', '.join(missing)}.")


def _require_dict_field(obj: dict[str, Any], key: str, label: str) -> dict[str, Any]:
    value = obj.get(key)
    if not isinstance(value, dict):
        raise DashboardDataError(f"{label} field '{key}' must be an object.")
    return value


def _require_list_field(obj: dict[str, Any], key: str, label: str) -> list[Any]:
    value = obj.get(key)
    if not isinstance(value, list):
        raise DashboardDataError(f"{label} field '{key}' must be a list.")
    return value


def _require_simulated(summary: dict[str, Any], label: str) -> None:
    analysis = _require_dict_field(summary, "analysis", label)
    if analysis.get("data_status") != DATA_STATUS:
        raise DashboardDataError(f"{label} is not labelled as simulated data.")


def _summary_machine_ids(summary: dict[str, Any], label: str) -> set[str]:
    dataset = _require_dict_field(summary, "dataset", label)
    machine_ids = dataset.get("machine_ids")
    if not isinstance(machine_ids, list) or not machine_ids:
        raise DashboardDataError(f"{label} dataset is missing machine_ids.")
    if not all(isinstance(value, str) and value for value in machine_ids):
        raise DashboardDataError(f"{label} dataset has invalid machine_ids.")
    return set(machine_ids)


def _budget_rates(summary: dict[str, Any], label: str) -> list[float]:
    dataset = _require_dict_field(summary, "dataset", label)
    raw_rates = dataset.get("sensitivity_train_alarm_rates")
    if not isinstance(raw_rates, list) or not raw_rates:
        raise DashboardDataError(f"{label} dataset is missing sensitivity_train_alarm_rates.")
    rates: list[float] = []
    for value in raw_rates:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise DashboardDataError(f"{label} has an invalid alarm budget value.")
        rate = float(value)
        if not math.isfinite(rate) or rate <= 0.0 or rate >= 1.0:
            raise DashboardDataError(f"{label} has an invalid alarm budget value.")
        if rate not in rates:
            rates.append(rate)
    return rates


def _sanitize_source(source: Any, label: str) -> dict[str, Any]:
    if not isinstance(source, dict):
        raise DashboardDataError(f"{label} source must be an object.")
    raw_path = source.get("path")
    path_text = ""
    if isinstance(raw_path, str) and raw_path:
        parsed = Path(raw_path)
        if not parsed.is_absolute() and ".." not in parsed.parts:
            path_text = parsed.as_posix()
        else:
            path_text = parsed.name
    return {
        "path": path_text,
        "sha256": source.get("sha256"),
        "size_bytes": source.get("size_bytes"),
        "row_count": source.get("row_count"),
    }


def _compact_sample(record: dict[str, Any], label: str) -> dict[str, Any]:
    source_line = record.get("source_line")
    if isinstance(source_line, bool) or not isinstance(source_line, int) or source_line < 0:
        raise DashboardDataError(f"{label} has an invalid source_line value.")
    numeric: dict[str, float] = {}
    for sensor in SENSOR_COLUMNS:
        raw = record.get(sensor)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise DashboardDataError(
                f"{label} record {source_line} has a non-numeric {sensor} value."
            )
        value = float(raw)
        if not math.isfinite(value):
            raise DashboardDataError(f"{label} record {source_line} has a non-finite {sensor} value.")
        numeric[sensor] = value
    for field in ("active_event_ids", "active_fault_types"):
        value = record.get(field)
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise DashboardDataError(f"{label} record {source_line} has an invalid {field} value.")
    active_count = record.get("active_event_count")
    if isinstance(active_count, bool) or not isinstance(active_count, int) or active_count < 0:
        raise DashboardDataError(f"{label} record {source_line} has an invalid active_event_count.")
    is_active = record.get("is_active")
    if not isinstance(is_active, bool):
        raise DashboardDataError(f"{label} record {source_line} has an invalid is_active value.")
    condition_label = record.get("condition_label")
    timestamp = record.get("timestamp")
    session_id = record.get("session_id")
    session_key = record.get("session_key")
    if not isinstance(condition_label, str) or not isinstance(timestamp, str):
        raise DashboardDataError(f"{label} record {source_line} has an invalid text field.")
    if isinstance(session_id, bool) or not isinstance(session_id, int) or not isinstance(session_key, str):
        raise DashboardDataError(f"{label} record {source_line} has invalid session fields.")
    return {
        "source_line": source_line,
        "timestamp": timestamp,
        "machine_id": record.get("machine_id"),
        "session_id": session_id,
        "session_key": session_key,
        **numeric,
        "condition_label": condition_label,
        "is_active": is_active,
        "active_event_count": active_count,
        "active_event_ids": list(record["active_event_ids"]),
        "active_fault_types": list(record["active_fault_types"]),
    }


def _quick_problem(path: Path, relative: str) -> str | None:
    suffix = Path(relative).suffix.lower()
    try:
        if suffix == ".json":
            try:
                with path.open("r", encoding="utf-8") as handle:
                    payload = json.load(handle, parse_constant=_reject_json_constant)
            except (OSError, UnicodeDecodeError, ValueError) as exc:
                return f"invalid JSON: {exc}"
            if not isinstance(payload, dict):
                return "JSON file must contain an object"
            return None
        if suffix == ".csv":
            try:
                with path.open("r", encoding="utf-8", newline="") as handle:
                    reader = csv.reader(handle)
                    header = next(reader, None)
            except (OSError, UnicodeDecodeError, csv.Error) as exc:
                return f"invalid CSV: {exc}"
            if not header:
                return "missing CSV header row"
            if any(not column.strip() for column in header):
                return "blank CSV column name"
            if len(set(header)) != len(header):
                return "duplicate CSV column name"
            return None
        if suffix == ".jsonl":
            try:
                first_line = None
                with path.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        if line.strip():
                            first_line = line
                            break
                if first_line is None:
                    return "empty JSONL file"
                record = json.loads(first_line, parse_constant=_reject_json_constant)
            except (OSError, UnicodeDecodeError, ValueError) as exc:
                return f"invalid JSONL: {exc}"
            if not isinstance(record, dict):
                return "JSONL record must be an object"
            return None
    except OSError as exc:
        return f"cannot read file: {exc}"
    return None

def _index_by_key(
    rows: list[dict[str, Any]], key_field: str, label: str
) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = row.get(key_field)
        if not isinstance(key, str) or not key:
            raise DashboardDataError(f"{label} has a row without a valid {key_field}.")
        if key in index:
            raise DashboardDataError(f"{label} lists {key_field} {key} more than once.")
        index[key] = row
    return index



class DashboardData:
    """Read-only access to the existing Phase 1-4 dashboard data outputs."""

    def __init__(
        self,
        processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
        analysis_dir: str | Path = DEFAULT_ANALYSIS_DIR,
        baselines_dir: str | Path = DEFAULT_BASELINES_DIR,
        ml_dir: str | Path = DEFAULT_ML_DIR,
        figures_dir: str | Path = DEFAULT_FIGURES_DIR,
        reports_dir: str | Path = DEFAULT_REPORTS_DIR,
    ) -> None:
        self.processed_dir = Path(processed_dir)
        self.analysis_dir = Path(analysis_dir)
        self.baselines_dir = Path(baselines_dir)
        self.ml_dir = Path(ml_dir)
        self.figures_dir = Path(figures_dir)
        self.reports_dir = Path(reports_dir)
        self._dirs: dict[str, Path] = {
            "processed": self.processed_dir,
            "analysis": self.analysis_dir,
            "baselines": self.baselines_dir,
            "ml": self.ml_dir,
        }
        self._cache: dict[tuple[str, str, tuple[str, ...]], tuple[int, int, Any]] = {}

    @classmethod
    def from_root(cls, root: str | Path = ".") -> "DashboardData":
        root_path = Path(root)
        return cls(
            processed_dir=root_path / DEFAULT_PROCESSED_DIR,
            analysis_dir=root_path / DEFAULT_ANALYSIS_DIR,
            baselines_dir=root_path / DEFAULT_BASELINES_DIR,
            ml_dir=root_path / DEFAULT_ML_DIR,
            figures_dir=root_path / DEFAULT_FIGURES_DIR,
            reports_dir=root_path / DEFAULT_REPORTS_DIR,
        )

    def clear_cache(self) -> None:
        """Clear the in-memory cache. No files are touched."""
        self._cache.clear()

    def _group_file_path(self, group: str, name: str) -> tuple[Path, str]:
        directory = self._dirs[group]
        verified = _safe_relative(name, f"{group} output file")
        try:
            base = directory.resolve()
            candidate = (directory / verified).resolve()
            candidate.relative_to(base)
        except (OSError, ValueError) as exc:
            raise DashboardDataError(f"{group}/{name} is outside its output directory.") from exc
        return candidate, verified.as_posix()

    def _require_files(self, group: str, names: tuple[str, ...] | list[str]) -> None:
        missing: list[str] = []
        for name in names:
            path, _ = self._group_file_path(group, name)
            if not path.is_file():
                missing.append(name)
        if missing:
            raise DashboardOutputUnavailable(group, missing)

    def _cached(
        self,
        group: str,
        name: str,
        variant: tuple[str, ...],
        loader: Callable[[Path, str], Any],
    ) -> Any:
        path, relative = self._group_file_path(group, name)
        try:
            stat = path.stat()
        except OSError as exc:
            raise DashboardDataError(f"Cannot read {group}/{relative}: {exc}") from exc
        key = (group, relative, variant)
        entry = self._cache.get(key)
        if entry is not None and entry[0] == stat.st_mtime_ns and entry[1] == stat.st_size:
            return entry[2]
        data = loader(path, f"{group}/{relative}")
        self._cache[key] = (stat.st_mtime_ns, stat.st_size, data)
        return data

    def _json(
        self, group: str, name: str, required_keys: tuple[str, ...] = ()
    ) -> dict[str, Any]:
        self._require_files(group, (name,))
        payload = self._cached(group, name, tuple(required_keys), _load_json_file)
        _require_keys(payload, required_keys, f"{group}/{name}")
        return payload

    def _csv(
        self, group: str, name: str, required_columns: tuple[str, ...]
    ) -> list[dict[str, Any]]:
        self._require_files(group, (name,))
        columns = tuple(required_columns)
        return self._cached(
            group,
            name,
            columns,
            lambda path, label: _load_csv_file(path, label, columns),
        )

    def _jsonl(
        self, group: str, name: str, required_fields: tuple[str, ...]
    ) -> list[dict[str, Any]]:
        self._require_files(group, (name,))
        fields = tuple(required_fields)
        return self._cached(
            group,
            name,
            fields,
            lambda path, label: _load_jsonl_file(path, label, fields),
        )

    def _manifest_machines(self, manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
        label = "processed/manifest.json"
        raw_machines = manifest.get("machines")
        if not isinstance(raw_machines, list) or not raw_machines:
            raise DashboardDataError(f"{label} must contain a non-empty machines list.")
        machines: dict[str, dict[str, Any]] = {}
        for entry in raw_machines:
            if not isinstance(entry, dict):
                raise DashboardDataError(f"{label} contains an invalid machine entry.")
            machine_id = entry.get("machine_id")
            machine_type = entry.get("machine_type")
            relative = entry.get("processed_file")
            if not isinstance(machine_id, str) or not machine_id:
                raise DashboardDataError(f"{label} has a machine entry without machine_id.")
            if not isinstance(machine_type, str) or not machine_type:
                raise DashboardDataError(f"{label} has a machine entry without machine_type.")
            if not isinstance(relative, str) or not relative:
                raise DashboardDataError(f"{label} has a machine entry without processed_file.")
            verified = _safe_relative(relative, label).as_posix()
            self._group_file_path("processed", verified)
            if machine_id in machines:
                raise DashboardDataError(f"{label} lists machine {machine_id} more than once.")
            machines[machine_id] = {
                "machine_id": machine_id,
                "machine_type": machine_type,
                "processed_file": verified,
                "entry": entry,
            }
        return machines

    def _status_manifest_samples(self) -> list[str]:
        manifest_path = self.processed_dir / "manifest.json"
        fallback = list(FALLBACK_SAMPLE_FILES)
        try:
            with manifest_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle, parse_constant=_reject_json_constant)
        except (OSError, UnicodeDecodeError, ValueError):
            return fallback
        if not isinstance(payload, dict) or not isinstance(payload.get("machines"), list):
            return fallback
        files: list[str] = []
        for entry in payload["machines"]:
            if not isinstance(entry, dict) or not isinstance(entry.get("processed_file"), str):
                return fallback
            try:
                relative = _safe_relative(entry["processed_file"], "processed/manifest.json")
            except DashboardDataError:
                return fallback
            files.append(relative.as_posix())
        return files or fallback

    def status(self) -> dict[str, Any]:
        """Report output availability and basic format problems without raising."""
        processed_expected = list(PROCESSED_FILES)
        for sample in self._status_manifest_samples():
            if sample not in processed_expected:
                processed_expected.append(sample)
        expected_by_group = {
            "processed": processed_expected,
            "analysis": list(ANALYSIS_FILES),
            "baselines": list(BASELINES_FILES),
            "ml": list(ML_FILES),
        }
        groups: dict[str, dict[str, Any]] = {}
        for group, expected in expected_by_group.items():
            files: dict[str, dict[str, Any]] = {}
            missing: list[str] = []
            issues: list[dict[str, str]] = []
            for name in expected:
                try:
                    path, relative = self._group_file_path(group, name)
                except DashboardDataError as exc:
                    files[name] = {"exists": False, "bytes": None}
                    missing.append(name)
                    issues.append({"file": name, "problem": str(exc)})
                    continue
                try:
                    exists = path.is_file()
                except OSError as exc:
                    files[name] = {"exists": False, "bytes": None}
                    missing.append(name)
                    issues.append({"file": relative, "problem": f"cannot read file: {exc}"})
                    continue
                if not exists:
                    files[name] = {"exists": False, "bytes": None}
                    missing.append(name)
                    continue
                try:
                    size = path.stat().st_size
                except OSError as exc:
                    size = None
                    issues.append({"file": relative, "problem": f"cannot read file: {exc}"})
                files[name] = {"exists": True, "bytes": size}
                problem = _quick_problem(path, relative)
                if problem:
                    issues.append({"file": relative, "problem": problem})
            available = not missing
            complete = available and not issues
            groups[group] = {
                "available": available,
                "complete": complete,
                "missing_files": missing,
                "issues": issues,
                "files": files,
            }
        available_groups = [name for name, info in groups.items() if info["available"]]
        missing_groups = [name for name, info in groups.items() if not info["available"]]
        incomplete_groups = [
            name for name, info in groups.items() if info["available"] and not info["complete"]
        ]
        return {
            "data_status": DATA_STATUS,
            "read_only": READ_ONLY,
            "groups": groups,
            "available_groups": available_groups,
            "missing_groups": missing_groups,
            "incomplete_groups": incomplete_groups,
            "all_available": not missing_groups,
            "all_complete": all(info["complete"] for info in groups.values()),
            "row_limits": {"default": DEFAULT_ROW_LIMIT, "max": MAX_ROW_LIMIT},
        }

    def _asset_group(self, directory: Path, approved: tuple[str, ...]) -> dict[str, Any]:
        files: dict[str, dict[str, Any]] = {}
        available: list[str] = []
        missing: list[str] = []
        for name in approved:
            path = directory / name
            try:
                exists = path.is_file()
                size = path.stat().st_size if exists else None
            except OSError:
                exists, size = False, None
            files[name] = {"exists": exists, "bytes": size}
            if exists:
                available.append(name)
            else:
                missing.append(name)
        return {
            "approved": list(approved),
            "available": available,
            "missing": missing,
            "files": files,
        }

    def assets(self) -> dict[str, Any]:
        """Return only the explicitly approved figure and report catalog."""
        return {
            "read_only": READ_ONLY,
            "figures": self._asset_group(self.figures_dir, APPROVED_FIGURES),
            "reports": self._asset_group(self.reports_dir, APPROVED_REPORTS),
        }

    def asset_path(self, kind: str, name: str) -> Path:
        """Resolve one approved asset path. Arbitrary paths are rejected."""
        if kind == "figure":
            directory, approved = self.figures_dir, APPROVED_FIGURES
        elif kind == "report":
            directory, approved = self.reports_dir, APPROVED_REPORTS
        else:
            raise DashboardFilterError("Asset kind must be 'figure' or 'report'.")
        if not isinstance(name, str) or name not in approved:
            raise DashboardFilterError("Requested asset is not in the approved list.")
        path = directory / name
        try:
            resolved_directory = directory.resolve(strict=True)
            resolved_path = path.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise DashboardOutputUnavailable(kind, (name,)) from exc
        if not resolved_path.is_relative_to(resolved_directory):
            raise DashboardFilterError(
                "Requested asset resolves outside its approved asset directory."
            )
        if not resolved_path.is_file():
            raise DashboardOutputUnavailable(kind, (name,))
        return path

    def overview(self, machine_id: str | None = None) -> dict[str, Any]:
        manifest = self._json(
            "processed",
            "manifest.json",
            (
                "machines", "source", "row_count", "active_row_count", "event_count",
                "session_count", "machine_count", "active_definition", "session_key_format",
            ),
        )
        validation = self._json(
            "processed",
            "validation_report.json",
            ("is_valid", "rows_read", "rows_with_errors", "error_count", "warning_count",
             "warnings_by_code"),
        )
        phase2 = self._json("analysis", "phase2_summary.json", ("analysis", "dataset"))
        phase3 = self._json("baselines", "phase3_summary.json", ("analysis", "dataset"))
        phase4 = self._json(
            "ml",
            "phase4_summary.json",
            ("analysis", "dataset", "improvement_rule", "improvement_checks"),
        )
        for payload, label in (
            (phase2, "analysis/phase2_summary.json"),
            (phase3, "baselines/phase3_summary.json"),
            (phase4, "ml/phase4_summary.json"),
        ):
            _require_simulated(payload, label)

        phase2_dataset = _require_dict_field(phase2, "dataset", "analysis/phase2_summary.json")
        _require_keys(
            phase2_dataset,
            ("row_count", "active_row_count", "active_percentage", "inactive_row_count",
             "session_count", "event_count", "machine_count", "machine_ids",
             "validation_warning_count", "validation_warnings_by_code"),
            "analysis/phase2_summary.json dataset",
        )
        phase3_dataset = _require_dict_field(phase3, "dataset", "baselines/phase3_summary.json")
        _require_keys(
            phase3_dataset,
            ("row_count", "training_row_count", "evaluation_row_count",
             "primary_train_alarm_rate", "sensitivity_train_alarm_rates", "machine_ids"),
            "baselines/phase3_summary.json dataset",
        )
        phase4_dataset = _require_dict_field(phase4, "dataset", "ml/phase4_summary.json")
        _require_keys(
            phase4_dataset,
            ("row_count", "training_row_count", "evaluation_row_count",
             "primary_train_alarm_rate", "sensitivity_train_alarm_rates", "machine_ids"),
            "ml/phase4_summary.json dataset",
        )
        phase3_methods = _require_list_field(
            phase3["analysis"], "methods", "baselines/phase3_summary.json analysis"
        )
        phase4_methods = _require_list_field(
            phase4["analysis"], "methods", "ml/phase4_summary.json analysis"
        )
        improvement_rule = phase4.get("improvement_rule")
        if not isinstance(improvement_rule, str):
            raise DashboardDataError("ml/phase4_summary.json improvement_rule must be text.")
        checks = _require_list_field(phase4, "improvement_checks", "ml/phase4_summary.json")
        strict_count = 0
        for check in checks:
            if not isinstance(check, dict):
                raise DashboardDataError("ml/phase4_summary.json has an invalid improvement check.")
            _require_keys(
                check,
                ("machine_id", "ml_method", "phase3_method", "strict_improvement"),
                "ml/phase4_summary.json improvement check",
            )
            if not isinstance(check["strict_improvement"], bool):
                raise DashboardDataError("ml/phase4_summary.json has a non-boolean improvement flag.")
            if check["strict_improvement"]:
                strict_count += 1

        machines = self._manifest_machines(manifest)
        machine_filter = _validate_machine_id(machine_id, set(machines))
        sample_files = [info["processed_file"] for info in machines.values()]
        self._require_files("processed", sample_files)

        cards: list[dict[str, Any]] = []
        for current_id, info in machines.items():
            if machine_filter is not None and current_id != machine_filter:
                continue
            entry = info["entry"]
            _require_keys(
                entry,
                ("row_count", "session_count", "active_row_count", "event_count"),
                "processed/manifest.json machine entry",
            )
            relative = info["processed_file"]
            records = self._jsonl("processed", relative, SAMPLE_REQUIRED_FIELDS)
            if not records:
                raise DashboardDataError(f"processed/{relative} has no sample records.")
            latest_record = records[-1]
            if latest_record.get("machine_id") != current_id:
                raise DashboardDataError(
                    f"processed/{relative} contains a sample with a different machine_id."
                )
            latest = _compact_sample(latest_record, f"processed/{relative}")
            cards.append({
                "machine_id": current_id,
                "machine_type": info["machine_type"],
                "row_count": entry["row_count"],
                "session_count": entry["session_count"],
                "active_row_count": entry["active_row_count"],
                "event_count": entry["event_count"],
                "processed_file": relative,
                "latest_record": latest,
            })

        source = _sanitize_source(manifest.get("source"), "processed/manifest.json")
        return {
            "available": True,
            "data_status": DATA_STATUS,
            "read_only": READ_ONLY,
            "filters": {"machine_id": machine_filter},
            "provenance": {
                "source": source,
                "row_count": manifest.get("row_count"),
                "active_row_count": manifest.get("active_row_count"),
                "event_count": manifest.get("event_count"),
                "session_count": manifest.get("session_count"),
                "machine_count": manifest.get("machine_count"),
                "active_definition": manifest.get("active_definition"),
                "session_key_format": manifest.get("session_key_format"),
                "pipeline_version": manifest.get("pipeline_version"),
                "schema_version": manifest.get("schema_version"),
            },
            "dataset": dict(phase2_dataset),
            "validation": {
                "is_valid": validation.get("is_valid"),
                "rows_read": validation.get("rows_read"),
                "rows_parsed": validation.get("rows_parsed"),
                "rows_with_errors": validation.get("rows_with_errors"),
                "error_count": validation.get("error_count"),
                "warning_count": validation.get("warning_count"),
                "errors_by_code": validation.get("errors_by_code", {}),
                "warnings_by_code": validation.get("warnings_by_code", {}),
            },
            "machines": cards,
            "phase3": {
                "analysis": {
                    "name": phase3["analysis"].get("name"),
                    "phase": phase3["analysis"].get("phase"),
                    "data_status": phase3["analysis"].get("data_status"),
                },
                "dataset": {
                    key: phase3_dataset.get(key)
                    for key in (
                        "row_count", "training_row_count", "evaluation_row_count",
                        "primary_train_alarm_rate", "sensitivity_train_alarm_rates",
                    )
                },
                "methods": phase3_methods,
            },
            "phase4": {
                "analysis": {
                    "name": phase4["analysis"].get("name"),
                    "phase": phase4["analysis"].get("phase"),
                    "data_status": phase4["analysis"].get("data_status"),
                },
                "dataset": {
                    key: phase4_dataset.get(key)
                    for key in (
                        "row_count", "training_row_count", "evaluation_row_count",
                        "primary_train_alarm_rate", "sensitivity_train_alarm_rates",
                        "feature_count",
                    )
                },
                "methods": phase4_methods,
                "improvement_rule": improvement_rule,
                "strict_improvement_count": strict_count,
                "improvement_check_count": len(checks),
            },
            "notes": {
                "latest_record": (
                    "Latest recorded row in the simulated dataset; not live telemetry."
                ),
                "labels": "Synthetic event labels are annotations, not confirmed physical faults.",
                "units": "Sensor units and valid ranges are not documented.",
            },
        }

    def sessions(
        self,
        machine_id: str | None = None,
        split: str | None = None,
        limit: int = DEFAULT_ROW_LIMIT,
    ) -> dict[str, Any]:
        checked_limit = _check_limit(limit)
        analysis_rows = self._csv("analysis", "sessions_analysis.csv", ANALYSIS_SESSION_COLUMNS)
        processed_rows = self._csv("processed", "sessions.csv", PROCESSED_SESSION_COLUMNS)
        split_rows = self._csv("baselines", "split_sessions.csv", SPLIT_SESSION_COLUMNS)

        analysis_by_key = _index_by_key(analysis_rows, "session_key", "analysis/sessions_analysis.csv")
        processed_by_key = _index_by_key(
            processed_rows, "session_key", "processed/sessions.csv"
        )
        split_by_key = _index_by_key(split_rows, "session_key", "baselines/split_sessions.csv")
        known_machines = {
            str(row.get("machine_id")) for row in analysis_rows if row.get("machine_id")
        }
        machine_filter = _validate_machine_id(machine_id, known_machines)
        if split is not None and split not in ("train", "eval"):
            raise DashboardFilterError("split must be 'train' or 'eval'.")

        rows: list[dict[str, Any]] = []
        for key, row in analysis_by_key.items():
            if key not in split_by_key:
                raise DashboardDataError(
                    f"analysis/sessions_analysis.csv session {key} is missing from "
                    "baselines/split_sessions.csv."
                )
            if key not in processed_by_key:
                raise DashboardDataError(
                    f"analysis/sessions_analysis.csv session {key} is missing from "
                    "processed/sessions.csv."
                )
            split_row = split_by_key[key]
            processed_row = processed_by_key[key]
            if split_row.get("split") not in ("train", "eval"):
                raise DashboardDataError(
                    f"baselines/split_sessions.csv session {key} has an invalid split value."
                )
            if (
                row.get("machine_id") != split_row.get("machine_id")
                or row.get("machine_id") != processed_row.get("machine_id")
                or row.get("session_id") != split_row.get("session_id")
                or row.get("session_id") != processed_row.get("session_id")
            ):
                raise DashboardDataError(f"Session outputs disagree for {key}.")
            if machine_filter is not None and row.get("machine_id") != machine_filter:
                continue
            if split is not None and split_row.get("split") != split:
                continue
            rows.append({
                "machine_id": row.get("machine_id"),
                "machine_type": row.get("machine_type"),
                "session_id": row.get("session_id"),
                "session_key": key,
                "split": split_row.get("split"),
                "start_timestamp": row.get("start_timestamp"),
                "end_timestamp": row.get("end_timestamp"),
                "sample_count": row.get("sample_count"),
                "duration_seconds": row.get("duration_seconds"),
                "active_sample_count": row.get("active_sample_count"),
                "active_percentage": row.get("active_percentage"),
                "event_count": row.get("event_count"),
                "event_ids": _split_pipe(row.get("event_ids")),
                "gap_before_seconds": row.get("gap_before_seconds"),
                "first_source_line": processed_row.get("first_source_line"),
                "last_source_line": processed_row.get("last_source_line"),
            })

        durations: list[float] = []
        sample_counts: list[int] = []
        active_counts: list[int] = []
        for row in rows:
            try:
                durations.append(float(row["duration_seconds"]))
                sample_counts.append(int(row["sample_count"]))
                active_counts.append(int(row["active_sample_count"]))
            except (TypeError, ValueError) as exc:
                raise DashboardDataError(
                    "analysis/sessions_analysis.csv has invalid numeric session values."
                ) from exc
        total_samples = sum(sample_counts)
        total_active = sum(active_counts)
        block = _row_block(rows, checked_limit)
        return {
            "available": True,
            "data_status": DATA_STATUS,
            "read_only": READ_ONLY,
            "filters": {"machine_id": machine_filter, "split": split},
            "allowed_splits": ["train", "eval"],
            "summary": {
                "session_count": len(rows),
                "returned_session_count": block["returned_rows"],
                "sample_count": total_samples,
                "active_sample_count": total_active,
                "active_percentage": (100.0 * total_active / total_samples) if total_samples else None,
                "recorded_duration_seconds": sum(durations),
                "sessions_with_events": sum(
                    1 for row in rows if isinstance(row.get("event_count"), int)
                    and row["event_count"] > 0
                ),
            },
            "sessions": block,
            "notes": {
                "utilization": (
                    "Shows recorded session time and active-row share only. Physical machine "
                    "utilization is not defined by this dataset."
                ),
                "timestamps": "Timestamps have no documented timezone; session gaps are preserved.",
            },
        }

    def _session_flags(
        self,
        machine_id: str,
        session_id: int,
        session_key: str,
        method: str,
        limit: int,
    ) -> dict[str, Any]:
        if method in PHASE3_METHODS:
            group = "baselines"
            filename = "evaluation_flags.csv"
            required = EVAL_FLAG_BASE_COLUMNS + (
                f"score_{method}", f"flagged_{method}", f"triggered_sensors_{method}",
            )
            source_phase = 3
        else:
            group = "ml"
            filename = "ml_evaluation_flags.csv"
            required = EVAL_FLAG_BASE_COLUMNS + (
                f"score_{method}", f"flagged_{method}", f"explanation_{method}",
                f"explanation_value_{method}",
            )
            source_phase = 4
        rows = self._csv(group, filename, required)
        matched: list[dict[str, Any]] = []
        for row in rows:
            if (
                row.get("machine_id") != machine_id
                or row.get("session_id") != session_id
                or row.get("session_key") != session_key
            ):
                continue
            item: dict[str, Any] = {
                "source_line": row.get("source_line"),
                "score": row.get(f"score_{method}"),
                "flagged": row.get(f"flagged_{method}"),
            }
            if source_phase == 3:
                item["triggered_sensors"] = _split_pipe(row.get(f"triggered_sensors_{method}"))
            else:
                item["explanation"] = row.get(f"explanation_{method}")
                item["explanation_value"] = row.get(f"explanation_value_{method}")
            matched.append(item)
        block = _row_block(matched, limit)
        return {
            "available": bool(matched),
            "method": method,
            "method_label": METHOD_LABELS[method],
            "source_phase": source_phase,
            "train_alarm_rate": PRIMARY_TRAIN_ALARM_RATE,
            **block,
            "note": (
                None if matched else
                "Evaluation flags exist only for evaluation sessions at the primary 5% budget."
            ),
        }

    def sensor_trends(
        self,
        machine_id: str,
        session_id: int,
        method: str | None = None,
        limit: int = DEFAULT_ROW_LIMIT,
    ) -> dict[str, Any]:
        checked_limit = _check_limit(limit)
        if machine_id is None:
            raise DashboardFilterError("machine_id is required.")
        checked_session = _validate_session_id(session_id)
        if checked_session is None:
            raise DashboardFilterError("session_id is required.")
        checked_method = _validate_method(method, ALL_METHODS)
        manifest = self._json("processed", "manifest.json", ("machines",))
        machines = self._manifest_machines(manifest)
        machine_filter = _validate_machine_id(machine_id, set(machines))
        assert machine_filter is not None

        session_rows = self._csv("analysis", "sessions_analysis.csv", ANALYSIS_SESSION_COLUMNS)
        matching_sessions = [
            row for row in session_rows
            if row.get("machine_id") == machine_filter
            and row.get("session_id") == checked_session
        ]
        if not matching_sessions:
            raise DashboardFilterError(
                f"Unknown session {checked_session} for machine {machine_filter}."
            )
        if len(matching_sessions) > 1:
            raise DashboardDataError(
                "analysis/sessions_analysis.csv lists the selected session more than once."
            )
        session_row = matching_sessions[0]
        session_key = session_row.get("session_key")
        if not isinstance(session_key, str) or not session_key:
            raise DashboardDataError("analysis/sessions_analysis.csv has an invalid session_key.")

        events_rows = self._csv("analysis", "events_analysis.csv", EVENT_COLUMNS)
        regime_rows = self._csv("analysis", "regime_runs.csv", REGIME_COLUMNS)
        sensor_summary_rows = self._csv(
            "analysis", "session_sensor_summary.csv", SESSION_SENSOR_COLUMNS
        )
        relative = machines[machine_filter]["processed_file"]
        records = self._jsonl("processed", relative, SAMPLE_REQUIRED_FIELDS)
        samples: list[dict[str, Any]] = []
        for record in records:
            if record.get("machine_id") != machine_filter:
                raise DashboardDataError(
                    f"processed/{relative} contains a sample with a different machine_id."
                )
            if record.get("session_id") != checked_session:
                continue
            if record.get("session_key") != session_key:
                raise DashboardDataError(
                    f"processed/{relative} has a session_key that does not match session "
                    f"{checked_session}."
                )
            samples.append(_compact_sample(record, f"processed/{relative}"))
        if not samples:
            raise DashboardDataError(
                f"processed/{relative} has no samples for session {session_key}."
            )

        session_events = [
            dict(row) for row in events_rows
            if row.get("machine_id") == machine_filter
            and row.get("session_id") == checked_session
        ]
        session_regime = [
            dict(row) for row in regime_rows
            if row.get("machine_id") == machine_filter
            and row.get("session_id") == checked_session
        ]
        session_sensor_summary = [
            dict(row) for row in sensor_summary_rows
            if row.get("machine_id") == machine_filter
            and row.get("session_id") == checked_session
        ]
        session_meta = dict(session_row)
        session_meta["event_ids"] = _split_pipe(session_row.get("event_ids"))
        flags_payload = (
            self._session_flags(
                machine_filter, checked_session, session_key, checked_method, checked_limit
            )
            if checked_method is not None else None
        )
        return {
            "available": True,
            "data_status": DATA_STATUS,
            "read_only": READ_ONLY,
            "filters": {
                "machine_id": machine_filter,
                "session_id": checked_session,
                "method": checked_method,
            },
            "machine": {
                "machine_id": machine_filter,
                "machine_type": machines[machine_filter]["machine_type"],
            },
            "session": session_meta,
            "sensor_columns": list(SENSOR_COLUMNS),
            "sensor_units": "not documented",
            "samples": _row_block(samples, checked_limit),
            "sensor_summary": _row_block(session_sensor_summary, checked_limit),
            "events": _row_block(session_events, checked_limit),
            "regime_runs": _row_block(session_regime, checked_limit),
            "flags": flags_payload,
            "notes": {
                "simulated": "All values come from the simulated dataset; no live readings.",
                "sensors": "Sensor units and valid ranges are not documented.",
                "timestamps": "Display timestamps as recorded; no timezone is assigned.",
            },
        }

    def events(
        self,
        machine_id: str | None = None,
        session_id: int | None = None,
        fault_type: str | None = None,
        limit: int = DEFAULT_ROW_LIMIT,
    ) -> dict[str, Any]:
        checked_limit = _check_limit(limit)
        checked_session = _validate_session_id(session_id)
        if checked_session is not None and machine_id is None:
            raise DashboardFilterError("session_id requires machine_id.")
        if fault_type is not None:
            if not isinstance(fault_type, str) or fault_type not in FAULT_TYPES:
                expected = ", ".join(FAULT_TYPES)
                raise DashboardFilterError(
                    f"Unknown fault_type {fault_type!r}. Expected one of: {expected}."
                )
        session_rows = self._csv("analysis", "sessions_analysis.csv", ANALYSIS_SESSION_COLUMNS)
        event_rows = self._csv("analysis", "events_analysis.csv", EVENT_COLUMNS)
        overlap_rows = self._csv("analysis", "event_overlaps.csv", OVERLAP_COLUMNS)
        regime_rows = self._csv("analysis", "regime_runs.csv", REGIME_COLUMNS)

        known_machines = {
            str(row.get("machine_id")) for row in session_rows if row.get("machine_id")
        }
        machine_filter = _validate_machine_id(machine_id, known_machines)
        if checked_session is not None:
            exists = any(
                row.get("machine_id") == machine_filter
                and row.get("session_id") == checked_session
                for row in session_rows
            )
            if not exists:
                raise DashboardFilterError(
                    f"Unknown session {checked_session} for machine {machine_filter}."
                )

        selected_sessions = [
            row for row in session_rows
            if (machine_filter is None or row.get("machine_id") == machine_filter)
            and (checked_session is None or row.get("session_id") == checked_session)
        ]
        session_payloads = [
            {
                "machine_id": row.get("machine_id"),
                "session_id": row.get("session_id"),
                "session_key": row.get("session_key"),
                "start_timestamp": row.get("start_timestamp"),
                "end_timestamp": row.get("end_timestamp"),
                "sample_count": row.get("sample_count"),
                "duration_seconds": row.get("duration_seconds"),
                "active_percentage": row.get("active_percentage"),
                "event_count": row.get("event_count"),
                "event_ids": _split_pipe(row.get("event_ids")),
            }
            for row in selected_sessions
        ]
        selected_events = [
            dict(row) for row in event_rows
            if (machine_filter is None or row.get("machine_id") == machine_filter)
            and (checked_session is None or row.get("session_id") == checked_session)
            and (fault_type is None or row.get("fault_type") == fault_type)
        ]
        selected_overlaps = [
            dict(row) for row in overlap_rows
            if (machine_filter is None or row.get("machine_id") == machine_filter)
            and (checked_session is None or row.get("session_id") == checked_session)
            and (
                fault_type is None
                or row.get("fault_type_a") == fault_type
                or row.get("fault_type_b") == fault_type
            )
        ]
        selected_regime = [
            dict(row) for row in regime_rows
            if (machine_filter is None or row.get("machine_id") == machine_filter)
            and (checked_session is None or row.get("session_id") == checked_session)
        ]
        return {
            "available": True,
            "data_status": DATA_STATUS,
            "read_only": READ_ONLY,
            "filters": {
                "machine_id": machine_filter,
                "session_id": checked_session,
                "fault_type": fault_type,
            },
            "allowed_fault_types": list(FAULT_TYPES),
            "tables": {
                "sessions": _row_block(session_payloads, checked_limit),
                "events": _row_block(selected_events, checked_limit),
                "event_overlaps": _row_block(selected_overlaps, checked_limit),
                "regime_runs": _row_block(selected_regime, checked_limit),
            },
            "notes": {
                "synthetic_labels": (
                    "Event IDs and fault types are synthetic annotations, not confirmed physical faults."
                ),
                "overlaps": "Overlap rows count for both active events.",
            },
        }

    def baselines(
        self,
        machine_id: str | None = None,
        method: str | None = None,
        train_alarm_rate: float = PRIMARY_TRAIN_ALARM_RATE,
        limit: int = DEFAULT_ROW_LIMIT,
    ) -> dict[str, Any]:
        checked_limit = _check_limit(limit)
        label = "baselines/phase3_summary.json"
        summary = self._json("baselines", "phase3_summary.json", ("analysis", "dataset"))
        _require_simulated(summary, label)
        machine_filter = _validate_machine_id(machine_id, _summary_machine_ids(summary, label))
        method_filter = _validate_method(method, PHASE3_METHODS)
        rates = _budget_rates(summary, label)
        budget = _validate_budget(train_alarm_rate, rates)
        analysis = _require_dict_field(summary, "analysis", label)
        methods_meta = _require_list_field(analysis, "methods", label)
        caveats = _require_list_field(analysis, "caveats", label)
        dataset = _require_dict_field(summary, "dataset", label)

        metrics_rows = self._csv("baselines", "method_metrics.csv", BASELINE_METRIC_COLUMNS)
        threshold_rows = self._csv(
            "baselines", "baseline_thresholds.csv", BASELINE_THRESHOLD_COLUMNS
        )
        sensitivity_rows = self._csv(
            "baselines", "threshold_sensitivity.csv", SENSITIVITY_COLUMNS
        )
        event_rows = self._csv("baselines", "per_event_detection.csv", BASE_PER_EVENT_COLUMNS)
        episode_rows = self._csv(
            "baselines", "false_positive_episodes.csv", BASE_EPISODE_COLUMNS
        )
        diagnostic_rows = self._csv(
            "baselines", "training_flag_diagnostic.csv", DIAGNOSTIC_COLUMNS
        )
        sensor_flag_rows = self._csv("baselines", "sensor_flag_counts.csv", SENSOR_FLAG_COLUMNS)

        def matches(row: dict[str, Any]) -> bool:
            return (
                (machine_filter is None or row.get("machine_id") == machine_filter)
                and (method_filter is None or row.get("method") == method_filter)
            )

        is_primary = math.isclose(
            budget, PRIMARY_TRAIN_ALARM_RATE, rel_tol=1e-9, abs_tol=1e-12
        )
        if is_primary:
            metrics_source = "method_metrics.csv"
            selected_metrics = [
                dict(row) for row in metrics_rows
                if matches(row) and _budget_matches(row, budget)
            ]
        else:
            metrics_source = "threshold_sensitivity.csv"
            selected_metrics = [
                dict(row) for row in sensitivity_rows
                if matches(row) and _budget_matches(row, budget)
            ]
        selected_thresholds = [dict(row) for row in threshold_rows if matches(row)]
        selected_sensitivity = [dict(row) for row in sensitivity_rows if matches(row)]
        selected_events = [dict(row) for row in event_rows if matches(row)]
        selected_episodes = [dict(row) for row in episode_rows if matches(row)]
        selected_diagnostics = [dict(row) for row in diagnostic_rows if matches(row)]
        selected_sensor_flags = [dict(row) for row in sensor_flag_rows if matches(row)]
        split_rule = None
        split = summary.get("split")
        if isinstance(split, dict) and isinstance(split.get("rule"), str):
            split_rule = split["rule"]
        return {
            "available": True,
            "data_status": DATA_STATUS,
            "read_only": READ_ONLY,
            "filters": {
                "machine_id": machine_filter,
                "method": method_filter,
                "train_alarm_rate": budget,
            },
            "allowed_methods": list(PHASE3_METHODS),
            "allowed_train_alarm_rates": rates,
            "method_labels": {name: METHOD_LABELS[name] for name in PHASE3_METHODS},
            "metrics_source": metrics_source,
            "dataset": dict(dataset),
            "split_rule": split_rule,
            "methods": methods_meta,
            "caveats": caveats,
            "tables": {
                "metrics": _row_block(selected_metrics, checked_limit),
                "thresholds": _row_block(selected_thresholds, checked_limit),
                "threshold_sensitivity": _row_block(selected_sensitivity, checked_limit),
                "per_event_detection": _row_block(selected_events, checked_limit),
                "false_positive_episodes": _row_block(selected_episodes, checked_limit),
                "training_flag_diagnostic": _row_block(selected_diagnostics, checked_limit),
                "sensor_flag_counts": _row_block(selected_sensor_flags, checked_limit),
            },
            "notes": {
                "budget": (
                    "metrics rows use the requested training alarm budget. The thresholds table "
                    "is the stored primary 5% threshold; sensitivity rows cover all budgets."
                ),
                "per_event": "Per-event detection rows are stored for the primary 5% budget only.",
                "labels": "Metrics use synthetic active-event labels for evaluation only.",
            },
        }

    def ml(
        self,
        machine_id: str | None = None,
        method: str | None = None,
        train_alarm_rate: float = PRIMARY_TRAIN_ALARM_RATE,
        limit: int = DEFAULT_ROW_LIMIT,
    ) -> dict[str, Any]:
        checked_limit = _check_limit(limit)
        label = "ml/phase4_summary.json"
        summary = self._json(
            "ml",
            "phase4_summary.json",
            ("analysis", "dataset", "improvement_rule", "improvement_checks"),
        )
        _require_simulated(summary, label)
        machine_filter = _validate_machine_id(machine_id, _summary_machine_ids(summary, label))
        method_filter = _validate_method(method, ALL_METHODS)
        rates = _budget_rates(summary, label)
        budget = _validate_budget(train_alarm_rate, rates)
        analysis = _require_dict_field(summary, "analysis", label)
        methods_meta = _require_list_field(analysis, "methods", label)
        phase3_reference = _require_list_field(analysis, "phase3_reference_methods", label)
        caveats = _require_list_field(analysis, "caveats", label)
        dataset = _require_dict_field(summary, "dataset", label)
        _require_keys(
            dataset,
            ("training_row_count", "evaluation_row_count", "primary_train_alarm_rate",
             "sensitivity_train_alarm_rates", "machine_ids"),
            f"{label} dataset",
        )
        improvement_rule = summary.get("improvement_rule")
        if not isinstance(improvement_rule, str):
            raise DashboardDataError(f"{label} improvement_rule must be text.")

        metrics_rows = self._csv(
            "ml", "comparison_metrics.csv", COMPARISON_METRIC_COLUMNS
        )
        threshold_rows = self._csv(
            "ml", "comparison_thresholds.csv", COMPARISON_THRESHOLD_COLUMNS
        )
        sensitivity_rows = self._csv(
            "ml", "comparison_threshold_sensitivity.csv", COMPARISON_SENSITIVITY_COLUMNS
        )
        event_rows = self._csv(
            "ml", "comparison_per_event_detection.csv", COMPARISON_PER_EVENT_COLUMNS
        )
        episode_rows = self._csv(
            "ml", "ml_false_positive_episodes.csv", BASE_EPISODE_COLUMNS
        )
        diagnostic_rows = self._csv(
            "ml", "ml_training_flag_diagnostic.csv", ML_DIAGNOSTIC_COLUMNS
        )
        pca_rows_all = self._csv("ml", "ml_pca_components.csv", PCA_COLUMNS)
        scaling_rows_all = self._csv("ml", "ml_scaling.csv", SCALING_COLUMNS)

        def matches(row: dict[str, Any]) -> bool:
            return (
                (machine_filter is None or row.get("machine_id") == machine_filter)
                and (method_filter is None or row.get("method") == method_filter)
            )

        is_primary = math.isclose(
            budget, PRIMARY_TRAIN_ALARM_RATE, rel_tol=1e-9, abs_tol=1e-12
        )
        if is_primary:
            metrics_source = "comparison_metrics.csv"
            selected_metrics = [
                dict(row) for row in metrics_rows
                if matches(row) and _budget_matches(row, budget)
            ]
        else:
            metrics_source = "comparison_threshold_sensitivity.csv"
            selected_metrics = [
                dict(row) for row in sensitivity_rows
                if matches(row) and _budget_matches(row, budget)
            ]
        selected_thresholds = [dict(row) for row in threshold_rows if matches(row)]
        selected_sensitivity = [dict(row) for row in sensitivity_rows if matches(row)]
        selected_events = [dict(row) for row in event_rows if matches(row)]
        selected_episodes = [dict(row) for row in episode_rows if matches(row)]
        selected_diagnostics = [dict(row) for row in diagnostic_rows if matches(row)]
        selected_pca = [
            dict(row) for row in pca_rows_all
            if (machine_filter is None or row.get("machine_id") == machine_filter)
            and (method_filter in (None, "pca_reconstruction"))
        ]
        selected_scaling = [
            dict(row) for row in scaling_rows_all
            if (machine_filter is None or row.get("machine_id") == machine_filter)
            and (method_filter is None or method_filter in PHASE4_METHODS)
        ]

        checks_raw = _require_list_field(summary, "improvement_checks", label)
        filtered_checks: list[dict[str, Any]] = []
        for check in checks_raw:
            if not isinstance(check, dict):
                raise DashboardDataError(f"{label} has an invalid improvement check.")
            _require_keys(
                check,
                ("machine_id", "ml_method", "phase3_method", "strict_improvement"),
                f"{label} improvement check",
            )
            if not isinstance(check["strict_improvement"], bool):
                raise DashboardDataError(f"{label} has a non-boolean improvement flag.")
            if machine_filter is not None and check.get("machine_id") != machine_filter:
                continue
            if method_filter is not None and method_filter not in (
                check.get("ml_method"), check.get("phase3_method")
            ):
                continue
            filtered_checks.append(check)
        strict_count = sum(1 for check in filtered_checks if check["strict_improvement"])
        return {
            "available": True,
            "data_status": DATA_STATUS,
            "read_only": READ_ONLY,
            "filters": {
                "machine_id": machine_filter,
                "method": method_filter,
                "train_alarm_rate": budget,
            },
            "allowed_methods": list(ALL_METHODS),
            "phase3_reference_methods": list(PHASE3_METHODS),
            "phase4_methods": list(PHASE4_METHODS),
            "allowed_train_alarm_rates": rates,
            "method_labels": {name: METHOD_LABELS[name] for name in ALL_METHODS},
            "metrics_source": metrics_source,
            "dataset": dict(dataset),
            "methods": methods_meta,
            "phase3_reference": phase3_reference,
            "caveats": caveats,
            "improvement": {
                "rule": improvement_rule,
                "strict_improvement_count": strict_count,
                "total_checks": len(filtered_checks),
                "checks": _row_block(filtered_checks, checked_limit),
            },
            "tables": {
                "metrics": _row_block(selected_metrics, checked_limit),
                "thresholds": _row_block(selected_thresholds, checked_limit),
                "threshold_sensitivity": _row_block(selected_sensitivity, checked_limit),
                "per_event_detection": _row_block(selected_events, checked_limit),
                "false_positive_episodes": _row_block(selected_episodes, checked_limit),
                "training_flag_diagnostic": _row_block(selected_diagnostics, checked_limit),
                "pca_components": _row_block(selected_pca, checked_limit),
                "scaling": _row_block(selected_scaling, checked_limit),
            },
            "notes": {
                "budget": (
                    "metrics rows use the requested training alarm budget. The thresholds table "
                    "is the stored primary 5% threshold; sensitivity rows cover all budgets."
                ),
                "per_event": "Per-event detection rows are stored for the primary 5% budget only.",
                "labels": (
                    "Synthetic labels never enter fitting or threshold selection; they are used "
                    "only for evaluation and diagnostics."
                ),
            },
        }

    def quality(
        self,
        flag: str | None = None,
        machine_id: str | None = None,
        limit: int = DEFAULT_ROW_LIMIT,
    ) -> dict[str, Any]:
        checked_limit = _check_limit(limit)
        if flag is not None:
            if not isinstance(flag, str) or flag not in UNUSUAL_FLAG_TYPES:
                expected = ", ".join(UNUSUAL_FLAG_TYPES)
                raise DashboardFilterError(
                    f"Unknown flag {flag!r}. Expected one of: {expected}."
                )
        manifest = self._json(
            "processed",
            "manifest.json",
            (
                "machines", "source", "row_count", "active_row_count", "event_count",
                "session_count", "machine_count", "active_definition", "session_key_format",
            ),
        )
        validation = self._json(
            "processed",
            "validation_report.json",
            ("is_valid", "rows_read", "rows_with_errors", "error_count", "warning_count",
             "warnings_by_code"),
        )
        unusual_rows = self._csv("analysis", "unusual_records.csv", UNUSUAL_COLUMNS)
        machines = self._manifest_machines(manifest)
        machine_filter = _validate_machine_id(machine_id, set(machines))
        selected_unusual = [
            dict(row) for row in unusual_rows
            if (flag is None or row.get("flag") == flag)
            and (machine_filter is None or row.get("machine_id") == machine_filter)
        ]
        missing_values = validation.get("missing_values")
        missing_summary: dict[str, Any] = {}
        if isinstance(missing_values, dict):
            missing_summary = {
                "required_empty_cells": missing_values.get("required_empty_cells"),
                "missing_value_tokens": missing_values.get("missing_value_tokens"),
            }
        duplicates = validation.get("duplicates")
        duplicate_summary: dict[str, Any] = {}
        if isinstance(duplicates, dict):
            duplicate_summary = {
                "exact_row_count": duplicates.get("exact_row_count"),
                "machine_timestamp_count": duplicates.get("machine_timestamp_count"),
            }
        machine_summary = validation.get("machine_summary")
        return {
            "available": True,
            "data_status": DATA_STATUS,
            "read_only": READ_ONLY,
            "filters": {"flag": flag, "machine_id": machine_filter},
            "allowed_unusual_flags": list(UNUSUAL_FLAG_TYPES),
            "provenance": {
                "source": _sanitize_source(manifest.get("source"), "processed/manifest.json"),
                "pipeline_version": manifest.get("pipeline_version"),
                "schema_version": manifest.get("schema_version"),
                "row_count": manifest.get("row_count"),
                "active_row_count": manifest.get("active_row_count"),
                "event_count": manifest.get("event_count"),
                "session_count": manifest.get("session_count"),
                "machine_count": manifest.get("machine_count"),
                "active_definition": manifest.get("active_definition"),
                "session_key_format": manifest.get("session_key_format"),
                "data_status": DATA_STATUS,
            },
            "validation": {
                "is_valid": validation.get("is_valid"),
                "rows_read": validation.get("rows_read"),
                "rows_parsed": validation.get("rows_parsed"),
                "rows_with_errors": validation.get("rows_with_errors"),
                "error_count": validation.get("error_count"),
                "warning_count": validation.get("warning_count"),
                "errors_by_code": validation.get("errors_by_code", {}),
                "warnings_by_code": validation.get("warnings_by_code", {}),
                "missing_values": missing_summary,
                "duplicates": duplicate_summary,
                "machine_summary": machine_summary if isinstance(machine_summary, dict) else {},
            },
            "unusual_records": _row_block(selected_unusual, checked_limit),
            "assets": self.assets(),
            "outputs": self.status(),
            "notes": {
                "simulated": "All results describe the simulated dataset only.",
                "units": "Sensor units, valid ranges, and some label definitions are not documented.",
                "read_only": "The dashboard reads existing outputs only and never edits them.",
            },
        }
