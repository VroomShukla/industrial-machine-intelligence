"""Documented CSV schema constants (see docs/data_dictionary.md)."""

from __future__ import annotations

EXPECTED_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "machine_id",
    "machine_type",
    "spindle_speed",
    "vibration",
    "temperature",
    "current",
    "operating_load",
    "condition_label",
    "is_anomaly",
    "session_id",
    "active_event_count",
    "active_event_ids",
    "active_fault_types",
    "fault_increased_vibration",
    "fault_temperature_anomaly",
    "fault_increased_current",
    "fault_multi_sensor_fault",
    "data_source",
)

SENSOR_COLUMNS: tuple[str, ...] = (
    "spindle_speed",
    "vibration",
    "temperature",
    "current",
    "operating_load",
)

FAULT_TYPES: tuple[str, ...] = (
    "increased_vibration",
    "temperature_anomaly",
    "increased_current",
    "multi_sensor_fault",
)
FAULT_FLAG_COLUMNS: dict[str, str] = {name: f"fault_{name}" for name in FAULT_TYPES}
BINARY_FLAG_COLUMNS: tuple[str, ...] = ("is_anomaly",) + tuple(FAULT_FLAG_COLUMNS.values())

ACTIVE_FAULT_LABELS = frozenset(FAULT_TYPES)
INACTIVE_CONDITION_LABELS = frozenset({"normal", "normal_regime_change"})
CONDITION_LABELS = ACTIVE_FAULT_LABELS | INACTIVE_CONDITION_LABELS

EVENT_FIELD_COLUMNS: tuple[str, ...] = ("active_event_ids", "active_fault_types")
REQUIRED_NONEMPTY_COLUMNS: tuple[str, ...] = tuple(
    col for col in EXPECTED_COLUMNS if col not in EVENT_FIELD_COLUMNS
)

# Documented in Phase 0 for this simulated dataset. Other values are warnings, not errors.
DOCUMENTED_MACHINES: dict[str, str] = {
    "SIM-LATHE-001": "hardinge_lathe",
    "SIM-ROUTER-001": "shopsabre_router",
}
DOCUMENTED_MACHINE_TYPES = frozenset(DOCUMENTED_MACHINES.values())
DOCUMENTED_DATA_SOURCES = frozenset({"simulated"})

ACTIVE_DEFINITION = "active_event_count > 0"
SESSION_KEY_FORMAT = "<machine_id>:<session_id>"
PIPELINE_VERSION = "0.1.0"
SCHEMA_VERSION = 1
