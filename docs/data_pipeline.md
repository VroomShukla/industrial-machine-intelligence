# Data Pipeline — Phase 1 Data Foundation

This document explains the Phase 1 Python pipeline, its validation rules, its output format, and how to run it from a clean environment.

**Scope:** Phase 1 covers ingestion, validation, processing, and storage only. It does not include machine learning, anomaly detection, a dashboard, machine connections, or Phase 2 work.

**Data status:** `data/raw/event_simulated_seed42.csv` is **simulated data**, not real ShopSabre or WinCNC telemetry. The pipeline reads it and never writes to it. Raw and processed data stay Git-ignored.

## 1. Requirements

- Python **3.11 or newer** (tested with Python 3.14.10).
- **No third-party Python packages** are needed. The pipeline and tests use only the standard library.
- The raw dataset at `data/raw/event_simulated_seed42.csv` (Git-ignored; get it from the approved team location).

## 2. Clean-environment setup and commands

Run these commands from the repository root.

### Git Bash on Windows

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m unittest discover -s tests -t . -v
python -m machine_intelligence validate
python -m machine_intelligence run
```

### PowerShell on Windows

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m unittest discover -s tests -t . -v
python -m machine_intelligence validate
python -m machine_intelligence run
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m unittest discover -s tests -t . -v
python -m machine_intelligence validate
python -m machine_intelligence run
```

Notes:

- `.venv/` is already Git-ignored.
- No `pip install` step is required. The package sits at the repository root, so `python -m machine_intelligence` works directly from the repo root.
- Optional editable install: `python -m pip install -e .` installs the project and an `imi` command (`imi validate`, `imi run`). It needs `setuptools`, which pip can fetch during build isolation.
- The full-dataset tests in `tests/test_real_dataset.py` are skipped when the Git-ignored raw CSV is absent. All other tests use small in-memory/temp CSV fixtures.

## 3. CLI commands

| Command | Purpose |
|---|---|
| `python -m machine_intelligence validate` | Ingest and validate the CSV. Prints counts, errors, warnings, missing values, duplicates, and machine summary. Writes nothing by default. Exit code 0 if valid, 1 if invalid or unreadable. |
| `python -m machine_intelligence validate --report PATH` | Same, and writes the complete JSON validation report (all issues) to `PATH`. |
| `python -m machine_intelligence run` | Validate, process, and store outputs under `data/processed/`. Exit code 0 on success, 1 if validation fails or input is unreadable. |
| `... --input PATH` | Use a different raw CSV. Default: `data/raw/event_simulated_seed42.csv`. |
| `... --output-dir DIR` | Change the processed output directory for `run`. Default: `data/processed`. |

Default pipeline run:

```bash
python -m machine_intelligence run
```

What happens on failure: if validation finds any **error**, the run stops with exit code 1. It prints the error groups and **writes no processed outputs**. Warnings do not block processing, and they are never hidden: they are printed by the CLI, saved in full in `data/processed/validation_report.json`, summarized in `manifest.json`, and listed in the Phase 1 report.

## 4. Pipeline stages

```
raw CSV (read-only)
   │
   ▼
[1] ingestion.py       read bytes, SHA-256, header, all physical records (including malformed rows)
   │
   ▼
[2] validation.py      header, types, missing values, duplicates, machine/session identity,
   │                   timestamps, event/active consistency; errors vs warnings
   │                   errors? ──► stop (no processed outputs)
   ▼
[3] processing.py      split by machine, group sessions by (machine_id, session_id),
   │                   build typed records; preserve labels/flags; derive is_active
   ▼
[4] storage.py         write per-machine JSONL, sessions.csv, validation_report.json, manifest.json
```

| Module | Responsibility |
|---|---|
| `machine_intelligence/schema.py` | Documented 19-column schema, fault types, fault flag map, condition labels, documented machine set, active definition, versions. |
| `machine_intelligence/ingestion.py` | Read-only CSV loader. Keeps raw fields as strings and every record (no row is silently skipped). |
| `machine_intelligence/validation.py` | All validation checks and the `ValidationReport` / `Issue` / `ParsedRecord` types. |
| `machine_intelligence/processing.py` | Converts validated rows to processed records. Raises if the report has errors. |
| `machine_intelligence/storage.py` | Deterministic writers for JSONL, CSV, validation report, and manifest with SHA-256 checksums. |
| `machine_intelligence/pipeline.py` | Runs ingest → validate → stop-or-process → store. |
| `machine_intelligence/cli.py`, `__main__.py` | `validate` and `run` commands. |

## 5. Validation rules

### 5.1 Errors (block processing)

Errors mean the data is structurally invalid or internally inconsistent.

| Area | Error codes | Check |
|---|---|---|
| File/header | `no_data_rows`, `duplicate_column_name`, `missing_required_column`, `unexpected_column`, `wrong_field_count` | File has data rows; header has the 19 documented columns exactly once each; no extra/missing columns; every row has the header's field count. Column order differences are only a warning. |
| Missing values | `missing_required_value`, `missing_value_token` | All columns except `active_event_ids`/`active_fault_types` must be non-empty. Tokens like `NA`, `NaN`, `null`, `None`, `N/A` are rejected. |
| Types | `invalid_timestamp`, `invalid_numeric`, `invalid_integer`, `invalid_binary_flag` | Timestamps match `YYYY-MM-DD HH:MM:SS.nnnnnnnnn` and are real dates. Sensors are finite decimals (no `nan`/`inf`). `session_id` and `active_event_count` are non-negative integers. `is_anomaly` and the four `fault_*` flags are exactly `0` or `1`. |
| Duplicates | `duplicate_exact_row`, `duplicate_timestamp` | No identical duplicate data rows. No repeated (`machine_id`, `timestamp`) pair. The same timestamp on two different machines is allowed. |
| Machine identity | `machine_type_conflict`, `documented_machine_mapping_mismatch` | One `machine_id` cannot map to two `machine_type` values. Documented pairs (`SIM-LATHE-001` ↔ `hardinge_lathe`, `SIM-ROUTER-001` ↔ `shopsabre_router`) must stay paired. |
| Timestamps / sessions | `timestamp_decreasing`, `in_session_step_not_1s`, `session_id_not_contiguous` | Per machine, timestamps must increase. Rows with the same `session_id` must be exactly 1.000000000 s apart. A session ID cannot reappear after another session on the same machine. |
| Events | `invalid_event_ids_format`, `invalid_fault_types_format`, `duplicate_active_event_id`, `duplicate_active_fault_type`, `invalid_event_id`, `unknown_fault_type` | Event fields are either empty or pipe-separated values with no empty or duplicate entries. Event IDs match `<machine_id>-EV<NNN>`. Fault types must be one of the four documented types. |
| Event / active consistency | `active_event_count_mismatch_ids`, `active_event_count_mismatch_types`, `is_anomaly_active_mismatch`, `condition_label_not_active_fault_type`, `condition_label_active_mismatch`, `fault_flag_mismatch` | `active_event_count` equals the number of IDs and fault types. `is_anomaly = 1` iff `active_event_count > 0`. Active rows must have a fault label that is one of their active fault types. Inactive rows cannot have a fault label. Each `fault_*` flag equals membership of that type in `active_fault_types`. |
| Event identity | `event_type_conflict`, `fault_type_order_mismatch` | An event ID must keep one fault type across single-event rows. On overlapping rows, the stored fault-type order must match the event-ID order. Types of always-overlapping events are inferred from the other event in the pair. |

### 5.2 Warnings (reported, do not block processing)

Warnings flag unusual values or patterns where no hard limit is documented. **No sensor units or valid ranges are invented.**

| Warning code | Meaning |
|---|---|
| `operating_load_above_one` | `operating_load > 1.0`. No valid range is documented; flagged as an open Phase 0 question. |
| `vibration_zero` | `vibration` is exactly `0.0`. No valid range is documented; flagged as an open Phase 0 question. |
| `negative_sensor_value` | A sensor value is negative. |
| `unexpected_active_event_count` | `active_event_count > 2` (outside the Phase 0 observed range 0–2; no upper limit is implied). |
| `unexpected_condition_label` | A `condition_label` outside the six documented labels. |
| `unexpected_machine_id`, `unexpected_machine_type` | A machine outside the documented Phase 0 set (reported once per new value). |
| `unexpected_data_source` | `data_source` is not `simulated` (reported once per new value). |
| `machine_rows_interleaved` | One machine's rows occur in more than one non-adjacent block in the file. |
| `session_boundary_without_gap` | The session ID changes but the timestamp step is 1 s or less (no gap between sessions). |
| `event_type_unresolved` | An event appears only in overlap rows and its type cannot be inferred. |
| `column_order_mismatch`, `utf8_bom_present` | Header columns are in a different order than documented, or the file has a UTF-8 BOM. |

### 5.3 Active-state definition

The pipeline uses the documented rule **`active_event_count > 0`** for the derived `is_active` field. Validation also confirms it equals `is_anomaly = 1` on every row. `condition_label != normal` is **not** used as the active rule, because the 720 `normal_regime_change` rows are not anomalies and not active.

## 6. Processed output format

All generated files are written under `data/processed/` (default) and are **Git-ignored** by `.gitignore`. Raw input is never modified. Processing stops on any error, so every stored row passed validation. No records are dropped.

```
data/processed/                      # Git-ignored (only .gitkeep is tracked)
├── manifest.json                    # reproducibility record, counts, checksums
├── validation_report.json           # complete validation report (all issues)
├── sessions.csv                     # one row per (machine_id, session_id)
└── samples/
    ├── SIM-LATHE-001.jsonl          # one JSON object per validated sample
    └── SIM-ROUTER-001.jsonl
```

### 6.1 `samples/<machine_id>.jsonl`

One JSON object per line, in original file order within each machine. Machines are stored separately and preserve `machine_id` and `machine_type`. Each record has the 19 original fields plus four derived fields:

| Field | Type | Notes |
|---|---|---|
| `source_line` | integer | CSV line number (header is line 1). |
| `timestamp` | string | Original timestamp text, unchanged. |
| `timestamp_ns` | integer | Nanoseconds computed from the naive timestamp for exact delta arithmetic. **Does not assign a timezone.** |
| `machine_id`, `machine_type` | string | Preserved from the raw row. |
| `session_id` | integer | Preserved from the raw row. |
| `session_key` | string | Derived `<machine_id>:<session_id>`; makes machine-scoped session identity explicit. |
| `spindle_speed`, `vibration`, `temperature`, `current`, `operating_load` | float | Parsed decimal values. Units remain undocumented; no range limits are imposed. Raw decimal text stays in the original CSV. |
| `condition_label` | string | Preserved from the raw row. |
| `is_anomaly` | integer 0/1 | Preserved from the raw row. |
| `is_active` | boolean | Derived: `active_event_count > 0`. Never derived from `condition_label`. |
| `active_event_count` | integer | Preserved from the raw row. |
| `active_event_ids` | array of strings | Original empty string becomes `[]`; pipe-separated IDs become an ordered array in stored order. |
| `active_fault_types` | array of strings | Same conversion as `active_event_ids`. |
| `fault_increased_vibration`, `fault_temperature_anomaly`, `fault_increased_current`, `fault_multi_sensor_fault` | integer 0/1 | Preserved from the raw row. |
| `data_source` | string | Preserved from the raw row (`simulated`). |

### 6.2 `sessions.csv`

One row per contiguous session block, keyed by `(machine_id, session_id)`. Sessions are never merged across timestamp gaps. Columns:

`machine_id, machine_type, session_id, session_key, row_count, active_row_count, start_timestamp, end_timestamp, first_source_line, last_source_line`

### 6.3 `validation_report.json`

Complete machine-readable validation report: source path/SHA-256/size, header, `is_valid`, row counts, error/warning counts by code, missing-value counts by column, duplicate counts and examples, per-machine summary, and every issue with severity, code, message, line, column, and value.

### 6.4 `manifest.json`

Reproducibility record for the run. It has no run timestamp, so reruns produce byte-identical files. Fields include: `pipeline_version`, `schema_version`, `source` (path, SHA-256, size, row count), `columns`, `active_definition`, `session_key_format`, `row_count`, `active_row_count`, `active_proportion`, `event_count`, `session_count`, `machine_count`, per-machine summaries with processed file names and hashes, `validation` counts, and `processed_files` with SHA-256 and byte size for each generated file (except the manifest itself).

## 7. Reproducibility and safety

- Raw CSV is opened read-only and its SHA-256 is recorded before and after processing.
- Running the pipeline again on the same input with the same arguments produces the same output files. A test checks this.
- Generated data stays under `data/processed/` and is ignored by Git. Do not force-add it.
- The pipeline never connects to WinCNC, a machine controller, a network, or sensors.
- The pipeline works on simulated data. Its results do not describe real ShopSabre IS408 behavior.

## 8. Known data-quality warnings and open questions

Current dataset: 0 errors; 323 warnings: 319 `operating_load_above_one` and 4 `vibration_zero`. Open questions remain from Phase 0: sensor units and valid ranges, generator code/seed confirmation, definitions of fault types/events/`normal_regime_change`, timezone and gap cause, and the rule that picks `condition_label` during double-event overlaps. See `reports/phase1_data_foundation.md` and `reports/phase0_data_audit.md`.
