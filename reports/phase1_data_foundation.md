# Phase 1 — Data Foundation Report

- Report date: 2026-12-29
- Status: **Phase 1 implementation complete for the stated scope.** Phase 2 has not started.
- Dataset: `data/raw/event_simulated_seed42.csv`
- SHA-256 (unchanged): `d8d5c2eb897068d913ab956172308b685a3df4626f7fb0f2468b4afa4f50d65f`
- Data status: **simulated data**, not real ShopSabre or WinCNC telemetry.

## 1. Scope and rules followed

Implemented:

- Python project structure, dependency manifest, and setup instructions.
- Read-only CSV ingestion.
- Separate error and warning validation for columns, data types, missing values, duplicates, machine/session identity, timestamps, event counts/identifiers, and active state.
- Session-aware processing with per-machine identity preserved.
- Deterministic processed storage under Git-ignored `data/processed/`.
- Automated tests and pipeline documentation.

Not done (out of scope): machine learning, anomaly detection, dashboard, live machine or controller connection, sensor installation, Phase 2 work, and changes to the raw CSV or Phase 0 documents.

Rules enforced in code:

- Original CSV is only read; its SHA-256 is recorded.
- Two machines stay separate; machines are never combined into one dataset.
- Sessions are keyed by `(machine_id, session_id)` and never merged across timestamp gaps.
- Active state is `active_event_count > 0`; `condition_label != normal` is not used because `normal_regime_change` is not an anomaly.
- Sensor units, valid ranges, and machine behavior are not invented. Unknown limits produce warnings only.

## 2. Project structure

```
industrial-machine-intelligence/
├── .gitignore                         # generated data and Python tooling ignored
├── README.md                          # original overview + Phase 1 pointer
├── pyproject.toml                     # dependency manifest (no third-party deps)
├── machine_intelligence/              # Phase 1 Python package (standard library only)
│   ├── __init__.py
│   ├── __main__.py                    # python -m machine_intelligence
│   ├── schema.py                      # documented columns, labels, active definition
│   ├── ingestion.py                   # read-only CSV ingestion
│   ├── validation.py                  # errors, warnings, parsed records
│   ├── processing.py                  # per-machine split, session grouping, typed records
│   ├── storage.py                     # JSONL, CSV, validation report, manifest writers
│   ├── pipeline.py                    # ingest → validate → process → store
│   └── cli.py                         # validate and run commands
├── tests/                             # unittest suite (38 tests)
│   ├── __init__.py
│   ├── helpers.py                     # small synthetic CSV fixtures
│   ├── test_ingestion.py
│   ├── test_validation.py
│   ├── test_processing_storage.py
│   ├── test_real_dataset.py
│   └── test_cli.py
├── docs/
│   ├── data_pipeline.md               # pipeline, validation rules, output format, setup
│   ├── data_dictionary.md             # Phase 0 (unchanged)
│   ├── data_sources.md                # Phase 0 (unchanged)
│   └── safety_and_permissions.md      # Phase 0 (unchanged)
├── reports/
│   ├── phase0_project_inventory.md    # Phase 0 (unchanged)
│   ├── phase0_data_audit.md           # Phase 0 (unchanged)
│   └── phase1_data_foundation.md      # this report
└── data/
    ├── raw/event_simulated_seed42.csv # original, Git-ignored, unchanged
    ├── raw/.gitkeep
    ├── processed/.gitkeep             # only tracked file in processed/
    └── processed/                     # generated, Git-ignored
        ├── manifest.json
        ├── validation_report.json
        ├── sessions.csv
        └── samples/
            ├── SIM-LATHE-001.jsonl
            └── SIM-ROUTER-001.jsonl
```

## 3. How the pipeline works

1. **Ingestion (`ingestion.py`)**: reads raw bytes, computes SHA-256 and size, parses the CSV header and all records as raw strings. Malformed rows are kept so validation can report them; nothing is dropped silently.
2. **Validation (`validation.py`)**: checks the 19 documented columns, field counts, missing values/tokens, strict numeric/integer/flag/timestamp types, duplicate rows and duplicate (`machine_id`, `timestamp`) pairs, machine identity, per-machine timestamp order, 1-second steps inside sessions, session contiguity, event ID format, event counts, fault types, fault flags, `condition_label` rules, and event-type consistency across overlaps. Issues are separated into **errors** and **warnings**.
3. **Processing (`processing.py`)**: runs only when there are zero errors. It splits rows by `machine_id`, groups contiguous rows by `(machine_id, session_id)`, converts fields to typed JSON-ready records, preserves all original labels and flags, and adds `source_line`, `timestamp_ns`, `session_key`, and `is_active` (`active_event_count > 0`).
4. **Storage (`storage.py`)**: writes per-machine `samples/<machine_id>.jsonl`, `sessions.csv`, `validation_report.json`, and `manifest.json` with SHA-256 checksums for generated files. Output is deterministic (no run timestamps). Any validation error stops the run before storage; warnings do not block and stay recorded in full.

Commands, validation code lists, and the complete processed format are in `docs/data_pipeline.md`.

## 4. Results on the real dataset

Command run:

```bash
python -m machine_intelligence run
```

Validation result: **valid, 0 errors, 323 warnings**.

| Metric | Result |
|---|---|
| Rows read / parsed | 24,000 / 24,000 |
| Columns | 19 |
| Machines | 2 |
| Unique (`machine_id`, `session_id`) pairs | 82 |
| Distinct events | 34 (lathe 19, router 15) |
| Active rows (`active_event_count > 0`) | 4,342 (18.091667%) |
| `is_anomaly = 1` vs active mismatch | 0 rows |
| Duplicate exact rows / duplicate machine timestamps | 0 / 0 |
| Required empty cells / missing-value tokens | 0 / 0 |
| Structural empty event fields | 19,658 each (`active_event_ids`, `active_fault_types`) |

Per machine:

| Machine | Type | Rows | Sessions | Active rows | Active % | Events |
|---|---|---:|---:|---:|---:|---:|
| `SIM-LATHE-001` | `hardinge_lathe` | 12,000 | 39 | 2,453 | 20.441667% | 19 |
| `SIM-ROUTER-001` | `shopsabre_router` | 12,000 | 43 | 1,889 | 15.741667% | 15 |
| **Total** | | **24,000** | **82** | **4,342** | **18.091667%** | **34** |

The 720 `normal_regime_change` rows remain non-active (`active_event_count = 0`, `is_anomaly = 0`). The `condition_label != normal` count is 5,062 (21.09%); the pipeline does not use it as the active definition.

Warnings (all preserved in `data/processed/validation_report.json` and summarized in `manifest.json`):

| Warning code | Count | Meaning |
|---|---:|---|
| `operating_load_above_one` | 319 | `operating_load > 1.0`; no valid range documented, so warning only. |
| `vibration_zero` | 4 | `vibration = 0`; no valid range documented, so warning only. |
| **Total** | **323** | No other warnings. |

Generated outputs (Git-ignored):

| File | Purpose |
|---|---|
| `data/processed/samples/SIM-LATHE-001.jsonl` | 12,000 typed lathe samples |
| `data/processed/samples/SIM-ROUTER-001.jsonl` | 12,000 typed router samples |
| `data/processed/sessions.csv` | 82 session rows keyed by (`machine_id`, `session_id`) |
| `data/processed/validation_report.json` | Full validation report with all 323 warnings |
| `data/processed/manifest.json` | Counts, active definition, source SHA-256, generated-file SHA-256/size |

## 5. Test results

Command:

```bash
python -m unittest discover -s tests -t . -v
```

Result: **38 tests passed; 0 failures; 0 errors** (Python 3.14.10, standard library only).

Coverage of required test cases:

| Requirement | Test coverage |
|---|---|
| Valid dataset loads successfully | Valid fixture; full real dataset loads and validates with 24,000 rows and 0 errors |
| Missing required columns detected | Column-removal test checks `missing_required_column` and blocks parsing |
| Invalid data types detected | Bad float, non-finite values, bad integer, bad binary flag, bad timestamp |
| Duplicate records detected | Exact duplicate row and duplicate (`machine_id`, `timestamp`) counts and errors |
| Timestamp problems detected | Bad format/date, decreasing timestamp, 2-second in-session step, boundary-without-gap warning |
| Session identity handled correctly | Same `session_id` on two machines kept separate; recurrence within one machine rejected; session key uses machine ID; sessions not merged across gaps |
| Event and active-state consistency checked | Count/ID/type mismatches, `is_anomaly` mismatch, label mismatch, fault flag mismatch, event ID format/prefix, unknown fault type, duplicate IDs, event-type conflict, type order, inferred overlap type, `normal_regime_change` not active |
| Original CSV remains unchanged | Raw SHA-256 equals the Phase 0 value before and after pipeline/test runs; size 4,775,415 bytes |
| Storage and reproducibility | Generated files, types, hashes, manifest counts, no outputs on invalid data, byte-identical reruns |

Full-dataset tests are skipped automatically if the Git-ignored raw CSV is not present, so the suite still runs in a clean clone.

## 6. Remaining data-quality warnings and open questions

Remaining warnings in the current data (not errors, not discarded):

- 319 rows have `operating_load > 1.0` (max 1.04074). No valid range is documented.
- 4 rows have `vibration = 0.0`; all are non-anomalies. No valid range is documented.

Open questions inherited from Phase 0 (not resolved by Phase 1, and not invented):

- Who generated the file? Generator code and confirmation of seed 42 are unavailable.
- What are the units and valid ranges of the five sensors?
- What are the exact definitions of the four fault types, an event, active, and `normal_regime_change`?
- What timezone applies to timestamps, and what causes the session gaps?
- How is `condition_label` chosen during the 30 overlapping rows? (Phase 0: 962 rows with two active events.)
- Will real ShopSabre IS408 / WinCNC data be provided and who approves its use?

Limitations that must stay visible in later phases:

- All data is simulated; half is a simulated lathe. Results cannot be presented as real ShopSabre IS408 performance.
- Four events appear only in overlap rows; their fault types are inferred from paired rows.
- `operating_load > 1.0` warnings and `vibration = 0` warnings will remain until valid ranges are confirmed.
- Processed float fields use Python binary floats; exact original decimal text remains in the immutable raw CSV.

## 7. Reproducibility and integrity checks

- Raw CSV SHA-256 before and after tests and pipeline: `d8d5c2eb897068d913ab956172308b685a3df4626f7fb0f2468b4afa4f50d65f` (unchanged).
- `manifest.json` contains no run timestamp; repeated runs on the same input produced identical manifest and processed file hashes (verified by test).
- All generated outputs are Git-ignored; `git status --ignored` shows `data/processed/` outputs as ignored and the raw CSV as ignored. No data files are added to Git.
- No machine, controller, network, or sensor connection exists in the code.

## 8. Phase 1 completion assessment

**Complete for the approved Phase 1 scope.** Ingestion, validation, processing, storage, tests, documentation, and the Phase 1 report are delivered. Validation warnings are preserved, not hidden. No Phase 2 work (machine learning, anomaly detection, dashboard) has started. Phase 1 can proceed to review; Phase 2 must wait for approval.
