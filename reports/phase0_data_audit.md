# Phase 0 — Data Audit

- Audit date: 2026-12-29
- Dataset: `data/raw/event_simulated_seed42.csv`
- File size: 4,775,415 bytes
- SHA-256: `d8d5c2eb897068d913ab956172308b685a3df4626f7fb0f2468b4afa4f50d65f`
- Result: **Audit complete for the provided file.** The data is **simulated**, not real ShopSabre or WinCNC telemetry.
- Preservation: The original CSV was read only. Its SHA-256 did not change. No record was modified or removed.

## 1. Dataset inventory

| Item | Finding |
|---|---|
| Path | `data/raw/event_simulated_seed42.csv` |
| Format | CSV (ASCII, UTF-8 without BOM), comma separator, CRLF line endings |
| Lines | 24,001 (1 header + 24,000 data rows), trailing newline |
| Fields per row | 19 on every row; no malformed rows; no quoted fields; no padding whitespace |
| Size | 4,775,415 bytes |
| Columns | 19 |
| Git status | Ignored by `.gitignore` (`data/raw/*`); not tracked in Git |
| Other datasets | None. `data/processed/` contains only `.gitkeep`. No other data in the working tree or Git history. |

## 2. Columns and sample records

| # | Column | Observed type | Summary |
|---:|---|---|---|
| 0 | `timestamp` | string, `YYYY-MM-DD HH:MM:SS.nnnnnnnnn` | 24,000 unique values; strictly increasing |
| 1 | `machine_id` | categorical string | `SIM-LATHE-001` (12,000), `SIM-ROUTER-001` (12,000) |
| 2 | `machine_type` | categorical string | `hardinge_lathe` (12,000), `shopsabre_router` (12,000) |
| 3 | `spindle_speed` | float | 224.567 to 18,087.074; no zeros or negatives |
| 4 | `vibration` | float | 0 to 5.48252; 4 exact zeros; no negatives |
| 5 | `temperature` | float | 17.392 to 68.1812; no negatives |
| 6 | `current` | float | 4.2129 to 15.1479; no negatives |
| 7 | `operating_load` | float | 0.000793 to 1.04074; 319 values above 1.0 |
| 8 | `condition_label` | categorical string | 6 values: `normal`, 4 fault labels, `normal_regime_change` |
| 9 | `is_anomaly` | integer 0/1 | 0: 19,658; 1: 4,342 |
| 10 | `session_id` | integer | `SIM-LATHE-001`: 0–38; `SIM-ROUTER-001`: 0–42 |
| 11 | `active_event_count` | integer 0/1/2 | 0: 19,658; 1: 3,380; 2: 962 |
| 12 | `active_event_ids` | pipe-separated string | Empty: 19,658; otherwise 1 or 2 event IDs |
| 13 | `active_fault_types` | pipe-separated string | Empty: 19,658; otherwise 1 or 2 fault types |
| 14 | `fault_increased_vibration` | integer 0/1 | 1: 1,448 |
| 15 | `fault_temperature_anomaly` | integer 0/1 | 1: 1,314 |
| 16 | `fault_increased_current` | integer 0/1 | 1: 1,158 |
| 17 | `fault_multi_sensor_fault` | integer 0/1 | 1: 1,384 |
| 18 | `data_source` | categorical string | `simulated` on all 24,000 rows |

Full definitions are in `docs/data_dictionary.md`.

Out-of-table placeholders in the sample rows have no braces in the CSV.

| CSV line | timestamp | machine_id | condition_label | is_anomaly | active_event_count | active_event_ids |
|---:|---|---|---|---:|---:|---|
| 2 | 2026-01-05 08:00:00.000000000 | SIM-LATHE-001 | normal | 0 | 0 | empty |
| 41 | 2026-01-05 08:00:39.000000000 | SIM-LATHE-001 | temperature_anomaly | 1 | 1 | SIM-LATHE-001-EV001 |
| 71 | 2026-01-05 08:01:09.000000000 | SIM-LATHE-001 | temperature_anomaly | 1 | 2 | SIM-LATHE-001-EV001\|SIM-LATHE-001-EV002 |
| 781 | 2026-01-05 08:37:04.599311529 | SIM-LATHE-001 | normal_regime_change | 0 | 0 | empty |
| 12002 | 2026-01-12 08:00:00.000000000 | SIM-ROUTER-001 | normal | 0 | 0 | empty |
| 13627 | 2026-01-12 09:25:14.443174986 | SIM-ROUTER-001 | increased_vibration | 1 | 1 | SIM-ROUTER-001-EV002 |

### What one row represents

One row is **one simulated sample for one simulated machine at one timestamp**. Evidence:

- Consecutive rows inside one session are exactly 1.000000000 s apart.
- Each row has one `machine_id`/`machine_type` and five numeric sensor fields plus label/annotation fields.
- The file has two contiguous blocks: rows 1–12,000 (data rows) for the simulated lathe, then rows 12,001–24,000 for the simulated router.
- The label, fault, and event columns are annotations attached to the sample. They are not raw controller values.

The data does not document whether the row is a raw sample or a generator output with labels added. No row is a real machine event.

## 3. Missing values and duplicates

| Check | Result |
|---|---|
| Empty cells in 17 columns | 0 |
| Empty cells in `active_event_ids` and `active_fault_types` | 19,658 rows each (81.908%) |
| Meaning of those empty cells | Structural: they occur exactly when `active_event_count = 0`. No other empty or missing token (`NA`, `NaN`, `null`, etc.) exists. |
| Exact duplicate rows | 0 |
| Duplicate timestamps | 0 |
| Duplicate (`timestamp`, `machine_id`) pairs | 0 |
| Duplicate rows ignoring timestamp | 0 |
| Duplicate five-sensor tuples | 0 |

## 4. Invalid values and unusual records

All structural checks passed: 19 fields on every row; all timestamps parse; all numeric fields are finite numbers; no negative values; all flags are 0/1; all categorical values come from a small known set.

| Check | Result |
|---|---|
| `active_event_count` vs number of IDs | Match on all 24,000 rows |
| `active_event_count` vs number of fault types | Match on all 24,000 rows |
| Fault flag set vs `active_fault_types` | Match on all 24,000 rows |
| Empty event IDs vs empty fault types | Match on all 24,000 rows |
| Event ID machine prefix vs `machine_id` | Match on all 4,342 active rows |
| `condition_label` vs fault type on single-event rows | Match on all 3,380 single-event rows |

Per-machine sensor ranges:

| Sensor | `SIM-LATHE-001` (n=12,000) | `SIM-ROUTER-001` (n=12,000) |
|---|---|---|
| `spindle_speed` | 224.567 – 2,428.11 | 5,908.23 – 18,087.07 |
| `vibration` | 0 – 5.48252 | 0 – 4.79402 |
| `temperature` | 17.392 – 56.7603 | 19.2115 – 68.1812 |
| `current` | 4.2129 – 15.1479 | 4.7651 – 13.7803 |
| `operating_load` | 0.000793 – 1.03673 | 0.102496 – 1.04074 |

Unusual records. These are flags for review, **not proven errors**, because no valid limits are documented:

| Item | Count | Detail |
|---|---:|---|
| `vibration = 0` | 4 | Lines 6403, 6443, 9317 (lathe), 16979 (router). All have `is_anomaly = 0`. Lines 6403 and 6443 are both at `12:59` on the lathe. |
| `vibration < 0.05` | 8 | Includes the 4 zeros; all are non-anomalies. Minimum positive value is 0.00398. |
| `operating_load > 1.0` | 319 (1.33%) | Max 1.04074. 110 lathe rows (48 normal, 9 regime change, 53 temperature anomaly) and 209 router rows (181 normal, 7 increased vibration, 21 regime change). No documented 0–1 limit exists. |
| Statistical IQR outliers | Lathe: vibration 451 (3.76%), temperature 87 (0.72%), current 45 (0.38%). Router: vibration 71 (0.59%), temperature 138 (1.15%), current 55 (0.46%). | Computed per machine over the full block. These likely reflect anomaly episodes; they are not invalid values. No IQR outliers in `spindle_speed` or `operating_load`. |
| `condition_label = normal_regime_change` | 720 (3.0%) | 16 runs of exactly 45 rows (8 runs per machine). All have `is_anomaly = 0`, `active_event_count = 0`, and no fault flags. |

## 5. Timestamp analysis

- Format: `YYYY-MM-DD HH:MM:SS.nnnnnnnnn` (9 fractional digits) on all 24,000 rows. No timezone or UTC offset is stored.
- All 24,000 timestamps are unique and strictly increasing in file order.
- Each machine block is sorted by time. Sampling inside every session is exactly 1 Hz (delta = 1.000000000 s). Every non-1s step is at a session boundary.

| Property | `SIM-LATHE-001` | `SIM-ROUTER-001` |
|---|---|---|
| Rows | 12,000 | 12,000 |
| Sessions (`session_id`) | 39 (0–38) | 43 (0–42) |
| Rows per session | min 182, median 313, max 420 | min 13, median 291, max 414 |
| First timestamp | 2026-01-05 08:00:00.000000000 | 2026-01-12 08:00:00.000000000 |
| Last timestamp | 2026-01-05 17:52:33.072186687 | 2026-01-12 18:11:28.121447003 |
| Wall-clock span | 35,553.072 s (9.876 h) | 36,688.121 s (10.191 h) |
| Within-session 1s steps | 11,961 (11,961 s = 3h 19m 21s) | 11,957 (11,957 s = 3h 19m 17s) |
| Session gaps | 38 gaps: 340.681–900.201 s; median 620.531 s; sum 23,592.072 s | 42 gaps: 311.284–900.651 s; median 560.959 s; sum 24,731.121 s |
| Gap location | All and only at session boundaries | All and only at session boundaries |

- Between the two machine blocks: 569,246.928 s (6.5885 days), from the last lathe row to the first router row.
- Global span: 2026-01-05 08:00:00.000000000 to 2026-01-12 18:11:28.121447003 = 641,488.121 s (7.4246 days).
- Recorded time is 1 Hz only inside sessions. Gaps of about 5.2–15.0 minutes occur between sessions. The data has no rows inside those gaps, so gaps are not missing-value rows. The cause of the gaps (idle, job change, logging pause) is not documented.
- `session_id` is not globally unique: both machines use IDs 0–38. There are 82 unique (`machine_id`, `session_id`) pairs.

## 6. States, labels, and active classification

`condition_label` counts:

| Label | Rows | Percent |
|---|---:|---:|
| normal | 18,938 | 78.908% |
| increased_vibration | 1,268 | 5.283% |
| multi_sensor_fault | 1,201 | 5.004% |
| temperature_anomaly | 1,071 | 4.463% |
| increased_current | 802 | 3.342% |
| normal_regime_change | 720 | 3.000% |

Candidate active rules:

| Candidate rule | Rows | Percent | Mismatches vs `is_anomaly = 1` |
|---|---:|---:|---:|
| `is_anomaly = 1` | 4,342 | 18.091667% | 0 |
| `active_event_count > 0` | 4,342 | 18.091667% | 0 |
| `active_event_ids` non-empty | 4,342 | 18.091667% | 0 |
| `active_fault_types` non-empty | 4,342 | 18.091667% | 0 |
| `condition_label` in the 4 fault labels | 4,342 | 18.091667% | 0 |
| Any `fault_*` flag = 1 | 4,342 | 18.091667% | 0 |
| `condition_label != normal` | 5,062 | 21.091667% | 720 |

**Exact rule supported by the data:** a row is active when `active_event_count > 0`, which is identical to `is_anomaly = 1` on all 24,000 rows. It is also identical to non-empty event IDs, non-empty active fault types, having a fault label, and having any fault flag. Do **not** use `condition_label != normal`: the 720 `normal_regime_change` rows are non-anomalies and not active.

Active proportion:

- Overall: 4,342 / 24,000 = **18.091667%** (rounds to 18.1% at one decimal place).
- `SIM-LATHE-001`: 2,453 / 12,000 = 20.441667%.
- `SIM-ROUTER-001`: 1,889 / 12,000 = 15.741667%.
- Rows with 1 active event: 3,380 (14.083%). Rows with 2 active events: 962 (4.008%).

`normal_regime_change` details: 360 rows per machine, 8 contiguous runs of 45 rows per machine. The label marks a different sensor level from `normal` (for example, lathe mean spindle speed 1,613 vs 1,202), but its definition and purpose are not documented.

## 7. Event analysis

Events are represented by `active_event_ids`, with supporting fields `active_event_count`, `active_fault_types`, the four `fault_*` flags, and `condition_label`.

- **34 distinct events exist**: 19 on `SIM-LATHE-001` (`EV001`–`EV019`) and 15 on `SIM-ROUTER-001` (`EV001`–`EV015`). Event numbering restarts per machine. Full IDs are unique.
- 4,342 active rows contain 3,380 single-event rows and 962 double-event rows, giving 5,304 event-row pairs. The sum of all event lengths is 5,304.
- Event length in rows: min 80, median 141.5, mean 156.0, max 237. Every event is contiguous, lasts 1 s per row (wall duration = rows − 1 seconds, 79–236 s), stays inside one session, and never crosses a timestamp gap.

Event types by machine (derived as explained below):

| Fault type | Lathe events | Router events | Total |
|---|---:|---:|---:|
| increased_vibration | 5 | 4 | 9 |
| temperature_anomaly | 5 | 4 | 9 |
| increased_current | 5 | 3 | 8 |
| multi_sensor_fault | 4 | 4 | 8 |
| **Total** | **19** | **15** | **34** |

How the event fields relate:

- Each `active_event_ids` row lists 1 or 2 IDs in the same order as `active_fault_types`. `active_fault_types` is the union of the active events' types in that order (962/962 double rows match this rule).
- 30 events have rows where they are the only active event. Their type is read directly from `active_fault_types` and matches `condition_label` on those rows.
- 4 events never appear alone: `SIM-LATHE-001-EV007` (temperature_anomaly), `SIM-LATHE-001-EV009` (multi_sensor_fault), `SIM-ROUTER-001-EV001` (increased_current), and `SIM-ROUTER-001-EV008` (increased_current). Their types are inferred from the other active event and the row's two-type union. No conflicting evidence exists.
- On single-event rows, `condition_label` equals the event's fault type. On double-event rows, `condition_label` is one of the two active fault types (never a combined label); the rule that selects which one is not documented.
- `multi_sensor_fault` is a distinct fault-type category in this dataset. It is not calculated from the other three flags.

Overlapping events: 9 event pairs overlap, covering 962 rows (57–149 rows per pair). `SIM-LATHE-001` has 5 overlapping pairs and `SIM-ROUTER-001` has 4. 25 of 82 machine-sessions contain events: 14/39 lathe sessions and 11/43 router sessions. By session, 16 sessions contain 1 event and 9 sessions contain 2 events.

| Overlap pair | Shared rows |
|---|---:|
| SIM-LATHE-001-EV001 + EV002 | 73 |
| SIM-LATHE-001-EV006 + EV007 | 124 |
| SIM-LATHE-001-EV009 + EV010 | 101 |
| SIM-LATHE-001-EV013 + EV014 | 128 |
| SIM-LATHE-001-EV015 + EV016 | 121 |
| SIM-ROUTER-001-EV001 + EV002 | 149 |
| SIM-ROUTER-001-EV003 + EV004 | 57 |
| SIM-ROUTER-001-EV006 + EV007 | 69 |
| SIM-ROUTER-001-EV008 + EV009 | 140 |
| **Total** | **962** |

## 8. Verification of preliminary statistics

| Reported figure | Verified value | Status |
|---|---|---|
| 24,000 dataset rows | 24,000 data rows (24,001 lines including header) | **Verified** |
| 34 events | 34 distinct event IDs (19 lathe + 15 router) | **Verified** |
| 18.1% active proportion | 4,342 / 24,000 = 18.091667% | **Verified** (matches after rounding to one decimal place) |

The active count depends on the definition. Using `condition_label != normal` gives 21.09% and is not consistent with the reported figure. Using the event-based definition (`active_event_count > 0`, equal to `is_anomaly = 1`) gives the reported 18.1%.

## 9. Data-quality findings

| ID | Finding | Impact |
|---|---|---|
| DQ-01 | All data is simulated: filename, `data_source = simulated`, and `SIM-*` machine IDs. It is not real Team 254 ShopSabre IS408 or WinCNC telemetry. | Results cannot describe real machine behavior. |
| DQ-02 | 50% is a simulated lathe (`hardinge_lathe`), 50% is a simulated router (`shopsabre_router`). | Always separate by machine. Do not treat all rows as ShopSabre data. |
| DQ-03 | Units, valid ranges, and physical definitions of all five sensors are not documented. | `operating_load > 1.0` (319 rows) and `vibration = 0` (4 rows) cannot be judged as valid or invalid yet. |
| DQ-04 | `normal_regime_change` (720 rows) is non-normal but not an anomaly or active event. | Use `is_anomaly = 1` or `active_event_count > 0`. `condition_label != normal` overcounts active rows (21.09%). |
| DQ-05 | Label and event columns are annotation columns. | Using them as input features would leak the target. Use only the five sensor fields as inputs in later phases. |
| DQ-06 | Sampling is not continuous. 1-Hz sessions are separated by 80 within-machine gaps (311–901 s), and the two machines are 6.59 days apart. | Do not assume a continuous time series or compute time deltas across gaps. Timezone is unknown. |
| DQ-07 | 9 overlapping event pairs (962 rows). 4 events appear only during overlaps. During overlaps, `condition_label` picks one of the two fault types by an undocumented rule. | Use `active_event_count`, `active_event_ids`, and `active_fault_types` for exact event state. |
| DQ-08 | `session_id` (0–42) and event numbers restart per machine. | Key sessions by (`machine_id`, `session_id`). Use full event IDs. |
| DQ-09 | Generator code and metadata are absent. Seed 42 comes only from the filename and brief. | The seed and generation method cannot be independently reproduced from the repository. |
| DQ-10 | The CSV is Git-ignored (`data/raw/*`). | Keep it out of Git. The original checksum must be preserved. |

## 10. Remaining questions and Phase 1 suitability

Unresolved questions:

1. Who generated this file, with what script and version? Can the generator be added to the repository to confirm seed 42?
2. What are the units and valid ranges for `spindle_speed`, `vibration`, `temperature`, `current`, and `operating_load`?
3. What are the exact definitions of the four fault types, an "event", "active", and `normal_regime_change`?
4. What timezone and clock source apply to `timestamp`, and what causes the gaps between sessions?
5. During overlapping events, how is the single `condition_label` chosen?
6. How should `operating_load > 1.0` and `vibration = 0` be interpreted?
7. Will real ShopSabre IS408 / WinCNC data be added later, and who approves its use?

Suitability for Phase 1:

- **Suitable for simulation-only Phase 1 work**: data profiling, validation rules, a processing pipeline, an exploratory analysis of the simulated states, anomaly-detection method tests, and dashboard prototypes. The data is clean, internally consistent, and has verified event labels.
- **Not suitable as evidence about the real ShopSabre IS408 or WinCNC**: all rows are synthetic, half are a simulated lathe, and provenance and field definitions are not documented. Any result must be labelled as simulated-data results.
