# Data Dictionary

- Status date: 2026-12-29
- Dataset: `data/raw/event_simulated_seed42.csv`
- SHA-256: `d8d5c2eb897068d913ab956172308b685a3df4626f7fb0f2468b4afa4f50d65f`
- Scope: 24,000 rows, 19 columns, two simulated machines (12,000 rows each).
- Source type: **simulated data**, seed 42 (seed stated in filename and brief; generator code not present).

## How to read this dictionary

- **Confirmed** means the value, type, relationship, or behavior was checked directly in the file.
- **Unconfirmed** means the domain meaning or unit is not documented by the data or repository. Do not assume it.
- One row = one simulated sample for one simulated machine at one timestamp. Sampling inside each session is 1 Hz.

## Column definitions

| Column | Data type (observed) | Observed values / summary | Meaning | Units | Missing-value behavior | Confirmation status |
|---|---|---|---|---|---|---|
| `timestamp` | string, format `YYYY-MM-DD HH:MM:SS.nnnnnnnnn` | 24,000 unique; strictly increasing. Lathe: 2026-01-05 08:00:00.000000000 to 17:52:33.072186687. Router: 2026-01-12 08:00:00.000000000 to 18:11:28.121447003. | Sample timestamp inside a 1-Hz session. | Not applicable. Resolution is 1 ns in the text; steps inside sessions are exactly 1 s. | Never empty. | Format and ordering **confirmed**. Timezone and clock source **unknown**. |
| `machine_id` | categorical string | `SIM-LATHE-001`: 12,000; `SIM-ROUTER-001`: 12,000. | Identifier of the simulated machine. Not a real machine serial number. | Not applicable. | Never empty. | Values and mapping **confirmed**. Real-machine identity **not applicable** (simulated). |
| `machine_type` | categorical string | `hardinge_lathe` ↔ `SIM-LATHE-001`; `shopsabre_router` ↔ `SIM-ROUTER-001`. | Simulated equipment class label. | Not applicable. | Never empty. | One-to-one mapping **confirmed**. Physical model meaning **unconfirmed** (simulated). |
| `spindle_speed` | float (decimal string, up to 14 decimals) | Overall 224.567–18,087.074. Lathe 224.567–2,428.11; router 5,908.23–18,087.07. No zeros or negatives. | Spindle speed reading. | **Not documented** (RPM is not confirmed). | Never empty. | Numeric behavior **confirmed**. Units and measurement definition **unconfirmed**. |
| `vibration` | float (up to 18 decimals) | Overall 0–5.48252. Lathe 0–5.48252; router 0–4.79402. 4 exact zeros; 8 values below 0.05. | Vibration reading. | **Not documented**. | Never empty. | Numeric behavior **confirmed**. Units, valid range, and zero-value meaning **unconfirmed**. |
| `temperature` | float (up to 15 decimals) | Overall 17.392–68.1812. Lathe 17.392–56.7603; router 19.2115–68.1812. | Temperature reading. | **Not documented** (°C is not confirmed). | Never empty. | Numeric behavior **confirmed**. Units and location **unconfirmed**. |
| `current` | float (up to 16 decimals) | Overall 4.2129–15.1479. Lathe 4.2129–15.1479; router 4.7651–13.7803. | Current reading. | **Not documented**. | Never empty. | Numeric behavior **confirmed**. Units and circuit **unconfirmed**. |
| `operating_load` | float (up to 19 decimals) | Overall 0.000793–1.04074. Lathe 0.000793–1.03673; router 0.102496–1.04074. 319 rows (1.33%) exceed 1.0. | Operating load reading. | **Not documented**. | Never empty. | Numeric behavior **confirmed**. Units, valid range, and values above 1.0 **unconfirmed**. |
| `condition_label` | categorical string | `normal` 18,938; `increased_vibration` 1,268; `multi_sensor_fault` 1,201; `temperature_anomaly` 1,071; `increased_current` 802; `normal_regime_change` 720. | Single state label for the row. On single-event rows it equals the active fault type. On double-event rows it is one of the two active fault types. `normal_regime_change` is not an anomaly and not active. | Not applicable. | Never empty. | Values and relationships to active events **confirmed**. Definition of each label, especially `normal_regime_change`, **unconfirmed**. |
| `is_anomaly` | integer 0/1 | 1: 4,342 (18.091667%); 0: 19,658. | Binary active/anomaly indicator. Equals 1 if and only if `active_event_count > 0`. | Not applicable. | Never empty. | Equivalence with active events **confirmed**. Whether "anomaly" and "active" differ conceptually **unconfirmed**. |
| `session_id` | integer | Lathe: 0–38 (39 sessions); router: 0–42 (43 sessions). 82 unique (`machine_id`, `session_id`) pairs. | Index of a contiguous 1-Hz recording block within one machine. Restarts per machine, so it is **not globally unique**. | Not applicable. | Never empty. | Contiguity and gap alignment **confirmed**. Physical meaning (run, shift, job) **unconfirmed**. |
| `active_event_count` | integer 0/1/2 | 0: 19,658; 1: 3,380; 2: 962. | Number of events active on this row. Equals the number of IDs in `active_event_ids` and the number of types in `active_fault_types`. | Not applicable. | Never empty. | **Confirmed** on all 24,000 rows. |
| `active_event_ids` | pipe-separated string | Empty in 19,658 rows. Otherwise 1 or 2 IDs, e.g. `SIM-LATHE-001-EV001\|SIM-LATHE-001-EV002`. 34 distinct event IDs: lathe `EV001`–`EV019`, router `EV001`–`EV015`. 4 events appear only in pairs. | IDs of all events active on this row, ordered by event ID. | Not applicable. | Empty string exactly when `active_event_count = 0` (structural, not random missing). | Format, counts, and contiguous event spans **confirmed**. Real-world definition of an event **unconfirmed** (simulated episodes). |
| `active_fault_types` | pipe-separated string | Empty in 19,658 rows. Otherwise 1 or 2 of: `increased_vibration`, `temperature_anomaly`, `increased_current`, `multi_sensor_fault`. 11 distinct non-empty combinations. | Fault types of the active events, in the same order as `active_event_ids`. On single-event rows it equals `condition_label`. | Not applicable. | Empty string exactly when `active_event_count = 0` (structural). | Set and order **confirmed** on all rows. Fault-type definitions **unconfirmed**. |
| `fault_increased_vibration` | integer 0/1 | 1: 1,448; 0: 22,552. | Flag: `increased_vibration` is in `active_fault_types`. | Not applicable. | Never empty. | **Confirmed** on all 24,000 rows. |
| `fault_temperature_anomaly` | integer 0/1 | 1: 1,314; 0: 22,686. | Flag: `temperature_anomaly` is in `active_fault_types`. | Not applicable. | Never empty. | **Confirmed** on all 24,000 rows. |
| `fault_increased_current` | integer 0/1 | 1: 1,158; 0: 22,842. | Flag: `increased_current` is in `active_fault_types`. | Not applicable. | Never empty. | **Confirmed** on all 24,000 rows. |
| `fault_multi_sensor_fault` | integer 0/1 | 1: 1,384; 0: 22,616. | Flag: `multi_sensor_fault` is in `active_fault_types`. `multi_sensor_fault` is a distinct fault-type category, not computed from the other flags. | Not applicable. | Never empty. | **Confirmed** on all 24,000 rows. Definition of the category **unconfirmed**. |
| `data_source` | categorical string | `simulated` in all 24,000 rows. | Provenance marker: the row is simulated data. | Not applicable. | Never empty. | **Confirmed**. |

## Value counts for label and flag columns

`condition_label`:

| Value | Rows | Active? |
|---|---:|---|
| `normal` | 18,938 | No |
| `increased_vibration` | 1,268 | Yes |
| `multi_sensor_fault` | 1,201 | Yes |
| `temperature_anomaly` | 1,071 | Yes |
| `increased_current` | 802 | Yes |
| `normal_regime_change` | 720 | No |

`active_fault_types` on active rows (pipe-separated, stored order):

| Value | Rows |
|---|---:|
| `increased_vibration` | 1,070 |
| `temperature_anomaly` | 863 |
| `multi_sensor_fault` | 772 |
| `increased_current` | 675 |
| `multi_sensor_fault\|increased_current` | 261 |
| `increased_vibration\|increased_current` | 149 |
| `temperature_anomaly\|increased_vibration` | 128 |
| `temperature_anomaly\|multi_sensor_fault` | 126 |
| `multi_sensor_fault\|temperature_anomaly` | 124 |
| `increased_vibration\|multi_sensor_fault` | 101 |
| `temperature_anomaly\|increased_current` | 73 |

## Established relationships and rules

1. **Active rule**: `is_anomaly = 1` ⇔ `active_event_count > 0` ⇔ `active_event_ids` non-empty ⇔ `active_fault_types` non-empty ⇔ any `fault_*` flag = 1 ⇔ `condition_label` is one of the four fault labels. All agree on 24,000/24,000 rows.
2. **Active proportion**: 4,342 / 24,000 = 18.091667% (rounds to 18.1%).
3. **Events**: 34 events; 19 on the lathe, 15 on the router. Event IDs have the format `<machine_id>-EV<NNN>`. IDs are contiguous 1-second spans inside one session. 9 pairs overlap (962 rows).
4. **Event flags**: each `fault_<type>` flag equals membership of `<type>` in `active_fault_types` on every row.
5. **Single-event label**: on rows with one active event, `condition_label` equals that event's fault type.
6. **Double-event label**: on rows with two active events, `active_event_ids`, `active_fault_types`, and stored type order match. `condition_label` is one of the two types; the choice rule is not documented.
7. **Missing values**: only `active_event_ids` and `active_fault_types` are empty, and only on the 19,658 inactive rows. No other column has empty cells.
8. **`normal_regime_change`**: 720 rows (360 per machine), in 16 runs of 45 rows. All are non-anomalies with no active events or fault flags.

## Not yet defined (do not guess)

- Units and valid ranges for the five numeric sensor columns.
- Exact definitions of the four fault types and of `multi_sensor_fault`.
- Start/end rules for events and why 4 events always overlap another event.
- Definition and purpose of `normal_regime_change`.
- How `condition_label` is chosen during double-event overlaps.
- Timezone and clock source of `timestamp`.
- Meaning of "session" (job, shift, or simulated run).
- Generator code/version and independent confirmation of seed 42.
