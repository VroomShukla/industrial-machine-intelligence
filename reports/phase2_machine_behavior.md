# Phase 2 — Machine Behavior Analysis

- Report date: 2026-12-29
- Status: **Phase 2 implementation complete for the stated scope.** Phase 3 has not started.
- Dataset: `data/raw/event_simulated_seed42.csv`
- Raw file SHA-256 (unchanged): `d8d5c2eb897068d913ab956172308b685a3df4626f7fb0f2468b4afa4f50d65f`
- Data status: **simulated data**, not real ShopSabre, WinCNC, or Hardinge telemetry.
- Analysis inputs: Phase 1 processed outputs in `data/processed/` (verified by checksum before use).

**Main result:** All statements below describe this synthetic dataset only. The analysis found seven evidence-supported findings. The strongest are: active time occurs only in 25 of 82 sessions (30.5%); event labels correspond to distinct sensor profiles; overlapping events cover 22.2% of active rows; `normal_regime_change` is a separate non-active state; and most sensor variation (except vibration) is between sessions rather than within sessions.

## 1. Scope and rules followed

Implemented:

- A Phase 2 analysis module that reuses the Phase 1 processed outputs and adds no second data-processing pipeline.
- Session analysis for all 82 sessions, event analysis for all 34 events, sensor-state comparisons, separate analysis of `normal_regime_change`, analysis of the 319 `operating_load > 1.0` rows and 4 zero-vibration rows, and a lathe-vs-router comparison.
- Automated tests for the analysis calculations and outputs.
- Six SVG figures in `reports/figures/` and numeric outputs in the Git-ignored `data/analysis/`.
- This report.

Not done (out of scope): machine learning, predictive maintenance, anomaly-detection models, dashboards, live machine connection, sensor installation, controller changes, Phase 3 work, changes to the raw CSV or Phase 1 results.

Rules kept in code:

- Original CSV is never modified. Phase 2 reads only processed files and verifies their SHA-256 checksums against `manifest.json`. It also checks that `sessions.csv` matches the session blocks in the per-machine JSONL files.
- The simulated lathe (`SIM-LATHE-001`) and simulated router (`SIM-ROUTER-001`) are always analyzed separately.
- Sessions are identified by `(machine_id, session_id)` (`session_key`); no calculation joins samples across timestamp gaps.
- Active means `active_event_count > 0`. `normal_regime_change` is not active and not an anomaly.
- Event labels are treated as annotations, not confirmed physical faults.
- No sensor units, valid ranges, or machine behavior are invented.
- Unusual values are never removed.

## 2. Methods

### 2.1 Data flow and integrity

```
data/processed/samples/<machine_id>.jsonl ─┐
data/processed/sessions.csv ───────────────┼──► machine_intelligence.analysis
data/processed/manifest.json ──────────────┘       ├─► data/analysis/phase2_summary.json + 7 CSV tables
                                                   └─► reports/figures/fig1..fig6.svg
```

`load_processed()` checks every SHA-256 listed in the processed manifest, reloads the two per-machine JSONL files, verifies `is_active == (active_event_count > 0)`, verifies that session blocks in the JSONL match `sessions.csv` (row count, active count, start/end timestamps, source lines), and checks the 1 Hz continuity of every session. It stops with an error if anything does not match.

Dataset inputs to the analysis: 24,000 rows (12,000 per machine), 82 sessions, 34 events, 4,342 active rows (18.09%), 19,658 inactive rows, 0 validation errors, 323 validation warnings preserved from Phase 1.

### 2.2 Definitions

| Term | Definition used |
|---|---|
| Active row | `active_event_count > 0` (identical to processed `is_active` and to this dataset's `is_anomaly = 1`). |
| Inactive row | `active_event_count = 0`; includes `normal` and `normal_regime_change` labels. |
| Normal baseline | Rows with `condition_label = normal` on the same machine (inactive, no active event). |
| Session duration | Last sample timestamp minus first sample timestamp = `sample_count − 1` seconds, because in-session sampling is exactly 1 Hz. |
| Session gap | Start of a session minus end of the previous session of the same machine. Gaps are measured only, never filled or merged. |
| Event duration | Last event sample minus first event sample = `event_sample_count − 1` seconds. Each event is verified to be a contiguous 1 Hz span inside one session. |
| Event type | The fault type listed for that event in `active_fault_types` on single-event rows; for the four always-overlapped events, inferred from paired rows (Phase 1 rule). |
| Overlap row | A row with `active_event_count = 2`; two events are active together. |
| Quantiles | Linear interpolation between order statistics at index `(n − 1) · p` (R type 7 / NumPy default). `IQR = p75 − p25`. |
| SD | Sample standard deviation (`n − 1` denominator). |
| Standardized mean difference | `(group mean − baseline mean) / baseline SD`, calculated within one machine. |
| Variance decomposition (η²) | Between-session sum of squares divided by total sum of squares, one-way with sessions as groups, all rows included. |
| Lag-1 autocorrelation | Pearson correlation between adjacent 1 Hz samples inside normal-only runs within a session. |

No p-values or hypothesis tests are used. All summaries are descriptive, and event rows are not a randomized treatment, so the comparisons are associations, not causal effects.

### 2.3 Software and reproducibility

- Python standard library only (tested with Python 3.14.10). No third-party runtime dependencies.
- Figures are generated directly as SVG (no plotting library).
- Deterministic outputs: repeated `analyze` runs on the same processed input produce byte-identical JSON, CSV, and SVG files (checked by a test).

## 3. Operating behavior

### 3.1 Sensor distributions (all rows, both machines kept separate)

Each machine has 12,000 samples. All unusual values are included.

| Machine | Sensor | Mean | SD | Min | P25 | Median | P75 | Max |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Lathe | `spindle_speed` | 1230.76 | 584.21 | 224.57 | 747.79 | 1184.59 | 1686.42 | 2428.11 |
| Lathe | `vibration` | 1.612 | 0.668 | 0.000 | 1.201 | 1.544 | 1.905 | 5.483 |
| Lathe | `temperature` | 35.77 | 6.92 | 17.39 | 31.14 | 35.47 | 40.39 | 56.76 |
| Lathe | `current` | 8.83 | 1.87 | 4.21 | 7.48 | 8.75 | 10.18 | 15.15 |
| Lathe | `operating_load` | 0.5982 | 0.2132 | 0.0008 | 0.4436 | 0.6076 | 0.7660 | 1.0367 |
| Router | `spindle_speed` | 12145.96 | 3464.07 | 5908.23 | 9588.76 | 12285.31 | 14661.85 | 18087.07 |
| Router | `vibration` | 2.221 | 0.673 | 0.000 | 1.751 | 2.209 | 2.672 | 4.794 |
| Router | `temperature` | 37.55 | 7.27 | 19.21 | 32.61 | 37.24 | 42.11 | 68.18 |
| Router | `current` | 8.63 | 1.53 | 4.77 | 7.54 | 8.60 | 9.57 | 13.78 |
| Router | `operating_load` | 0.5950 | 0.2143 | 0.1025 | 0.4246 | 0.5695 | 0.7659 | 1.0407 |

Observed shape: `vibration`, `temperature`, and `current` have single-peaked, roughly bell-shaped distributions. `spindle_speed` is broad and multi-peaked (both machines have edge spikes at their minimum and maximum bins). `operating_load` is broad and flatter. Full percentile tables (p05, p25, p75, p95, IQR) are in `data/analysis/sensor_summary.csv`; 30-bin histograms are in `reports/figures/fig1_sensor_distributions.svg`.

**Units are not documented.** These are stored decimal values. Means, medians, and ranges are not physical measurements and are not comparable between machines.

![Figure 1. Sensor distributions by simulated machine](figures/fig1_sensor_distributions.svg)

### 3.2 Variation over time

Two descriptive measures show how values move over time:

| Sensor | Lathe lag-1 r (normal rows) | Router lag-1 r (normal rows) | Lathe η² between sessions | Router η² between sessions |
|---|---:|---:|---:|---:|
| `spindle_speed` | 0.997 | 0.998 | 0.890 | 0.913 |
| `vibration` | 0.652 | 0.670 | 0.516 | 0.565 |
| `temperature` | 0.998 | 0.997 | 0.859 | 0.764 |
| `current` | 0.973 | 0.954 | 0.797 | 0.797 |
| `operating_load` | 0.993 | 0.993 | 0.869 | 0.880 |

- Adjacent normal samples are very strongly correlated for spindle speed, temperature, current, and operating load (r ≥ 0.95), so these signals move smoothly at 1 Hz. Vibration is less smooth (r ≈ 0.65–0.67).
- Most of the total variance in four of the five sensors lies between sessions (η² 0.76–0.91). Vibration is the exception (η² 0.52 lathe, 0.57 router), with a larger within-session share. In other words, the session is the main unit of operating level.
- Hundreds of normal-only adjacent pairs were used: 9,126 on the lathe and 9,689 on the router.

### 3.3 Relationships between sensors (normal rows only)

Pearson correlation on normal rows (`condition_label = normal`), lathe / router:

| Pair | Lathe | Router |
|---|---:|---:|
| `current` – `operating_load` | +0.87 | +0.76 |
| `temperature` – `current` | +0.76 | +0.66 |
| `spindle_speed` – `vibration` | +0.66 | +0.66 |
| `current` – `spindle_speed` | +0.48 | +0.60 |
| `temperature` – `operating_load` | +0.59 | +0.60 |
| `spindle_speed` – `temperature` | +0.58 | +0.44 |
| `vibration` – `temperature` | +0.54 | +0.40 |
| `vibration` – `current` | +0.51 | +0.57 |
| `vibration` – `operating_load` | +0.25 | +0.29 |
| `spindle_speed` – `operating_load` | +0.05 | +0.07 |

Observed facts: `current` and `operating_load` move together most strongly on both machines; `spindle_speed` and `operating_load` are almost uncorrelated. All other pairs are positive. The full matrices for all rows and normal rows are in `phase2_summary.json` under `machines.<id>.correlations`. Possible explanation: the simulator may drive several sensor readings from shared latent operating levels. This is not verified.

## 4. Session analysis

All 82 sessions were analyzed one by one. The per-session table with duration, sample count, active sample count, active percentage, event count, event IDs, and gap before each session is in `data/analysis/sessions_analysis.csv`; per-session sensor summaries are in `data/analysis/session_sensor_summary.csv`.

### 4.1 Per-machine session summary

| Metric | Lathe (`SIM-LATHE-001`) | Router (`SIM-ROUTER-001`) |
|---|---:|---:|
| Sessions | 39 | 43 |
| Samples per session: min / median / max | 182 / 313 / 420 | 13 / 291 / 414 |
| Session duration (s): min / median / max | 181 / 312 / 419 | 12 / 290 / 413 |
| Active rows in all sessions | 2,453 (20.44%) | 1,889 (15.74%) |
| Sessions with ≥1 event | 14 (35.90%) | 11 (25.58%) |
| Sessions with 0 / 1 / 2 events | 25 / 9 / 5 | 32 / 7 / 4 |
| Active % in sessions with events: min / median / max | 25.9 / 60.9 / 87.1 | 33.3 / 71.8 / 84.1 |
| Gaps between sessions: count | 38 | 42 |
| Gap (s): min / median / max | 340.7 / 620.5 / 900.2 | 311.3 / 561.0 / 900.7 |
| Total time in gaps (s) | 23,592.1 | 24,731.1 |
| Wall-clock span, first start to last end (s) | 35,553.1 | 36,688.1 |
| Session IDs with events | 0, 3, 5, 6, 8, 10, 15, 16, 18, 21, 24, 25, 30, 31 | 6, 15, 17, 20, 21, 25, 26, 28, 29, 35, 36 |

### 4.2 Differences between sessions

- **Bimodal active share.** The 57 sessions without events have 0 active samples. The 25 sessions with events have 25.9–87.1% active samples (median 60.9% lathe, 71.8% router). Active time is therefore concentrated in a minority of sessions.
- **Session length.** Typical sessions last about 5 minutes. The shortest session is router session 42 with 13 samples (12 s, 0 active). The longest are about 7 minutes (419 s lathe, 413 s router).
- **Gaps are respected.** Gaps between consecutive sessions of the same machine are 311–901 s. No rows exist in the gaps, and no analysis joins samples across them. Session duration is measured only from first to last sample of the same `(machine_id, session_id)`.
- **Operating level differs by session.** Session-level sensor medians span most of each machine's overall range: lathe `spindle_speed` session medians 354.7–2394.5; router 6021.1–17972.2. Lathe `operating_load` session medians 0.073–0.982; router 0.216–0.962. This matches the high between-session variance share in Section 3.2.

![Figure 2. Session sizes and active samples by simulated machine](figures/fig2_session_overview.svg)

## 5. Event analysis

All 34 distinct events were analyzed. The full table with timestamps, offsets, overlap counts, and event-period sensor means is in `data/analysis/events_analysis.csv`.

### 5.1 Event counts, durations, and types

- 34 events: 19 on the lathe (`EV001`–`EV019`) and 15 on the router (`EV001`–`EV015`).
- Sample count per event: 80–237 (median 141.5; mean 156.0). Duration: 79–236 s (median 140.5 s).
- Every event is contiguous at 1 Hz and stays inside one session. No event crosses a gap.
- 25 of 82 sessions (30.5%) contain events: 16 sessions have one event, 9 have two.
- Sum of event samples: 5,304; distinct active rows: 4,342. The difference is 962 rows where two events are active together (Section 5.2).

| Fault type | Lathe events | Router events | Total events |
|---|---:|---:|---:|
| `increased_vibration` | 5 | 4 | 9 |
| `temperature_anomaly` | 5 | 4 | 9 |
| `increased_current` | 5 | 3 | 8 |
| `multi_sensor_fault` | 4 | 4 | 8 |
| **Total** | **19** | **15** | **34** |

### 5.2 Overlapping events and their effect on counts

Nine event pairs overlap (rows with `active_event_count = 2`), covering 962 rows:

| Overlap pair | Fault types (in ID order) | Session | Shared rows |
|---|---|---:|---:|
| `SIM-LATHE-001-EV001` + `EV002` | temperature_anomaly + increased_current | 0 | 73 |
| `SIM-LATHE-001-EV006` + `EV007` | multi_sensor_fault + temperature_anomaly | 8 | 124 |
| `SIM-LATHE-001-EV009` + `EV010` | multi_sensor_fault + increased_vibration | 15 | 101 |
| `SIM-LATHE-001-EV013` + `EV014` | increased_vibration + temperature_anomaly | 21 | 128 |
| `SIM-LATHE-001-EV015` + `EV016` | multi_sensor_fault + increased_current | 24 | 121 |
| `SIM-ROUTER-001-EV001` + `EV002` | increased_current + increased_vibration | 6 | 149 |
| `SIM-ROUTER-001-EV003` + `EV004` | temperature_anomaly + multi_sensor_fault | 15 | 57 |
| `SIM-ROUTER-001-EV006` + `EV007` | temperature_anomaly + multi_sensor_fault | 20 | 69 |
| `SIM-ROUTER-001-EV008` + `EV009` | increased_current + multi_sensor_fault | 21 | 140 |

Effects on counts:

- **Active time:** 4,342 distinct active rows. Counting each event separately gives 5,304 event-samples, 962 more than the distinct active rows (22.16% of active rows are double-event rows). Lathe: 547/2,453 = 22.30%. Router: 415/1,889 = 21.97%.
- **Durations:** summing event durations overstates active time by the same 962 s, because every overlap row is counted twice.
- **Labels:** during overlap rows `condition_label` names only one of the two fault types. Row-level label counts therefore understate the other active type. Event counts in this report use distinct event IDs and `active_event_ids`, not row-level label counts.
- **Always-overlapped events:** four events never occur alone: `SIM-LATHE-001-EV007` (`temperature_anomaly`), `SIM-LATHE-001-EV009` (`multi_sensor_fault`), `SIM-ROUTER-001-EV001` (`increased_current`), `SIM-ROUTER-001-EV008` (`increased_current`). Their types are inferred from the paired rows and the stored two-type union, as in Phase 1.

### 5.3 All 34 events

Offsets are seconds from the start of the event's own session. Duration is `sample_count − 1` seconds. Overlap is the number of event samples where a second event is also active.

| Event ID | Fault type | Session | Samples | Duration (s) | Overlap samples | Start offset (s) |
|---|---|---:|---:|---:|---:|---:|
| `SIM-LATHE-001-EV001` | temperature_anomaly | 0 | 103 | 102 | 73 | 39 |
| `SIM-LATHE-001-EV002` | increased_current | 0 | 204 | 203 | 73 | 69 |
| `SIM-LATHE-001-EV003` | multi_sensor_fault | 3 | 229 | 228 | 0 | 23 |
| `SIM-LATHE-001-EV004` | increased_vibration | 5 | 103 | 102 | 0 | 159 |
| `SIM-LATHE-001-EV005` | increased_vibration | 6 | 96 | 95 | 0 | 138 |
| `SIM-LATHE-001-EV006` | multi_sensor_fault | 8 | 220 | 219 | 124 | 25 |
| `SIM-LATHE-001-EV007` | temperature_anomaly | 8 | 124 | 123 | 124 | 67 |
| `SIM-LATHE-001-EV008` | increased_current | 10 | 131 | 130 | 0 | 122 |
| `SIM-LATHE-001-EV009` | multi_sensor_fault | 15 | 101 | 100 | 101 | 164 |
| `SIM-LATHE-001-EV010` | increased_vibration | 15 | 232 | 231 | 101 | 57 |
| `SIM-LATHE-001-EV011` | increased_current | 16 | 98 | 97 | 0 | 61 |
| `SIM-LATHE-001-EV012` | temperature_anomaly | 18 | 133 | 132 | 0 | 39 |
| `SIM-LATHE-001-EV013` | increased_vibration | 21 | 142 | 141 | 128 | 154 |
| `SIM-LATHE-001-EV014` | temperature_anomaly | 21 | 208 | 207 | 128 | 74 |
| `SIM-LATHE-001-EV015` | multi_sensor_fault | 24 | 193 | 192 | 121 | 145 |
| `SIM-LATHE-001-EV016` | increased_current | 24 | 136 | 135 | 121 | 217 |
| `SIM-LATHE-001-EV017` | temperature_anomaly | 25 | 209 | 208 | 0 | 10 |
| `SIM-LATHE-001-EV018` | increased_vibration | 30 | 179 | 178 | 0 | 13 |
| `SIM-LATHE-001-EV019` | increased_current | 31 | 159 | 158 | 0 | 28 |
| `SIM-ROUTER-001-EV001` | increased_current | 6 | 149 | 148 | 149 | 91 |
| `SIM-ROUTER-001-EV002` | increased_vibration | 6 | 206 | 205 | 149 | 60 |
| `SIM-ROUTER-001-EV003` | temperature_anomaly | 15 | 122 | 121 | 57 | 19 |
| `SIM-ROUTER-001-EV004` | multi_sensor_fault | 15 | 80 | 79 | 57 | 84 |
| `SIM-ROUTER-001-EV005` | increased_vibration | 17 | 237 | 236 | 0 | 40 |
| `SIM-ROUTER-001-EV006` | temperature_anomaly | 20 | 120 | 119 | 69 | 29 |
| `SIM-ROUTER-001-EV007` | multi_sensor_fault | 20 | 230 | 229 | 69 | 80 |
| `SIM-ROUTER-001-EV008` | increased_current | 21 | 140 | 139 | 140 | 86 |
| `SIM-ROUTER-001-EV009` | multi_sensor_fault | 21 | 195 | 194 | 140 | 35 |
| `SIM-ROUTER-001-EV010` | increased_current | 25 | 141 | 140 | 0 | 22 |
| `SIM-ROUTER-001-EV011` | increased_vibration | 26 | 99 | 98 | 0 | 53 |
| `SIM-ROUTER-001-EV012` | temperature_anomaly | 28 | 173 | 172 | 0 | 81 |
| `SIM-ROUTER-001-EV013` | multi_sensor_fault | 29 | 136 | 135 | 0 | 18 |
| `SIM-ROUTER-001-EV014` | increased_vibration | 35 | 154 | 153 | 0 | 18 |
| `SIM-ROUTER-001-EV015` | temperature_anomaly | 36 | 122 | 121 | 0 | 151 |

![Figure 3. Event spans, durations, and overlaps within sessions](figures/fig3_event_timeline.svg)

### 5.4 Sensor values during event periods vs non-event periods

**Single-event rows only** are used for fault-type comparisons, because every double-event row mixes two event types. The baseline is all normal rows (`condition_label = normal`) on the same machine. Values are standardized mean differences (event mean − normal mean) / normal SD.

| Machine | Fault type | n (single-event rows) | `spindle_speed` | `vibration` | `temperature` | `current` | `operating_load` |
|---|---|---:|---:|---:|---:|---:|---:|
| Lathe | `increased_vibration` | 523 | +0.91 | **+4.18** | +0.10 | +0.12 | −0.48 |
| Lathe | `temperature_anomaly` | 452 | +0.63 | +1.00 | +0.41 | +1.15 | +0.70 |
| Lathe | `increased_current` | 534 | −0.84 | +0.10 | −0.37 | **+1.48** | +0.32 |
| Lathe | `multi_sensor_fault` | 397 | +0.49 | +0.72 | +0.96 | +0.90 | +0.20 |
| Router | `increased_vibration` | 547 | +0.07 | **+0.90** | −0.04 | −0.33 | −0.41 |
| Router | `temperature_anomaly` | 411 | +0.20 | +0.92 | **+1.23** | +0.13 | −0.29 |
| Router | `increased_current` | 141 | −0.83 | −0.66 | −0.54 | **+1.67** | +0.09 |
| Router | `multi_sensor_fault` | 375 | +0.02 | +1.08 | **+1.28** | +0.82 | −0.21 |

Raw mean shifts for the largest effects:

- Lathe `increased_vibration`: mean `vibration` 3.385 vs normal 1.449 (+1.935); mean `spindle_speed` 1725.3 vs 1201.6.
- Lathe `increased_current`: mean `current` 11.137 vs normal 8.505 (+2.632); mean `spindle_speed` 715.0 vs 1201.6 (−486.7).
- Router `increased_current`: mean `current` 10.903 vs normal 8.521 (+2.382); mean `spindle_speed` 9256.3 vs 12132.5 (−2876.1).
- Lathe `temperature_anomaly`: mean `temperature` 38.273 vs 35.494 (+2.779); mean `current` 10.550 vs 8.505 (+2.045).
- Router `temperature_anomaly`: mean `temperature` 45.194 vs 36.970 (+8.223).
- Lathe `multi_sensor_fault`: mean `temperature` 41.979 vs 35.494 (+6.486); mean `current` 10.109 vs 8.505 (+1.604); mean `vibration` 1.784 vs 1.449 (+0.334).
- Router `multi_sensor_fault`: mean `temperature` 45.579 vs 36.970 (+8.609); mean `vibration` 2.776 vs 2.121 (+0.655); mean `current` 9.687 vs 8.521 (+1.166).

All active rows compared with all inactive rows (medians and IQRs) are in Section 6.1.

**Where overlaps complicate the comparison:** 962 double-event rows cannot be assigned to either event type alone; they are excluded from the table above. Those rows mix two sensor signatures and have their own profiles (for example, router double-event rows have median `vibration` 3.384 vs 2.678 in single-event rows and 2.124 in inactive rows). `condition_label` also names only one type on overlap rows, so grouping active rows by `condition_label` mislabels part of the second event's samples. The single-event comparison is cleaner but still not a controlled experiment: baseline rows come from the same sessions and from other sessions with different operating levels.

![Figure 5. Event-type sensor differences vs normal baseline](figures/fig5_event_type_effects.svg)

## 6. Sensor analysis

### 6.1 Active vs inactive periods

Medians with IQR in brackets. Standardized difference is the active mean minus the inactive mean, divided by the inactive SD.

| Machine | Sensor | Inactive median [IQR] (n = 9,547 lathe / 10,111 router) | Active median [IQR] (n = 2,453 / 1,889) | Std. mean diff vs inactive |
|---|---|---|---:|---:|
| Lathe | `spindle_speed` | 1184.17 [715.95–1674.08] | 1186.52 [828.40–1749.07] | +0.11 |
| Lathe | `vibration` | 1.463 [1.139–1.775] | 1.976 [1.555–2.517] | +1.60 |
| Lathe | `temperature` | 35.114 [31.063–39.668] | 37.199 [31.801–42.773] | +0.17 |
| Lathe | `current` | 8.338 [7.213–9.950] | 9.767 [8.766–11.208] | +0.83 |
| Lathe | `operating_load` | 0.608 [0.427–0.764] | 0.608 [0.508–0.775] | +0.19 |
| Router | `spindle_speed` | 12147.49 [9653.59–14698.05] | 12881.45 [9041.51–14532.89] | −0.03 |
| Router | `vibration` | 2.124 [1.695–2.546] | 2.836 [2.295–3.276] | +1.07 |
| Router | `temperature` | 37.175 [32.580–41.469] | 38.901 [32.715–45.393] | +0.46 |
| Router | `current` | 8.575 [7.487–9.465] | 8.735 [7.815–10.517] | +0.44 |
| Router | `operating_load` | 0.584 [0.424–0.798] | 0.519 [0.428–0.639] | −0.31 |

Observed facts: active rows have clearly higher `vibration` on both machines (+1.60 inactive SD lathe, +1.07 router), higher `current` on the lathe (+0.83), and higher `temperature` on the router (+0.46). `spindle_speed` is nearly unchanged in median. Router `operating_load` is lower in active rows (−0.31 SD). These are aggregate differences mixed across event types, so Section 5.4 by type is the more specific view.

Regime-change rows (not active) are excluded from "active" and from "inactive normal" comparisons; they are analyzed separately below.

![Figure 4. Sensor value ranges by state and machine](figures/fig4_state_profiles.svg)

### 6.2 `normal_regime_change` (720 rows, 16 runs)

- 720 rows (3.0% of the dataset), 360 per machine, in 16 runs of exactly 45 consecutive 1 Hz samples (8 runs per machine). Every run is contiguous, inside one session, and in a session that has no events.
- All 720 rows have `active_event_count = 0` and `is_anomaly = 0`. They are non-normal in label but not active and not anomalies. Using `condition_label != normal` would count 5,062 rows (21.09%) instead of 4,342 active rows (18.09%).
- Lathe runs: sessions 2, 12, 14, 17, 22, 23, 28, 35. Router runs: sessions 2, 8, 18, 24, 32, 33, 40, 41.
- Run-level means vary widely: lathe run mean `spindle_speed` ranges from 285.6 to 2340.2 (normal mean 1201.6); router from 6156.2 to 17970.9 (normal mean 12132.5).

| Machine | Sensor | Normal mean (SD) | Regime mean (SD) | Mean diff | Std. diff | Runs above / below normal mean |
|---|---|---:|---:|---:|---:|---:|
| Lathe | `spindle_speed` | 1201.61 (578.52) | 1613.35 (645.58) | +411.74 | +0.71 | 6 / 2 |
| Lathe | `vibration` | 1.449 (0.463) | 1.733 (0.422) | +0.284 | +0.61 | 7 / 1 |
| Lathe | `temperature` | 35.494 (6.728) | 36.656 (4.557) | +1.162 | +0.17 | 4 / 4 |
| Lathe | `current` | 8.505 (1.777) | 9.018 (1.990) | +0.513 | +0.29 | 6 / 2 |
| Lathe | `operating_load` | 0.590 (0.216) | 0.592 (0.303) | +0.003 | +0.01 | 4 / 4 |
| Router | `spindle_speed` | 12132.46 (3453.80) | 13039.13 (3954.39) | +906.67 | +0.26 | 6 / 2 |
| Router | `vibration` | 2.121 (0.606) | 2.029 (0.695) | −0.092 | −0.15 | 3 / 5 |
| Router | `temperature` | 36.970 (6.712) | 39.618 (5.264) | +2.648 | +0.39 | 7 / 1 |
| Router | `current` | 8.521 (1.423) | 8.757 (1.908) | +0.237 | +0.17 | 4 / 4 |
| Router | `operating_load` | 0.607 (0.223) | 0.578 (0.223) | −0.029 | −0.13 | 3 / 5 |

Observed facts: the pooled regime mean differs from normal most clearly in lathe `spindle_speed` (+0.71 SD) and `vibration` (+0.61 SD), and in router `temperature` (+0.39 SD). But the sign and size are run-specific: on the router, vibration and load are below the normal mean in 5 of 8 runs and above it in 3. Possible explanation: `normal_regime_change` marks temporary changes in operating setpoint. Its purpose is not documented, so this remains an open question. One zero-vibration row is inside a router regime-change run (Section 6.3).

### 6.3 Unusual values (kept in every analysis)

**`operating_load > 1.0` — 319 rows (1.33% of 24,000):**

| Item | Lathe | Router | Total |
|---|---:|---:|---:|
| Rows | 110 | 209 | 319 |
| Share of machine rows | 0.92% | 1.74% | 1.33% |
| Value range | 1.00006–1.03673 | 1.00009–1.04074 | max 1.04074 |
| Active / inactive rows | 53 / 57 | 7 / 202 | 60 / 259 |
| By `condition_label` | normal 48, regime 9, temperature_anomaly 53 | normal 181, regime 21, increased_vibration 7 | — |
| Sessions (samples) | 9 (5), 12 (14), 14 (28), 25 (62), 37 (1) | 0 (4), 1 (27), 9 (8), 19 (36), 24 (65), 26 (24), 37 (9), 39 (36) | 13 sessions |

**`vibration = 0.0` — 4 rows, all inactive:**

| Source line | Machine | Session | Timestamp | `condition_label` | Note |
|---:|---|---:|---|---|---|
| 6403 | Lathe | 19 | 2026-01-05 12:59:06.776496657 | normal | 40 s before the next zero row in the same session |
| 6443 | Lathe | 19 | 2026-01-05 12:59:46.776496657 | normal | same session as line 6403 |
| 9317 | Lathe | 29 | 2026-01-05 15:25:26.814140638 | normal | isolated |
| 16979 | Router | 18 | 2026-01-12 12:14:42.488944670 | normal_regime_change | inside a 45-sample regime-change run |

Observed facts: all 323 rows are preserved in `data/analysis/unusual_records.csv` and remain in all statistics and figures. No valid range is documented, so none is judged invalid. The maximum value above 1.0 is 1.04074 (4.07% above 1.0). The 4 zero-vibration rows have neighbouring vibration values between 0.12 and 1.18, so they are single-sample dips, not flat zero periods.

Sensitivity check: removing all 323 flagged rows from each machine changes the machine sensor means by at most **1.24%** (router `operating_load`). `operating_load` changes by −0.63% on the lathe and −1.24% on the router; the other four sensor means change by at most 0.43% on either machine. The unusual values therefore do not drive the aggregate conclusions, but they are kept visible and unresolved.

## 7. Machine comparison

Raw values are stored decimals with undocumented units and possibly machine-specific scales. The table below compares stored values and dataset structure, not physical magnitudes.

| Metric | Simulated lathe (`SIM-LATHE-001`) | Simulated router (`SIM-ROUTER-001`) |
|---|---:|---:|
| Rows / sessions | 12,000 / 39 | 12,000 / 43 |
| Active rows | 2,453 (20.44%) | 1,889 (15.74%) |
| Events | 19 | 15 |
| Events by type (vibration / temperature / current / multi) | 5 / 5 / 5 / 4 | 4 / 4 / 3 / 4 |
| Sessions with events | 14 of 39 (35.90%) | 11 of 43 (25.58%) |
| Sessions with 1 / 2 events | 9 / 5 | 7 / 4 |
| Event samples: min / median / max | 96 / 142 / 232 | 80 / 141 / 237 |
| Event durations (s): min–max | 95–231 | 79–236 |
| Overlap pairs / double-event rows | 5 / 547 (22.30% of active rows) | 4 / 415 (21.97% of active rows) |
| Always-overlapped events | 2 (`EV007`, `EV009`) | 2 (`EV001`, `EV008`) |
| Median active share in eventful sessions | 60.9% | 71.8% |
| Session duration (s): median (range) | 312 (181–419) | 290 (12–413) |
| Gap (s): min–max | 340.7–900.2 | 311.3–900.7 |
| `spindle_speed` stored range | 224.57–2428.11 | 5908.23–18087.07 |
| Median `vibration` [IQR] | 1.544 [1.201–1.905] | 2.209 [1.751–2.672] |
| Median `temperature` [IQR] | 35.47 [31.14–40.39] | 37.24 [32.61–42.11] |
| Median `current` [IQR] | 8.75 [7.48–10.18] | 8.60 [7.54–9.57] |
| Median `operating_load` [IQR] | 0.6076 [0.4436–0.7660] | 0.5695 [0.4246–0.7659] |

Observed differences:

- **Raw sensor levels:** the stored `spindle_speed` ranges do not overlap (lathe maximum 2428.11 is far below router minimum 5908.23). Router stored medians are higher for `spindle_speed` and `vibration`, slightly higher for `temperature`, slightly lower for `current` and `operating_load`. Because units and machine scales are unknown, none of this shows one machine physically runs "faster", "hotter", or "more smoothly".
- **Operating patterns:** both machines have smooth normal trajectories and between-session-dominated variance (Section 3.2). Row counts, session structure, and typical event sizes are similar.
- **Event/session behavior:** the lathe has more events (19 vs 15), a higher share of event sessions (35.9% vs 25.6%), and higher active share (20.44% vs 15.74%). The router's eventful sessions have a higher median active share (71.8% vs 60.9%).
- **Event signatures differ in relative size:** within-machine standardized shifts for `increased_vibration` are +4.18 normal SD on the lathe but +0.90 on the router; for `temperature_anomaly`, `temperature` shifts +0.41 SD on the lathe and +1.23 SD on the router; for `increased_current`, `current` shifts +1.48 SD on the lathe and +1.67 SD on the router. Possible explanation: the synthetic generator gives each machine type different event effects and scales. This is not verified, and the raw scale differs by an unknown factor.

![Figure 6. Machine comparison](figures/fig6_machine_comparison.svg)

## 8. Engineering findings

All findings describe **this simulated dataset only**. They do not describe a real ShopSabre IS408, a real Hardinge lathe, WinCNC, or any physical machine. Each finding separates observed measurements from possible explanations.

### F1. Active time is concentrated in a minority of sessions, and the share differs by simulated machine

- **Measurements:** 4,342 of 24,000 rows are active (18.09%). Only 25 of 82 sessions (30.5%) contain events; they hold all 4,342 active rows. The other 57 sessions have 0 active samples. Eventful sessions have 25.9–87.1% active samples (lathe median 60.9%, router median 71.8%). The lathe has 14/39 event sessions (35.9%) and 20.44% active rows; the router has 11/43 (25.6%) and 15.74%.
- **Interpretation (observed):** in this dataset, events occur as multi-minute episodes inside a session, and the rest of the session is inactive. A session-level view separates "no-event" from "eventful" sessions clearly.
- **Possible explanation (not verified):** the generator may place a fixed number of event episodes per simulated machine day rather than scattering events randomly across all sessions.
- **Limitations:** simulated data; the meaning of a session is undocumented; 39 and 43 sessions are a small sample; no claim about real machine reliability.

### F2. Fault-type labels correspond to distinct sensor profiles, with machine-specific effect sizes

- **Measurements:** on single-event rows compared with normal rows, lathe `increased_vibration` has mean `vibration` 3.385 vs 1.449 (+4.18 normal SD); lathe `increased_current` has mean `current` 11.137 vs 8.505 (+1.48 SD); router `temperature_anomaly` has mean `temperature` 45.194 vs 36.970 (+1.23 SD); router `increased_current` has mean `current` 10.903 vs 8.521 (+1.67 SD); `multi_sensor_fault` rows show shifts in three or four sensors on both machines (lathe `temperature` +6.486, `current` +1.604, `vibration` +0.334; router `temperature` +8.609, `vibration` +0.655, `current` +1.166). The relative size of the same labeled effect differs by machine: `increased_vibration` is +4.18 SD (lathe) vs +0.90 SD (router) for vibration; `temperature_anomaly` is +0.41 SD (lathe) vs +1.23 SD (router) for temperature.
- **Interpretation (observed):** the sensor columns carry information about the annotated state; the labels are not independent of the sensors. The association has a different magnitude on each simulated machine.
- **Possible explanation (not verified):** the generator applies fault-type-specific shifts to particular sensors, with parameters that differ between the lathe and router blocks.
- **Limitations:** event rows are not a controlled experiment; baseline rows come from sessions with different operating levels; 141–547 single-event rows per type; four events never occur alone and their types are inferred; labels are annotations, not confirmed physical faults; effect sizes are within-machine standardized because units are unknown.

### F3. Overlapping events cover 22.2% of active rows and distort simple event counts

- **Measurements:** 9 event pairs overlap on 962 rows: 547 lathe rows (22.30% of 2,453 active) and 415 router rows (21.97% of 1,889 active). Distinct active rows = 4,342, while the sum of event samples = 5,304 (962 extra, 18.14% of event samples). Four events never appear alone: lathe `EV007` and `EV009`, router `EV001` and `EV008`. All 9 two-event sessions contain an overlapping pair. On double-event rows `condition_label` names only one of the two active types.
- **Interpretation (observed):** summing event sample counts overstates the number of active samples, and counting by `condition_label` understates the second event type during overlaps. Event IDs and `active_event_ids` give the exact active state.
- **Possible explanation (not verified):** the generator may schedule some events with deliberate overlap to test event-handling logic.
- **Limitations:** the rule that selects the single `condition_label` during overlap is undocumented; the four always-overlapped event types rely on inference from paired rows; 962 overlap rows are excluded from fault-type comparisons, which reduces the data available for `temperature_anomaly`, `increased_current`, and `multi_sensor_fault`.

### F4. `normal_regime_change` is a separate non-active state with short, run-specific level shifts

- **Measurements:** 720 rows (3.0%) form 16 contiguous runs of exactly 45 samples (8 per machine, sessions listed in Section 6.2). All rows have `active_event_count = 0` and `is_anomaly = 0`. No regime run shares a session with an event. Pooled versus normal: lathe `spindle_speed` 1613.35 vs 1201.61 (+0.71 SD), lathe `vibration` 1.733 vs 1.449 (+0.61 SD), router `temperature` 39.618 vs 36.970 (+0.39 SD); router `vibration` is −0.15 SD. Run means range from 285.6 to 2340.2 for lathe `spindle_speed` (6 of 8 runs above the normal mean, 2 below). Using `condition_label != normal` would give 5,062 "non-normal" rows (21.09%) instead of 4,342 active rows (18.09%).
- **Interpretation (observed):** this label marks a short temporary shift that is not an event or anomaly. It must not be treated as active or as a fault. Averaging it into "normal" hides its shifts; averaging it into "anomaly" overstates anomaly prevalence.
- **Possible explanation (not verified):** it may represent an intentional operating-setpoint change in the simulation.
- **Limitations:** the definition and purpose of `normal_regime_change` are undocumented; the fixed 45-sample length may be a generator setting; sensor directions vary by run, so no single physical story fits all 16 runs.

### F5. Most sensor dispersion is between sessions, and normal signals move smoothly

- **Measurements:** between-session η² for all rows is 0.890 (lathe) and 0.913 (router) for `spindle_speed`, 0.797 and 0.797 for `current`, 0.869 and 0.880 for `operating_load`, 0.859 and 0.764 for `temperature`, and only 0.516 and 0.565 for `vibration`. Session-median `spindle_speed` spans 354.7–2394.5 on the lathe and 6021.1–17972.2 on the router. Lag-1 autocorrelation on normal-only adjacent samples is 0.993–0.998 for spindle speed, temperature, and operating load, 0.954–0.973 for current, and 0.652–0.670 for vibration (9,126 lathe pairs, 9,689 router pairs).
- **Interpretation (observed):** the session (job/run) is the main source of level differences; within a session, most sensors follow smooth trajectories, while vibration has the largest sample-to-sample fluctuation. Comparing active and inactive rows across sessions can therefore be confounded by which sessions contain the events.
- **Possible explanation (not verified):** the generator may set a session-level operating point and add smooth drift plus noise per sensor, with more noise on vibration.
- **Limitations:** η² is descriptive (not a significance test); sessions are unequal in length and some are short; the lag-1 values depend on the 1 Hz sampling rate; no physical interpretation of the session level is possible without metadata.

### F6. The simulated machines differ mainly in stored sensor scale and event signatures, not in session mechanics

- **Measurements:** both machines have 12,000 rows, 1 Hz sessions of 12–419 s, gaps of 311–901 s, 19 vs 15 events, and smooth normal signals. Stored `spindle_speed` ranges do not overlap: lathe 224.57–2428.11 vs router 5908.23–18087.07 (medians 1184.59 vs 12285.31). Stored medians: `vibration` 1.544 vs 2.209, `temperature` 35.47 vs 37.24, `current` 8.75 vs 8.60, `operating_load` 0.6076 vs 0.5695. Lathe active share is 20.44% vs router 15.74%; lathe event-session share 35.9% vs 25.6%. Standardized event effects differ by machine (Section 5.4). Lathe normal-row `current`–`operating_load` correlation is +0.87 vs +0.76 on the router.
- **Interpretation (observed):** the two machines should be analyzed separately. Comparisons of stored numbers alone cannot show a physical difference in speed, load, or vibration because units and scales are undocumented.
- **Possible explanation (not verified):** the generator likely uses separate parameter sets for the two machine types.
- **Limitations:** no real ShopSabre or lathe telemetry exists in the repository; units and valid ranges are unknown; only two simulated machines; no physical calibration.

### F7. Flagged unusual values are rare, preserved, and do not change the aggregate results

- **Measurements:** 319 rows (1.33%) have `operating_load > 1.0` (range 1.00006–1.04074; 60 active, 259 inactive; 110 lathe, 209 router; 13 sessions). Four rows have `vibration = 0.0` (three lathe normal rows, one router `normal_regime_change` row); all are inactive. Removing all 323 rows changes machine sensor means by at most 1.24% (router `operating_load`); the other four sensor means change by at most 0.43% on either machine.
- **Interpretation (observed):** both patterns remain unexplained, but they carry little weight in aggregate statistics. They are kept in every analysis rather than silently removed.
- **Possible explanation (not verified):** `operating_load` above 1.0 could be a simulation noise tail beyond a nominal normalized range, and zero vibration could be a synthetic dropout. Neither is documented.
- **Limitations:** without documented units and valid ranges, the correctness of these values cannot be decided; the 4 zero-vibration rows and 319 high-load rows remain open data-quality questions from Phase 0/1.

## 9. Limitations

- **Simulated data only.** Every result is a property of the seed-42 synthetic dataset. It is not evidence about real ShopSabre IS408, WinCNC, or Hardinge behavior.
- **Unknown units and valid ranges.** Sensor values are stored decimals. Standardized differences are within-machine comparisons, not physical effects. Raw medians and ranges must not be compared as physical magnitudes.
- **Annotations, not confirmed faults.** The four fault types, events, `normal_regime_change`, and `condition_label` are generator annotations. Their definitions and the generator code are absent; seed 42 comes only from the filename and brief.
- **Event inference.** Four events never appear alone; their types are inferred from paired rows. The rule that picks one `condition_label` on double-event rows is undocumented.
- **Overlap exclusion.** Fault-type sensor comparisons use single-event rows only (3,380 rows). The 962 double-event rows are described only in aggregate and through their own state profile; mixed-event attribution is not possible.
- **Descriptive statistics only.** No hypothesis tests, confidence intervals, or causal claims. Session composition (high between-session variance) can confound active-vs-inactive comparisons.
- **Small sample.** 82 sessions and 34 events on two simulated machines; some event types have fewer single-event rows (141 for router `increased_current`), and one session has only 13 samples.
- **Time semantics.** Timestamps are naive with no timezone. Session gaps of 311–901 s and the 6.59-day gap between the machines have no documented cause. No rows exist in gaps, and no analysis bridges them.
- **Unresolved unusual values.** The 319 `operating_load > 1.0` rows and 4 `vibration = 0.0` rows remain flagged, not resolved.

## 10. Reproducibility instructions

Run from the repository root. Python 3.11+; no third-party packages are required.

```bash
# 1. Phase 1: verify processed outputs (use existing outputs if already run)
python -m machine_intelligence run

# 2. Phase 2: compute the analysis, write JSON/CSV outputs and the six SVG figures
python -m machine_intelligence analyze

# 3. Run all Phase 1 and Phase 2 tests
python -m unittest discover -s tests -t . -v
```

Optional arguments for `analyze`:

```bash
python -m machine_intelligence analyze \
  --processed-dir data/processed \
  --output-dir data/analysis \
  --figures-dir reports/figures
```

What the command writes:

| Path | Content | Git status |
|---|---|---|
| `data/analysis/phase2_summary.json` | Complete numeric results, definitions, source hashes, per-machine summaries, all sessions/events/runs/unusual records | Ignored |
| `data/analysis/sessions_analysis.csv` | 82 sessions with sample count, duration, active count/percentage, event count/IDs, gap before | Ignored |
| `data/analysis/session_sensor_summary.csv` | Per-session sensor statistics (82 sessions × 5 sensors) | Ignored |
| `data/analysis/events_analysis.csv` | 34 events with type, session, timestamps, offsets, samples, duration, overlap/solo counts, sensor means | Ignored |
| `data/analysis/event_overlaps.csv` | 9 overlapping event pairs with shared sample counts | Ignored |
| `data/analysis/regime_runs.csv` | 16 regime-change runs with timestamps, offsets, sample counts, sensor means | Ignored |
| `data/analysis/unusual_records.csv` | All 323 flagged rows (319 high load + 4 zero vibration) with context | Ignored |
| `data/analysis/sensor_summary.csv` | Sensor statistics by machine and state group (70 rows) | Ignored |
| `reports/figures/fig1_sensor_distributions.svg` | Sensor histograms by machine (all rows) | Tracked report artefact |
| `reports/figures/fig2_session_overview.svg` | Session sample counts and active samples (82 sessions) | Tracked report artefact |
| `reports/figures/fig3_event_timeline.svg` | Event spans, durations, overlaps within sessions (34 events) | Tracked report artefact |
| `reports/figures/fig4_state_profiles.svg` | Median, IQR, p05–p95 by state (normal, regime change, active) | Tracked report artefact |
| `reports/figures/fig5_event_type_effects.svg` | Standardized event-type effects vs normal baseline | Tracked report artefact |
| `reports/figures/fig6_machine_comparison.svg` | Active rows, events by type, active share of eventful sessions | Tracked report artefact |

Checks:

- `analyze` verifies all processed-file checksums and `sessions.csv` consistency before calculating. A tampered or missing processed output stops it with exit code 1 and a clear message.
- The raw CSV is never opened by the analysis code; `tests/test_real_dataset_phase2.py` confirms its SHA-256 is still `d8d5c2eb897068d913ab956172308b685a3df4626f7fb0f2468b4afa4f50d65f`.
- Repeated runs produce byte-identical JSON, CSV, and SVG outputs (checked by `tests/test_analysis_outputs.py`).
- Existing Phase 1 outputs in `data/processed/` are unchanged by `analyze`.
- Figures are plain SVG and can be opened in any browser; tooltips on bars and marks give detailed values.

## 11. Phase 2 completion assessment

**Complete for the stated Phase 2 scope.** Operating behavior, all 82 sessions, all 34 events, sensor-state comparisons, `normal_regime_change`, unusual values, machine comparison, seven supported findings, six figures, numeric outputs, tests, and this report are delivered. Phase 1 tests still pass. Phase 3 has not started. Phase 2 is ready for review; wait for approval before Phase 3.
