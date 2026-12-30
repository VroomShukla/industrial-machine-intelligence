# Phase 3 — Statistical Baselines

- Report date: 2026-12-29
- Status: **Phase 3 implementation complete for the stated scope.** Phase 4 has not started. No commit or push was made.
- Dataset: `data/raw/event_simulated_seed42.csv`
- Raw file SHA-256 (unchanged): `d8d5c2eb897068d913ab956172308b685a3df4626f7fb0f2468b4afa4f50d65f`
- Data status: **simulated data**, not real ShopSabre, WinCNC, or Hardinge telemetry.
- Analysis inputs: Phase 1 processed outputs in `data/processed/` (SHA-256 verified against `manifest.json` before use).
- Primary operating point: threshold at the 95th percentile of training scores (5% training alarm budget); 1%, 2%, and 10% budgets are reported as sensitivity checks.

**Main result:** All numbers describe this synthetic dataset only. Three transparent per-machine methods were compared on later sessions after a chronological session-level split. The simple z-score baseline and the robust median/MAD method were precise on the simulated lathe (precision 0.571 and 0.907) but detected only 2/7 and 1/7 evaluation events. On the simulated router both detected 7/8 events with F1 about 0.47 but had high false-positive rates (0.132 and 0.115). The causal rolling method detected 6/7 lathe events and 7/8 router events, but flagged only about 5-6% of the samples inside detected events and produced many false-positive episodes. No method is best on all measures. Synthetic labels were used only for evaluation and the post-fitting training-row diagnostic in Section 2.4; they never entered fitting, filtering, scoring, or threshold selection.

## 1. Methods implemented and why

### 1.1 Data flow and integrity

```text
data/processed/samples/<machine_id>.jsonl ─┐
data/processed/sessions.csv ───────────────┼──► machine_intelligence.baselines
data/processed/manifest.json ──────────────┘       ├─► data/baselines/phase3_summary.json + 10 CSV tables
                                                   └─► reports/figures/phase3_*.svg
```

`load_processed()` from Phase 2 verifies every processed-file SHA-256, the session blocks, the active rule, and the manifest row counts. Phase 3 verifies that no event crosses the training/evaluation split. Evaluation events are also checked to ensure each is a contiguous 1 Hz span inside one evaluation session. The raw CSV is never opened by the Phase 3 code, and the Phase 1 pipeline is not rebuilt or modified.

The two simulated machines are processed independently. No sensor values, means, SDs, medians, MADs, scores, or thresholds are pooled across machines. Raw values are treated as stored decimals with undocumented units.

### 1.2 Detection methods

Three methods were selected. Each is simple enough to explain and audit, adds no new dependency, and gives a different view of unusual behavior.

| Method name | Score for one row (per machine) | How parameters are learned | Why selected |
|---|---|---|---|
| `global_zscore` (simple baseline) | Maximum over the five sensors of `abs(x - mean) / sample_SD` | Training-session mean and sample SD per sensor | Standard simple baseline; a reference every other method must beat. |
| `robust_mad` | Maximum over the five sensors of `abs(x - median) / (1.4826 * MAD)` | Training-session median and scaled MAD per sensor | Resistant to outliers and non-normal tails; no normality assumption. The 1.4826 factor makes MAD comparable to SD under a normal distribution. |
| `rolling_robust` | Maximum over the five sensors of `abs(x_t - median(prior)) / (1.4826 * MAD(prior))` | Prior up to 30 samples of the same sensor in the same session; fallback to training robust median/scale | Phase 2 found strong between-session level differences (eta-squared 0.76-0.91 for four sensors) and smooth normal signals. A causal local reference tests departures from the recent session level without joining gaps or using future samples. |

Details that apply to all methods:

- **Score aggregation:** the row score is the maximum deviation over the five sensor columns. A row is flagged when its score is strictly greater than the per-machine, per-method threshold. There is no multivariate covariance model and no learned event classifier.
- **Threshold rule:** for a training alarm rate `a`, `threshold = linear_interpolated_quantile(training max-scores, 1 - a)`. The primary rate is `a = 0.05`; sensitivity checks use `a = 0.01, 0.02, 0.05, 0.10`. Thresholds are calculated only from training-session scores.
- **Rolling window:** up to the previous 30 samples (30 s at 1 Hz), minimum 10 prior samples. A shorter history uses the training robust median and scale. If a local MAD is zero, the training robust scale is used. History resets at every session boundary and never crosses a time gap. The 30 s window is much shorter than the shortest event (80 samples, 79 s).
- **Zero-scale guard:** if a training SD or scaled MAD is zero, a small positive value (`1e-9`) is used to avoid division by zero. None of the sensor parameters for the full simulated dataset needed this guard.
- **Why only these three:** the prompt asks for a manageable number. These cover a simple baseline, a robust deviation method, and a causal session-relative comparison, which are the three families suggested for this phase. The phase does not add machine learning, multivariate models, or a dashboard.

### 1.3 Training parameters and thresholds

Training parameters per sensor are below (stored values; units are unknown). Full precision is in `data/baselines/baseline_models.csv`.

| Machine | Sensor | z-score mean (SD) | MAD median (scaled MAD) |
|---|---|---:|---:|
| Simulated lathe | `spindle_speed` | 1299.236 (592.697) | 1206.983 (709.756) |
| Simulated lathe | `vibration` | 1.656 (0.625) | 1.592 (0.507) |
| Simulated lathe | `temperature` | 36.567 (6.918) | 36.435 (7.064) |
| Simulated lathe | `current` | 9.162 (1.780) | 8.916 (1.859) |
| Simulated lathe | `operating_load` | 0.641 (0.206) | 0.649 (0.220) |
| Simulated router | `spindle_speed` | 11163.532 (3412.002) | 11209.956 (3542.014) |
| Simulated router | `vibration` | 2.094 (0.691) | 2.055 (0.685) |
| Simulated router | `temperature` | 36.574 (6.206) | 36.372 (5.743) |
| Simulated router | `current` | 8.336 (1.199) | 8.234 (1.239) |
| Simulated router | `operating_load` | 0.601 (0.202) | 0.565 (0.218) |

Primary thresholds (5% training alarm budget):

| Machine | Method | Threshold | Training flagged rows | Training flagged % |
|---|---|---:|---:|---:|
| Simulated lathe | `global_zscore` | 2.7437 | 310 / 6,182 | 5.01 |
| Simulated lathe | `robust_mad` | 2.8656 | 310 / 6,182 | 5.01 |
| Simulated lathe | `rolling_robust` | 4.5932 | 310 / 6,182 | 5.01 |
| Simulated router | `global_zscore` | 2.3675 | 284 / 5,677 | 5.00 |
| Simulated router | `robust_mad` | 2.4339 | 284 / 5,677 | 5.00 |
| Simulated router | `rolling_robust` | 5.0351 | 284 / 5,677 | 5.00 |

The actual training percentages differ slightly from exactly 5% because of linear-interpolated quantiles and ties. Threshold values are machine-specific scores, not sensor values, and are not comparable across machines. Threshold sensitivity at 1%, 2%, 5%, and 10% is in `data/baselines/threshold_sensitivity.csv` and Section 3.2.

## 2. Training/evaluation split and leakage prevention

### 2.1 Split rule and counts

The split is chronological by session, separately per machine. For each machine, sessions are taken in their processed chronological order. The first `floor(0.5 * session_count)` sessions form the training set and the remaining sessions form the evaluation set. A session is never divided, so an event cannot be split across sets. The code raises an error if any event ID appears in both sets.

| Item | Simulated lathe (`SIM-LATHE-001`) | Simulated router (`SIM-ROUTER-001`) |
|---|---:|---:|
| Sessions: total / training / evaluation | 39 / 19 / 20 | 43 / 21 / 22 |
| Training session IDs | 0-18 | 0-20 |
| Evaluation session IDs | 19-38 | 21-42 |
| Training rows | 6,182 | 5,677 |
| Training active rows (unused in fitting) | 1,476 (23.88%) | 869 (15.31%) |
| Training normal / `normal_regime_change` rows | 4,526 / 180 | 4,673 / 135 |
| Training distinct events (unused in fitting) | 12 | 7 |
| Evaluation rows | 5,818 | 6,323 |
| Evaluation active rows | 977 (16.79%) | 1,020 (16.13%) |
| Evaluation normal / `normal_regime_change` rows | 4,661 / 180 | 5,078 / 225 |
| Evaluation distinct events | 7 | 8 |
| Evaluation sessions | 20 | 22 |

The split counts are consistent across the tables and generated outputs: training has 12 lathe + 7 router = 19 distinct events; evaluation has 7 lathe + 8 router = 15 distinct events; together they cover all 34 distinct events.

The split is a single chronological holdout. It does not use labels to balance classes. The training rows include active-event rows because the rules forbid using synthetic labels to fit or filter the methods. This affects how threshold calibration must be interpreted, which is discussed under Limitations and visible in the sensitivity table.

### 2.2 Leakage prevention

1. **Split first.** The split is fixed by session order before any model parameter or threshold is calculated.
2. **Fit on training sensors only.** `fit_machine_model()` reads only the five sensor values of training rows. It never reads `condition_label`, `is_active`, `active_event_count`, active event IDs, fault types, or label flags.
3. **Thresholds from training scores only.** Training scores are calculated for training rows, and the threshold is the quantile of those scores at `1 - train_alarm_rate`. No evaluation scores or evaluation labels enter threshold selection. Sensitivity thresholds also use training scores only.
4. **Evaluation sensors do not affect the models.** Evaluation rows are scored only after the training model and threshold are fixed. The rolling method uses prior samples in the same evaluation session as part of its online statistic; this is causal, uses no future samples, uses no labels, and does not alter the training-fitted location/scale or the threshold.
5. **Labels do not enter fitting or threshold selection.** `active_event_count > 0` (equivalently processed `is_active`) is the evaluation positive. `condition_label`, active event IDs, and fault types are used to compute evaluation summaries, event detection, and separately report `normal` versus `normal_regime_change` false positives. Training labels are read only after models and the 5% thresholds are fixed, for the post-fitting diagnostic in Section 2.4. The split counts use session order only, not labels.
6. **Automated leakage checks.** `tests/test_baselines.py` has separate checks:
   - Changing **training labels only**, with sensors fixed, leaves models, thresholds, scores, flags, and evaluation results unchanged; the post-fitting training diagnostic may change (and does change in this test).
   - Changing **evaluation labels** leaves training models, thresholds, evaluation scores, and evaluation flags unchanged; evaluation active labels and the evaluation active-row count change. Evaluation metrics are not asserted to stay unchanged, because evaluation metrics use evaluation labels.
   - Changing **evaluation sensor values** leaves training models and thresholds unchanged.
   Another test confirms that an event crossing the split raises an error.
7. **No cross-session or cross-gap calculation.** Rolling history resets at each session. All summaries and metrics are computed per machine.

### 2.3 Evaluation definitions and event handling

| Term | Definition used in Phase 3 |
|---|---|
| Positive row | `active_event_count > 0` (synthetic active-event annotation). |
| Negative row | Any non-active row (`active_event_count = 0`). The summary reports false positives separately for `normal` and `normal_regime_change` rows. |
| Flagged row | Method score > fixed threshold. |
| Precision / recall / F1 / FPR | Row-level: `TP/(TP+FP)`, `TP/(TP+FN)`, harmonic mean, `FP/(FP+TN)`. `None` is reported when a denominator is zero. |
| Event detection | An evaluation event is detected when at least one flagged row lies inside its event span. `event recall = detected events / evaluation events`. A single flagged sample counts as one detected event; the share of event samples flagged and the latency are also reported. |
| Detection latency | First flagged event sample timestamp minus event start timestamp, in seconds. |
| False-positive episode | Flagged non-active rows in the same evaluation session are merged into one episode when the gap between consecutive false-positive rows is at most 10 seconds. Episodes never cross sessions. |
| `normal_regime_change` | Inactive rows (`active_event_count = 0`); treated as evaluation negatives for overall row metrics and never as active events. They are also reported as a separate false-positive rate. |

**Overlapping events.** A row with two active events can be flagged and then counts inside both event spans. This is intentional at the event level: the method saw an anomaly during a time when both events were active. Overlap samples are counted in `sample_count` for each event and are marked in `per_event_detection.csv` through `overlap_sample_count`. Row-level counts count each distinct active row once. Evaluation events: 15 of 34 distinct events (7 lathe, 8 router); the remaining 19 events (12 lathe, 7 router) are in training sessions and are not evaluated.

### 2.4 Post-fitting training-threshold diagnostic

This diagnostic describes the training rows that are already flagged at the fixed primary threshold (5% training alarm budget). It runs after fitting and threshold selection are complete. Labels are applied only afterward to classify each flagged training row. It does not fit models, filter training rows, score rows, select thresholds, or change any evaluation metric.

Categories:

- **Active-event rows:** `active_event_count > 0`.
- **Normal rows:** non-active rows with `condition_label = normal`.
- **`normal_regime_change` rows:** non-active rows with `condition_label = normal_regime_change`.

Non-active rows with any other label raise an error. The total flagged count in this table matches `training_flagged_rows` in `baseline_thresholds.csv` for each machine and method; the code checks this match. Full-precision values are in `data/baselines/training_flag_diagnostic.csv` and the `training_flag_diagnostic` block of `phase3_summary.json`.

In the table, each category cell shows `flagged count (share of all flagged training rows; share of all training rows in that category)`. Training category totals are: lathe 1,476 active-event, 4,526 normal, 180 `normal_regime_change`; router 869 active-event, 4,673 normal, 135 `normal_regime_change`. Percentages can fail to sum to 100 because of rounding.

| Machine | Method | Flagged training rows (% of training rows) | Active-event rows flagged (% of flagged; % of category) | Normal rows flagged (% of flagged; % of category) | `normal_regime_change` rows flagged (% of flagged; % of category) |
|---|---|---:|---:|---:|---:|
| Simulated lathe | `global_zscore` | 310 / 6,182 (5.01%) | 244 (78.7%; 16.5%) | 64 (20.6%; 1.4%) | 2 (0.6%; 1.1%) |
| Simulated lathe | `robust_mad` | 310 / 6,182 (5.01%) | 304 (98.1%; 20.6%) | 6 (1.9%; 0.1%) | 0 (0.0%; 0.0%) |
| Simulated lathe | `rolling_robust` | 310 / 6,182 (5.01%) | 116 (37.4%; 7.9%) | 177 (57.1%; 3.9%) | 17 (5.5%; 9.4%) |
| Simulated router | `global_zscore` | 284 / 5,677 (5.00%) | 157 (55.3%; 18.1%) | 121 (42.6%; 2.6%) | 6 (2.1%; 4.4%) |
| Simulated router | `robust_mad` | 284 / 5,677 (5.00%) | 164 (57.7%; 18.9%) | 117 (41.2%; 2.5%) | 3 (1.1%; 2.2%) |
| Simulated router | `rolling_robust` | 284 / 5,677 (5.00%) | 47 (16.5%; 5.4%) | 191 (67.3%; 4.1%) | 46 (16.2%; 34.1%) |

**What the diagnostic establishes.** At the fixed 5% threshold, the labeled active-event share of flagged training rows differs strongly by machine and method. On the lathe, `robust_mad` flags mostly active-event rows (304/310 = 98.1% of flagged rows), while `rolling_robust` flags mostly non-active rows (194/310 = 62.6%: 177 normal and 17 `normal_regime_change`). On the router, `rolling_robust` flags 191/284 normal (67.3%) and 46/284 `normal_regime_change` (16.2%) rows; only 47/284 (16.5%) are active-event rows. Flag rates within a category also differ: router `rolling_robust` flags 46/135 (34.1%) of training `normal_regime_change` rows but 47/869 (5.4%) of training active-event rows. These are descriptive counts for this split and threshold.

**What the diagnostic does not establish.** It does not show that active-event rows caused the threshold or what the threshold would be if those rows were removed; no label-filtered variant was fitted. It does not measure detection performance or false-positive rates on evaluation sessions, and it does not confirm that synthetic labels are physical faults. It also does not alter the existing fitted parameters, thresholds, scores, flags, or evaluation results (verified by tests in Section 8).

## 3. Results and comparison metrics

### 3.1 Primary metrics (5% training alarm budget)

`Flagged` is the number of flagged evaluation rows. `Normal FP` and `Regime FP` are false-positive rows / rows and their false-positive rates. Row-level FPR uses all non-active rows (normal + regime change).

| Machine | Method | Flagged | TP | FP | FN | Precision | Recall | F1 | FPR | Events detected | Event recall | FP episodes | Normal FP | Regime FP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Lathe | `global_zscore` | 294 | 168 | 126 | 809 | 0.571 | 0.172 | 0.264 | 0.0260 | 2 / 7 | 0.286 | 3 | 97 / 4,661 (0.0208) | 29 / 180 (0.1611) |
| Lathe | `robust_mad` | 172 | 156 | 16 | 821 | 0.907 | 0.160 | 0.272 | 0.0033 | 1 / 7 | 0.143 | 13 | 15 / 4,661 (0.0032) | 1 / 180 (0.0056) |
| Lathe | `rolling_robust` | 255 | 59 | 196 | 918 | 0.231 | 0.060 | 0.096 | 0.0405 | 6 / 7 | 0.857 | 70 | 163 / 4,661 (0.0350) | 33 / 180 (0.1833) |
| Router | `global_zscore` | 1,233 | 533 | 700 | 487 | 0.432 | 0.523 | 0.473 | 0.1320 | 7 / 8 | 0.875 | 35 | 628 / 5,078 (0.1237) | 72 / 225 (0.3200) |
| Router | `robust_mad` | 1,114 | 507 | 607 | 513 | 0.455 | 0.497 | 0.475 | 0.1145 | 7 / 8 | 0.875 | 35 | 538 / 5,078 (0.1059) | 69 / 225 (0.3067) |
| Router | `rolling_robust` | 219 | 51 | 168 | 969 | 0.233 | 0.050 | 0.082 | 0.0317 | 7 / 8 | 0.875 | 45 | 153 / 5,078 (0.0301) | 15 / 225 (0.0667) |

Additional details:

- Flagged percentages of evaluation rows: lathe 5.05% (`global_zscore`), 2.96% (`robust_mad`), 4.38% (`rolling_robust`); router 19.50%, 17.62%, 3.46%.
- For lathe `rolling_robust`, the median share of samples flagged inside a detected event is 5.3%; latency among detected events: min 0 s, median 17.5 s, max 75 s.
- For router `rolling_robust`, the median flagged share of detected events is 6.4%; latency: min 5 s, median 52 s, max 104 s.
- For latency on the other methods, see `data/baselines/method_metrics.csv`; lathe `global_zscore` detected EV017 only at 178 s and detected EV018 at 3 s; lathe `robust_mad` detected EV018 at 3 s.
- `normal_regime_change` rows have a higher false-positive rate than normal rows for every method on both machines (for example, router `global_zscore`: 0.3200 vs 0.1237; lathe `rolling_robust`: 0.1833 vs 0.0350). They are not anomalies in the annotation, but global thresholds often flag them because their sensor levels shift.

![Figure 1. Statistical baseline metrics by simulated machine](figures/phase3_method_metrics.svg)

![Figure 2. Evaluation event detection by method and fault type](figures/phase3_event_detection.svg)

### 3.2 Threshold sensitivity (training-only calibration)

All thresholds in this table were recalculated from training scores at the stated training alarm budget; no evaluation data or labels selected them. `TP`, `FP`, and confusion counts for each row are in `data/baselines/threshold_sensitivity.csv`.

| Machine | Method | Training budget | Flagged | Precision | Recall | F1 | FPR | Events detected | FP episodes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lathe | `global_zscore` | 1% | 144 | 1.000 | 0.147 | 0.257 | 0.0000 | 1 / 7 | 0 |
| Lathe | `global_zscore` | 2% | 149 | 1.000 | 0.153 | 0.265 | 0.0000 | 1 / 7 | 0 |
| Lathe | `global_zscore` | 5% | 294 | 0.571 | 0.172 | 0.264 | 0.0260 | 2 / 7 | 3 |
| Lathe | `global_zscore` | 10% | 527 | 0.391 | 0.211 | 0.274 | 0.0663 | 4 / 7 | 20 |
| Lathe | `robust_mad` | 1% | 144 | 1.000 | 0.147 | 0.257 | 0.0000 | 1 / 7 | 0 |
| Lathe | `robust_mad` | 2% | 149 | 1.000 | 0.153 | 0.265 | 0.0000 | 1 / 7 | 0 |
| Lathe | `robust_mad` | 5% | 172 | 0.907 | 0.160 | 0.272 | 0.0033 | 1 / 7 | 13 |
| Lathe | `robust_mad` | 10% | 434 | 0.465 | 0.207 | 0.286 | 0.0479 | 6 / 7 | 31 |
| Lathe | `rolling_robust` | 1% | 65 | 0.338 | 0.023 | 0.042 | 0.0089 | 5 / 7 | 12 |
| Lathe | `rolling_robust` | 2% | 106 | 0.311 | 0.034 | 0.061 | 0.0151 | 6 / 7 | 21 |
| Lathe | `rolling_robust` | 5% | 255 | 0.231 | 0.060 | 0.096 | 0.0405 | 6 / 7 | 70 |
| Lathe | `rolling_robust` | 10% | 488 | 0.227 | 0.114 | 0.152 | 0.0779 | 7 / 7 | 105 |
| Router | `global_zscore` | 1% | 606 | 0.620 | 0.369 | 0.462 | 0.0434 | 7 / 8 | 15 |
| Router | `global_zscore` | 2% | 800 | 0.540 | 0.424 | 0.475 | 0.0694 | 7 / 8 | 21 |
| Router | `global_zscore` | 5% | 1,233 | 0.432 | 0.523 | 0.473 | 0.1320 | 7 / 8 | 35 |
| Router | `global_zscore` | 10% | 1,777 | 0.344 | 0.600 | 0.438 | 0.2197 | 8 / 8 | 42 |
| Router | `robust_mad` | 1% | 482 | 0.685 | 0.324 | 0.439 | 0.0287 | 6 / 8 | 11 |
| Router | `robust_mad` | 2% | 634 | 0.603 | 0.375 | 0.462 | 0.0475 | 6 / 8 | 14 |
| Router | `robust_mad` | 5% | 1,114 | 0.455 | 0.497 | 0.475 | 0.1145 | 7 / 8 | 35 |
| Router | `robust_mad` | 10% | 1,643 | 0.360 | 0.580 | 0.445 | 0.1982 | 8 / 8 | 44 |
| Router | `rolling_robust` | 1% | 31 | 0.290 | 0.009 | 0.017 | 0.0041 | 1 / 8 | 3 |
| Router | `rolling_robust` | 2% | 45 | 0.289 | 0.013 | 0.024 | 0.0060 | 2 / 8 | 5 |
| Router | `rolling_robust` | 5% | 219 | 0.233 | 0.050 | 0.082 | 0.0317 | 7 / 8 | 45 |
| Router | `rolling_robust` | 10% | 507 | 0.205 | 0.102 | 0.136 | 0.0760 | 8 / 8 | 100 |

### 3.3 Observed comparison

- **Lathe global methods:** the simple z-score baseline and robust median/MAD behave similarly on row-level F1 (0.264 vs 0.272), but the robust method cuts false-positive rows from 126 to 16 and FPR from 0.0260 to 0.0033. It still detects only 1/7 events (EV018, increased vibration) because most lathe event profiles do not exceed the global threshold. The simple baseline also detects EV017 (temperature anomaly) with only 16 flagged samples out of 209 and a 178 s delay.
- **Lathe rolling method:** it detects 6/7 events, including both temperature anomalies, both vibration events, the multi-sensor event, and one of two increased-current events. But only a small part of each event is flagged (median 5.3% of detected-event samples), so row recall is 0.060 and precision is 0.231; it produces 70 false-positive episodes across 19 of 20 evaluation sessions. It behaves like an onset/change detector, not a sustained-event classifier.
- **Router global methods:** both detect 7/8 events and have similar F1 (0.473 and 0.475), with the robust method slightly reducing FP rows (607 vs 700) and FPR (0.1145 vs 0.1320). Both have high false-positive rates because many normal or regime-change rows lie outside the training-derived global thresholds. `global_zscore` flags 19.50% of evaluation rows.
- **Router rolling method:** it also detects 7/8 events, has the lowest router FPR (0.0317) and fewest FP rows (168) of the router methods, but row recall is 0.050 and F1 is 0.082 because it flags only 0.7-11.0% of samples inside detected events. Its median detection latency is 52 s, versus 18 s for the global methods.
- **Across machines:** the methods behave differently on the two simulated machines. Router global/robust row recall is about 0.50-0.52, while lathe row recall is about 0.16-0.17. Rolling event recall is high on both (6/7 and 7/8), but lathe rolling has more FP episodes (70 vs 45) and lower precision (0.231 vs 0.233 is similar; row F1 0.096 vs 0.082). These are properties of this synthetic dataset, not evidence about physical machines.
- **Best F1 by machine:** lathe `robust_mad` (0.272, tied close with `global_zscore` 0.264); router `robust_mad` (0.475, effectively tied with `global_zscore` 0.473). No method reaches F1 above 0.50 on either machine.

## 4. False positives and missed detections

### 4.1 False positives

| Machine | Method | FP rows | FP episodes | Sessions with any FP | Max rows; longest duration | Normal FP rate | Regime FP rate | Main non-active triggered sensors (row counts) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Lathe | `global_zscore` | 126 | 3 | 3 / 20 | 115 rows / 139 s (session 22) | 0.0208 | 0.1611 | `operating_load` 115, `temperature` 9, `current` 2 |
| Lathe | `robust_mad` | 16 | 13 | 4 / 20 | 2 rows / 7 s | 0.0032 | 0.0056 | `vibration` 13, `operating_load` 3 |
| Lathe | `rolling_robust` | 196 | 70 | 19 / 20 | 14 rows; 24 s | 0.0350 | 0.1833 | `spindle_speed` 79, `temperature` 67, `operating_load` 35, `current` 16, `vibration` 4 |
| Router | `global_zscore` | 700 | 35 | 13 / 22 | 180 rows / 227 s (session 24) | 0.1237 | 0.3200 | `current` 528, `temperature` 165, `vibration` 15, `operating_load` 12 |
| Router | `robust_mad` | 607 | 35 | 13 / 22 | 173 rows; 225 s (session 24) | 0.1059 | 0.3067 | `current` 403, `temperature` 252, `vibration` 15 |
| Router | `rolling_robust` | 168 | 45 | 17 / 22 | 15 rows; 21 s | 0.0301 | 0.0667 | `spindle_speed` 97, `temperature` 49, `operating_load` 21, `current` 4, `vibration` 1 |

Sensor counts are row-sensor incidences: one flagged row can trigger more than one sensor. Complete counts are in `data/baselines/sensor_flag_counts.csv`. The FP episode list is in `data/baselines/false_positive_episodes.csv`.

What these numbers show:

- **Lathe global false positives are few episodes but large.** 115 of the 126 FP rows are in one 115-row episode in session 22 (no event), driven by `operating_load`. Nine other FP rows are tied to `temperature` and two to `current`. Evaluation session 22 is a normal operating-level session whose load level lies outside the global training threshold.
- **Lathe robust false positives are tiny but frequent.** The 16 FP rows split into 13 episodes (maximum 2 rows / 7 s), so a smaller FP count does not mean fewer false-alarm episodes. Its false-positive rate is 0.0032 on normal rows and 0.0056 on regime-change rows.
- **Lathe rolling false positives are spread across sessions and sensors.** 70 episodes occur in 19 of 20 evaluation sessions, with `spindle_speed` and `temperature` the main non-active triggers. The rolling method responds to local level changes, so normal changes in smooth sensors create short false alarms.
- **Router global/robust false positives are dominated by long episodes in event-free sessions.** Session 24 (no event) produces a 180-row episode for `global_zscore` and a 173-row episode for `robust_mad`. `current` and `temperature` drive most non-active flags, and static methods flag 32.0% / 30.7% of regime-change rows versus 12.4% / 10.6% of normal rows.
- **Router rolling false positives are shorter but more numerous than its detection footprint.** 168 FP rows form 45 episodes; `spindle_speed` contributes 97 non-active flagged rows and `temperature` 49. Only 15 of 225 regime-change rows are flagged (6.7%).
- **`normal_regime_change` is a distinct source of false positives.** Every method has a higher false-positive rate on `normal_regime_change` rows than on normal rows; the smallest difference is lathe `robust_mad` (1/180 = 0.0056 vs 15/4,661 = 0.0032). This supports keeping `normal_regime_change` separate from both normal and active-anomaly rows.

### 4.2 Missed events

Evaluation events: 7 lathe, 8 router (15 total).

| Machine | Method | Detected / total | Missed evaluation events |
|---|---|---:|---|
| Lathe | `global_zscore` | 2 / 7 | EV013 (`increased_vibration`), EV014 (`temperature_anomaly`), EV015 (`multi_sensor_fault`), EV016 (`increased_current`), EV019 (`increased_current`) |
| Lathe | `robust_mad` | 1 / 7 | EV013, EV014, EV015, EV016, EV017 (`temperature_anomaly`), EV019 |
| Lathe | `rolling_robust` | 6 / 7 | EV016 (`increased_current`) |
| Router | `global_zscore` | 7 / 8 | EV015 (`temperature_anomaly`) |
| Router | `robust_mad` | 7 / 8 | EV015 (`temperature_anomaly`) |
| Router | `rolling_robust` | 7 / 8 | EV015 (`temperature_anomaly`) |

Why the events were missed:

- **Router EV015 (`temperature_anomaly`, session 36, 122 samples, no overlap):** missed by all three methods. Its maximum `global_zscore` is 2.35 against a threshold of 2.368, and its maximum `robust_mad` score is 2.43 against a threshold of 2.434. This is a near-boundary miss, not an abrupt failure. Its rolling score never sustained an above-threshold excursion.
- **Lathe EV013 and EV014 (session 21, both overlap 128 of their samples):** missed by both static methods. Maximum static scores for those rows are about 2.36 (`temperature`) and 2.47 (`vibration`), below the lathe thresholds 2.74 and 2.87. The rolling method detects EV014 at 32 s latency and EV013 at 54 s, with 5.8% and 4.2% of samples flagged.
- **Lathe EV015 and EV016 (session 24, multi-sensor / increased current, overlap 121 samples):** missed by both static methods; rolling detects EV015 at 3 s latency but misses EV016. Their event-mean shifts are modest relative to the global spread; for example EV016 has event means `current` 11.06 and `temperature` 43.81, but row-level scores stay below the global thresholds.
- **Lathe EV019 (`increased_current`, session 31):** missed by static methods; rolling detects it at 75 s latency with 21/159 samples flagged.
- **Lathe EV017 (`temperature_anomaly`, session 25):** missed by `robust_mad` (maximum score 2.86 just below 2.866); `global_zscore` flags 16/209 samples only after 178 s; rolling flags 10/209 starting at 0 s latency.
- **Lathe EV018 (`increased_vibration`, session 30):** detected by all methods; static methods flag 152/179 (84.9%) and 156/179 (87.2%), while rolling flags 11/179 (6.1%) at 3 s latency.

### 4.3 Detection by fault type

Cells are `detected events / evaluation events`; event detection needs at least one flagged sample.

| Machine | Fault type | Events | `global_zscore` | `robust_mad` | `rolling_robust` |
|---|---|---:|---:|---:|---:|
| Lathe | `increased_vibration` | 2 | 1 / 2 | 1 / 2 | 2 / 2 |
| Lathe | `temperature_anomaly` | 2 | 1 / 2 | 0 / 2 | 2 / 2 |
| Lathe | `increased_current` | 2 | 0 / 2 | 0 / 2 | 1 / 2 |
| Lathe | `multi_sensor_fault` | 1 | 0 / 1 | 0 / 1 | 1 / 1 |
| Router | `increased_vibration` | 2 | 2 / 2 | 2 / 2 | 2 / 2 |
| Router | `temperature_anomaly` | 2 | 1 / 2 | 1 / 2 | 1 / 2 |
| Router | `increased_current` | 2 | 2 / 2 | 2 / 2 | 2 / 2 |
| Router | `multi_sensor_fault` | 2 | 2 / 2 | 2 / 2 | 2 / 2 |

On the lathe, static methods miss all `increased_current` events (0/2) and the only multi-sensor event, while rolling detects at least one event of every type. On the router, all methods have the same event-type coverage: they miss one of two temperature anomalies (EV015) and catch every other type. These are evaluation-split counts only; they do not establish general fault-type detection capability.

## 5. Important findings

All findings describe this simulated dataset only. They do not describe a real ShopSabre IS408, a real Hardinge lathe, WinCNC, or any physical machine.

### F1. Static thresholds are precise on the lathe but miss most lathe events, while both static methods perform better on the router

- **Measurements:** On the lathe, `global_zscore` has precision 0.571 and recall 0.172 (F1 0.264) with 2/7 events detected; `robust_mad` has precision 0.907 and recall 0.160 (F1 0.272) with 1/7 events detected. On the router, `global_zscore` has precision 0.432, recall 0.523, F1 0.473, and `robust_mad` has precision 0.455, recall 0.497, F1 0.475; both detect 7/8 events. The robust method reduces lathe FP rows from 126 to 16 and router FP rows from 700 to 607.
- **Interpretation:** Global thresholds catch rows whose sensor values lie far from the training center. On the lathe, many event rows lie inside the broad between-session spread, so only the largest excursion (EV018, increased vibration) is reliably caught by the static methods. The router events produce larger global-score excursions relative to the training distribution.
- **Limitations:** One chronological split; 7 lathe and 8 router evaluation events; synthetic labels; raw sensor scales and units are unknown; training includes unlabeled active rows. The comparison is specific to this dataset and does not show real-world detection performance.

### F2. The causal rolling method detects the start of events, not their interiors

- **Measurements:** `rolling_robust` detects 6/7 lathe events and 7/8 router events, but its row recall is 0.060 and 0.050, and its F1 is 0.096 and 0.082. The median share of samples flagged inside a detected event is 5.3% on the lathe and 6.4% on the router. Detection latency medians are 17.5 s and 52 s. It produces 70 and 45 false-positive episodes, spread over 19/20 and 17/22 evaluation sessions.
- **Interpretation:** A trailing 30 s reference adapts to a sustained event after roughly one window, so only the change at the start (and sometimes the recovery) stands out. Event-level recall counts a single flagged sample as a detected event, while row-level recall shows that most event rows are not flagged. The two views answer different questions and must be reported together.
- **Limitations:** The 30 s window, 10-sample minimum history, and 10 s episode-merge gap are fixed design choices. Events last 79-236 s, much longer than the window. Rolling scores use prior evaluation samples as an online reference; they are causal but still differ from a model that has only training inputs. A larger window, a different trend model, or a session-level reference would change these numbers.

### F3. False alarms cluster into episodes, and row counts can hide large sustained episodes

- **Measurements:** Lathe `global_zscore` has 126 FP rows but only 3 episodes, because one episode in session 22 (no event) contains 115 rows over 139 s, driven by `operating_load`. Lathe `robust_mad` has 16 FP rows but 13 episodes (maximum 2 rows; 7 s). Router `global_zscore` and `robust_mad` each have 35 FP episodes, with long event-free episodes in session 24 (180 rows / 227 s and 173 rows / 225 s). Router `rolling_robust` has 168 FP rows in 45 episodes (maximum 15 rows; 21 s).
- **Interpretation:** The row-level FP count, FPR, and F1 weight long alarms heavily. Episode counts show how often a user would receive a separate alarm. The robust method's smaller FP row count on the lathe comes with more short episodes, not fewer alarm events. Global false alarms often reflect whole-session level differences, while rolling false alarms are shorter local fluctuations.
- **Limitations:** The 10 s merge gap is a reporting convention, not a validated alerting policy. Episode counts are descriptive and do not account for operator cost, recovery time, or event severity.

### F4. `normal_regime_change` is a separate source of alarms and must stay distinct from normal and anomaly rows

- **Measurements:** Evaluation contains 180 lathe and 225 router `normal_regime_change` rows, all inactive. Their false-positive rates exceed the normal-row rates for every method: lathe 0.1611 vs 0.0208 (`global_zscore`), 0.0056 vs 0.0032 (`robust_mad`), 0.1833 vs 0.0350 (`rolling_robust`); router 0.3200 vs 0.1237, 0.3067 vs 0.1059, 0.0667 vs 0.0301.
- **Interpretation:** These rows shift sensor levels without an active event. Global methods often treat the shifted level as unusual; rolling methods can flag the transitions. Treating `normal_regime_change` as normal would hide this behavior, and treating it as an anomaly would inflate the positive count. Reporting it separately is necessary.
- **Limitations:** The purpose and definition of `normal_regime_change` are undocumented, and only one chronological split was evaluated. The label is an annotation, not a confirmed physical state.

### F5. Training-only threshold calibration includes unlabeled active rows and depends strongly on the alarm budget

- **Measurements:** Training sessions contain 1,476/6,182 active rows (23.88%) on the lathe and 869/5,677 (15.31%) on the router. Labels were not used to filter them. At the 5% threshold, the post-fitting diagnostic (Section 2.4) shows that the flagged training set is method-dependent: lathe `robust_mad` flags 304/310 active-event rows (98.1% of flagged rows), while lathe `rolling_robust` flags 177/310 normal (57.1%) and 17/310 `normal_regime_change` (5.5%) rows; router `rolling_robust` flags 191/284 normal (67.3%) and 46/284 `normal_regime_change` (16.2%) rows, with 47/284 active-event rows (16.5%). At a 1% training alarm budget, router `rolling_robust` detects 1/8 events (F1 0.017, FPR 0.0041); at 2% it detects 2/8; at 5% it detects 7/8 (F1 0.082, FPR 0.0317); at 10% it detects 8/8 (F1 0.136, FPR 0.0760). On the lathe, rolling event recall is 5/7 at 1%, 6/7 at 2% and 5%, and 7/7 at 10%. Static methods show the same direction: for example, lathe `robust_mad` goes from 0 FP rows at 1-2% to 16 at 5% and 232 at 10%, while its event count rises from 1/7 to 6/7.
- **Interpretation:** The fixed 5% training budget is spent on different row types by machine and method. `robust_mad` on the lathe flags mostly active-event rows, while both `rolling_robust` models flag mostly non-active rows. Active-event rows remain in the training score distribution and may influence the training-derived threshold. The post-fitting diagnostic shows which categories make up the flagged training rows, but does not establish how much active rows influence the threshold. Raising the budget improves event coverage at a fast-growing false-positive cost. The operating point is a design decision, not a property of the data.
- **Limitations:** The 5% budget is a reporting choice; sensitivity covers only four budgets. Training labels were not used for fitting by requirement, which prevents filtering active rows from calibration. The Section 2.4 diagnostic is post-fitting and descriptive; no label-filtered variant was fitted or evaluated, and no alternative unsupervised calibration was evaluated. A different trimming rule or pre-labeled training set could give different thresholds; this was not tested.

### F6. Missed events are usually near the threshold or weak relative to global spread, and no method wins on all measures

- **Measurements:** Router EV015 (`temperature_anomaly`, session 36, 122 samples) is missed by all three methods; its maximum static scores are 2.35 (`global_zscore`, threshold 2.368) and 2.43 (`robust_mad`, threshold 2.434). Lathe EV017 is missed by `robust_mad` with maximum score 2.86 against threshold 2.866, and detected by `global_zscore` only after 178 s (16/209 samples). Lathe static methods miss all `increased_current` events; rolling catches one of two. No method has both the best F1 and the best event recall on both machines.
- **Interpretation:** Row-level score thresholds are near the boundary for several events, and a maximum-over-sensors score does not explicitly model joint shifts across several sensors. `rolling_robust` improves event-start coverage but loses row precision and adds false episodes; static methods are more row-precise but miss short or moderate shifts. Selection should depend on whether the use case values complete event coverage, precise row labeling, or low alarm burden.
- **Limitations:** Only 15 evaluation events, four fault-type labels, and one simulated dataset. The boundary observations are dataset-specific; no uncertainty intervals or significance tests were computed. Overlapping events can be counted in two event recalls while contributing one row.

## 6. Limitations and scientific caveats

- **Simulated data only.** Every result is a property of the seed-42 synthetic dataset. Nothing here shows that a method would detect real ShopSabre IS408, WinCNC, Hardinge, or other machine faults, and no claim of real-world predictive-maintenance capability is made.
- **Synthetic labels are annotations, not confirmed faults.** Events, fault types, `condition_label`, and `normal_regime_change` come from the simulator. Their definitions and generator code are absent. Labels were used for evaluation, split reporting, and the post-fitting diagnostic in Section 2.4, never for fitting, filtering, scoring, or threshold selection.
- **Unknown units and valid ranges.** Sensor columns are stored decimals with undocumented units and possible machine-specific scales. All parameters, scores, and thresholds are per-machine and cannot be compared as physical quantities or transferred between machines.
- **Unlabeled anomalies in training.** The rule against using labels to fit means active rows stay in the training data (23.88% of lathe training rows; 15.31% of router training rows). Training quantiles therefore combine normal and active-like scores. The Section 2.4 diagnostic quantifies the label mix of flagged training rows at 5%: for example, 304/310 lathe `robust_mad` flagged rows are active-event rows, while 194/310 lathe `rolling_robust` flagged rows are non-active. This diagnostic is descriptive: it does not establish how much active rows influence the threshold or what a label-filtered threshold would produce; no label-filtered training variant was evaluated.
- **Single chronological holdout.** Only one split (first half of sessions vs second half) was evaluated. There is no cross-validation, no repeated holdout, and no confidence interval or p-value. With 7 lathe and 8 router evaluation events, one event changes event recall by about 0.13-0.14.
- **Short event count and fault-type imbalance.** Evaluation has 7 lathe events (4 fault types; only 1 multi-sensor event) and 8 router events. Per-type results are sparse and descriptive.
- **Overlapping events.** Event detection counts a flagged overlap row for both active events. The per-event table reports overlap sample counts so this is visible. Row-level precision, recall, F1, and FPR count each row once.
- **Consecutive-row correlation.** At 1 Hz, neighboring rows are highly correlated. Row-level TP/FP/FN counts, precision, recall, F1, and FPR treat rows as units and can be dominated by long episodes; they are not independent evidence. Event-level recall and false-positive episodes are reported to reduce this distortion, but they are also simple descriptive counts.
- **Rolling-method scope.** The rolling reference uses only prior samples in the same session, resets at gaps, and has a 30 s window with a 10-sample minimum. Events last 79-236 s, so the method is an onset/change detector rather than a whole-event detector. The first 10 samples of each session use training fallback parameters.
- **Simple univariate aggregation.** The score is the maximum absolute deviation over sensors; no sensor interaction, correlation, or multivariate distance is modeled. A multi-sensor event can be missed when each individual sensor stays near its threshold.
- **`normal_regime_change` semantics.** It is treated as a non-active evaluation negative (not an anomaly), with separate false-positive rates. Its purpose is undocumented; the higher false-positive rates on these rows remain an open data-meaning question.
- **Unusual stored values.** The 319 `operating_load > 1.0` rows and 4 zero-vibration rows remain in the data, as in Phase 1 and Phase 2. They were not cleaned or removed and can influence fitted centers, scales, scores, and thresholds.
- **No causal or operational claim.** No hypothesis tests, confidence intervals, alert-cost model, or causal analysis was performed. The work does not include machine learning, a dashboard, a live machine connection, or controller changes.

## 7. Commands to reproduce the analysis

Run from the repository root. Python 3.11+; no third-party packages are required.

```bash
# 1. Phase 1: verify or regenerate processed outputs (existing outputs can be reused)
python -m machine_intelligence run

# 2. Phase 3: fit baselines on training sessions, evaluate later sessions, write outputs and figures
python -m machine_intelligence baselines

# 3. Phase 3 tests only (25 tests)
python -m unittest tests.test_baselines tests.test_baseline_outputs tests.test_full_dataset_phase3 -v

# 4. All Phase 1, Phase 2, and Phase 3 tests
python -m unittest discover -s tests -t . -v
```

Optional arguments for `baselines`:

```bash
python -m machine_intelligence baselines \
  --processed-dir data/processed \
  --output-dir data/baselines \
  --figures-dir reports/figures
```

The command verifies processed-file checksums and session/event integrity before calculating. A missing or tampered processed file stops it with exit code 1 and a clear `BASELINE ERROR` message.

What the command writes:

| Path | Content | Git status |
|---|---|---|
| `data/baselines/phase3_summary.json` | Complete numeric results: definitions, split, models, thresholds, training diagnostic, metrics, per-event detection, false-positive episodes, sensor counts, sensitivity | Ignored |
| `data/baselines/split_sessions.csv` | All 82 sessions with split label and counts | Ignored |
| `data/baselines/baseline_models.csv` | Per-machine, per-method, per-sensor training location and scale | Ignored |
| `data/baselines/baseline_thresholds.csv` | Primary per-machine, per-method thresholds and training alarm counts | Ignored |
| `data/baselines/training_flag_diagnostic.csv` | Post-fitting 5% training-threshold composition by machine and method (6 rows) | Ignored |
| `data/baselines/method_metrics.csv` | Primary row-level, event-level, false-positive, and normal/regime metrics (6 rows) | Ignored |
| `data/baselines/sensor_flag_counts.csv` | Flagged-row incidences by sensor, method, machine, and active status | Ignored |
| `data/baselines/per_event_detection.csv` | Detection, flagged sample count/share, and latency for 15 evaluation events x 3 methods (45 rows) | Ignored |
| `data/baselines/false_positive_episodes.csv` | 201 false-positive episodes with session, time span, and row count | Ignored |
| `data/baselines/threshold_sensitivity.csv` | Metrics at 1%, 2%, 5%, and 10% training alarm budgets (24 rows) | Ignored |
| `data/baselines/evaluation_flags.csv` | All 12,141 evaluation rows with sensor values, per-method scores, flags, and triggered sensors | Ignored |
| `reports/figures/phase3_method_metrics.svg` | Figure 1: metric comparison by machine and method | Tracked report artefact |
| `reports/figures/phase3_event_detection.svg` | Figure 2: event detection and flagged-sample share by method | Tracked report artefact |
| `data/baselines/.gitkeep` | Keeps the ignored output folder present in Git | Tracked placeholder (untracked until committed) |

Reproducibility checks performed:

- The raw CSV is never opened by Phase 3 code; its SHA-256 was rechecked after all tests and analysis and is still `d8d5c2eb897068d913ab956172308b685a3df4626f7fb0f2468b4afa4f50d65f`.
- Phase 1 processed outputs were verified by checksum and were not modified. SHA-256 checksums of all Phase 1 processed outputs and Phase 2 analysis outputs matched before and after the Phase 3 rerun and tests.
- Repeated `baselines` runs on the full simulated processed dataset produced byte-identical JSON, CSV, and SVG files; a fresh run also matched all generated repository outputs byte for byte.
- The SVG figures are plain deterministic SVG and were inspected after rendering in headless Chrome.

## 8. Tests performed and their results

Full test suite command:

```bash
python -m unittest discover -s tests -t . -v
```

**Result:** 93 tests passed, 0 failures, 0 errors. This includes all 68 Phase 1/2 tests plus 25 Phase 3 tests (22 from the original Phase 3 scope and 3 new tests for the training diagnostic).

| Test file | New tests | What was checked |
|---|---:|---|
| `tests/test_baselines.py` | 13 | Chronological session split; session blocks and gap resets; fitting and scoring use sensor values only; causal rolling scores do not use future samples or prior-session values; threshold calibration reports actual training rate; row-level confusion metrics and undefined cases; false-positive episode merging (10 s gap, session boundary, active rows excluded); event detection with overlap and latency; `normal` vs `normal_regime_change` separation; event crossing the split raised an error; training-threshold diagnostic counts, percentages, zero-flag and invalid-label cases; changing training labels only leaves models, thresholds, scores, flags, and evaluation results unchanged while the diagnostic may change (and changes in this test); changing evaluation labels leaves models, thresholds, evaluation scores, and evaluation flags unchanged while evaluation active labels and the active-row count change (evaluation metrics are not asserted unchanged); changing evaluation sensor values leaves training models and thresholds unchanged. |
| `tests/test_baseline_outputs.py` | 4 | End-to-end output files on a small processed fixture; JSON matches returned summary; CSV row counts including the training diagnostic and its category totals; SVG XML validity and no `NaN`; raw and processed inputs unchanged; byte-identical repeat runs; missing and tampered processed inputs rejected; CLI success and failure exit codes/messages. |
| `tests/test_full_dataset_phase3.py` | 8 | Full 24,000-row simulated processed dataset: raw SHA-256 unchanged; split counts and session IDs including 19 training + 15 evaluation = 34 events; per-machine thresholds and training flag counts; primary metrics for all six machine/method combinations; training-threshold diagnostic expected composition for all six combinations; missed event IDs; normal vs regime-change false positives; output file and row counts (45 per-event rows, 201 false-positive episodes, 82 split sessions, 24 sensitivity rows, 6 training-diagnostic rows, 12,141 evaluation-flag rows); SVG validity; 15 of 34 evaluation events; sensitivity rows match primary metrics at 5%. Full-dataset tests skip automatically only when the Git-ignored raw CSV is absent. |

Additional checks performed:

- Full-dataset determinism: two independent `run_baselines` runs produced byte-identical JSON, CSV, and SVG files; the repository outputs matched a fresh run for all generated files.
- Raw CSV SHA-256 after all runs and tests: `d8d5c2eb897068d913ab956172308b685a3df4626f7fb0f2468b4afa4f50d65f` (unchanged).
- SHA-256 checksums for all Phase 1 processed outputs and all Phase 2 analysis outputs were identical before and after the Phase 3 rerun and tests.
- Both Phase 3 SVG figures were rendered in headless Chrome and visually inspected for clipped labels, overlapping text, and missing data.
- Phase 1 and Phase 2 tests still pass without modification.

## 9. Files created or modified

### Created

| Path | Purpose |
|---|---|
| `machine_intelligence/baselines.py` | Phase 3 split, per-machine fitting, three detection methods, causal rolling scores, threshold calibration, post-fitting training-threshold diagnostic, event/episode evaluation, summary builder |
| `machine_intelligence/baseline_analysis.py` | Phase 3 runner and JSON/CSV writers, including `training_flag_diagnostic.csv` |
| `machine_intelligence/baseline_charts.py` | Deterministic SVG figures for Phase 3 |
| `tests/test_baselines.py` | Unit tests for methods, split, events, episodes, metrics, leakage, and the training-threshold diagnostic |
| `tests/test_baseline_outputs.py` | End-to-end output, determinism, error handling, and CLI tests, including the diagnostic CSV |
| `tests/test_full_dataset_phase3.py` | Full-dataset checks on the simulated processed data, including count reconciliation and the training diagnostic |
| `reports/phase3_statistical_baselines.md` | This report |
| `reports/figures/phase3_method_metrics.svg` | Figure 1 |
| `reports/figures/phase3_event_detection.svg` | Figure 2 |
| `data/baselines/.gitkeep` | Placeholder for the Git-ignored Phase 3 output folder |

### Modified

| Path | Change |
|---|---|
| `machine_intelligence/cli.py` | Added the `baselines` subcommand with `--processed-dir`, `--output-dir`, and `--figures-dir`; updated CLI description; added summary output and error handling |
| `.gitignore` | Added `data/baselines/*` and `!data/baselines/.gitkeep` |
| `README.md` | Updated Current Stage to Phase 3; added the Phase 3 section, command, report link, and figure links; added diagnostic and label-use wording |

### Generated but Git-ignored

`data/baselines/phase3_summary.json`, `split_sessions.csv`, `baseline_models.csv`, `baseline_thresholds.csv`, `training_flag_diagnostic.csv`, `method_metrics.csv`, `sensor_flag_counts.csv`, `per_event_detection.csv`, `false_positive_episodes.csv`, `threshold_sensitivity.csv`, and `evaluation_flags.csv`.

### Not modified

- `data/raw/event_simulated_seed42.csv` (SHA-256 unchanged).
- Phase 1 processed outputs in `data/processed/` (SHA-256 unchanged before and after).
- Phase 1 or Phase 2 source code, tests, reports, or figures.
- Phase 2 outputs in `data/analysis/` (still Git-ignored; SHA-256 unchanged before and after).
- `docs/data_dictionary.md`, `docs/data_pipeline.md`, `docs/data_sources.md`, `docs/safety_and_permissions.md`, `pyproject.toml`.

No commit or push was made. All Phase 3 changes are uncommitted in the working tree.

## 10. Phase 3 completion summary

**Completed for the stated Phase 3 scope:**

- Implemented three transparent per-machine statistical baseline methods: a simple global z-score baseline, a robust median/MAD method, and a causal 30 s rolling robust method.
- Established a chronological session-level 50/50 training/evaluation split per machine with no session splitting and no event crossing the split.
- Built thresholds from training scores only, reported sensitivity at 1%, 2%, 5%, and 10% training alarm budgets, and used synthetic labels only for evaluation and the post-fitting training-threshold diagnostic; labels never entered fitting or threshold selection.
- Reported row-level precision, recall, F1, false-positive rate, flagged-record counts, confusion counts, event-level detection/recall, detection latency, false-positive episodes, and normal vs `normal_regime_change` false positives.
- Added a post-fitting diagnostic of training rows flagged at the fixed 5% threshold by active-event, normal, and `normal_regime_change` category. For example, 304/310 flagged lathe `robust_mad` training rows are active-event rows, while 194/310 flagged lathe `rolling_robust` rows and 237/284 flagged router `rolling_robust` rows are non-active.
- Documented false positives and missed detections by machine, method, event, and fault type, including overlap and consecutive-row effects.
- Added the `baselines` CLI command, ten CSV outputs, the JSON summary, and two SVG figures.
- Added automated tests for methods, evaluation logic, leakage prevention, training-diagnostic counts and invariance, outputs, determinism, CLI behavior, and the full simulated processed dataset.
- Left the raw CSV and Phase 1/2 outputs untouched. No machine learning, dashboard, controller connection, or Phase 4 work was started.

**Test results:** 25 Phase 3 tests passed; full suite: 93 tests passed, 0 failures, 0 errors. Full-dataset outputs are deterministic, and the raw SHA-256 and Phase 1/2 output checksums are unchanged.

**Unresolved / open items:**

- Sensor units, valid ranges, and physical meanings are still undocumented; all results describe stored synthetic values only.
- Event and `normal_regime_change` definitions, overlap label rules, and generator/seed provenance remain unconfirmed.
- Training sessions contain active rows because labels cannot be used for fitting. Active-event rows remain in the training score distribution and may influence the training-derived thresholds. The post-fitting diagnostic describes the label mix of flagged training rows, but it does not establish how much active rows influence the thresholds; no label-filtered variant was fitted or evaluated, and no alternative unsupervised calibration was evaluated.
- One chronological split with only 15 evaluation events limits precision; no repeated holdout, cross-validation, confidence intervals, or significance tests were done.
- Simple max-over-sensors scoring does not model joint sensor relationships; multi-sensor patterns and near-threshold events can be missed.
- Detection performance on this simulated dataset does not establish real-world predictive-maintenance capability or behavior on a physical ShopSabre IS408.
- Phase 4 has not started. Waiting for review and approval.
