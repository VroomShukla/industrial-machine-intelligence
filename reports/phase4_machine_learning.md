# Phase 4 — Machine Learning

- Report date: 2026-12-30
- Status: **Phase 4 implementation complete for the stated scope.** Phase 3 is unchanged and remains the fixed reference. No commit or push was made.
- Dataset: `data/raw/event_simulated_seed42.csv`
- Raw file SHA-256 (unchanged): `d8d5c2eb897068d913ab956172308b685a3df4626f7fb0f2468b4afa4f50d65f`
- Data status: **simulated data**, not real ShopSabre, WinCNC, or Hardinge telemetry.
- Analysis inputs: Phase 1 processed outputs in `data/processed/` (SHA-256 verified against `manifest.json` before use).
- Optional dependencies: Python 3.14.10, NumPy 2.6.0, scikit-learn 1.10.0 (pinned in `requirements-phase4.txt`). Phases 1-3 remain standard-library only.
- Primary operating point: threshold at the 95th percentile of training scores (5% training alarm budget), identical to Phase 3; 1%, 2%, and 10% budgets are reported as sensitivity checks.

**Main result:** All numbers describe this synthetic dataset only. On the unchanged Phase 3 chronological split and training-only threshold rule, PCA reconstruction was the strongest Phase 4 ML method on row-level precision and F1 for both simulated machines: lathe precision 0.885 and F1 0.363 (4/7 events), router precision 0.702 and F1 0.471 (7/8 events). On the router, PCA met the predefined strict-improvement rule against Phase 3 `rolling_robust` (precision 0.702 vs 0.233, F1 0.471 vs 0.082, event recall 0.875 = 0.875, FPR 0.0290 vs 0.0317, FP episodes 32 vs 45). That was the only strict improvement among the 18 ML-vs-Phase-3 comparisons; all other outcomes were trade-offs. Isolation Forest and kNN achieved high event recall (7/7 lathe events, 7/8 router events) but flagged mostly non-active rows at the 5% budget and produced low precision/F1 and many false-positive episodes. Training-only thresholds were calibrated from unlabeled training rows; synthetic labels were used only for evaluation and the post-fitting training-row diagnostic in Section 3.5.

## 1. Methods implemented and why

### 1.1 Data flow and integrity

```text
data/processed/samples/<machine_id>.jsonl -+
data/processed/sessions.csv ---------------+--> machine_intelligence.ml
data/processed/manifest.json --------------+      |
                                                   +--> data/ml/phase4_summary.json + 9 CSV tables
                                                   +--> reports/figures/phase4_*.svg
data/baselines/* (read-only reference) ----------+
```

`load_processed()` from Phase 2 verifies every processed-file SHA-256, the session blocks, the active rule, and the manifest row counts. Phase 4 checks that no event crosses the training/evaluation split. The raw CSV is never opened by the Phase 4 code, and the Phase 1 pipeline and Phase 3 outputs are not rebuilt or modified.

Phase 4 is exposed through the new entry point `python -m machine_intelligence.ml`. Every existing Phase 1-3 source file, including `machine_intelligence/cli.py`, is unchanged. Phase 3 results are recomputed in memory with the unchanged `build_baseline_summary()` function for comparison; Phase 4 never writes under `data/baselines/`. The two simulated machines are processed independently; no feature, location, scale, model, score, or threshold is pooled across machines. Raw values are treated as stored decimals with undocumented units.

### 1.2 Fixed 10-feature design

One fixed feature set is defined before fitting; no feature subset is selected. It has ten features per machine: five current sensor levels and five causal local robust deviations.

| Feature | Block | Definition | Uses labels or event fields? |
|---|---|---|---|
| `spindle_speed`, `vibration`, `temperature`, `current`, `operating_load` | Level | Current reading of that sensor. | No |
| `local_spindle_speed`, `local_vibration`, `local_temperature`, `local_current`, `local_operating_load` | Local | Phase 3 causal rolling robust deviation for that sensor before Phase 3 takes the maximum over sensors: prior up to 30 samples of the same sensor in the same session, minimum 10 prior samples, training robust median/scale fallback, training robust scale if local MAD is zero. History resets at every session boundary. | No |

All 10 features are standardized separately per machine using the training median and `1.4826 x MAD` of that feature. A zero scale uses `1e-9`. The fallback parameters and the 10 locations/scales are fitted from training-session sensor rows only, frozen, and then applied to training and evaluation rows. Evaluation local deviations use prior samples in the same evaluation session only; they never use future samples, earlier sessions, or labels. No label, event ID, fault flag, anomaly label, session ID, or timestamp is used as a model feature.

Training feature scaling parameters (stored feature values; full precision in `data/ml/ml_scaling.csv`):

| Feature | Lathe median | Lathe scale | Router median | Router scale |
|---|---:|---:|---:|---:|
| `spindle_speed` | 1206.9828 | 709.7560 | 11209.9562 | 3542.0140 |
| `vibration` | 1.5923 | 0.5069 | 2.0545 | 0.6851 |
| `temperature` | 36.4349 | 7.0645 | 36.3724 | 5.7431 |
| `current` | 8.9159 | 1.8585 | 8.2335 | 1.2392 |
| `operating_load` | 0.6494 | 0.2195 | 0.5652 | 0.2176 |
| `local_spindle_speed` | 0.9932 | 0.8619 | 0.9397 | 0.8630 |
| `local_vibration` | 0.7515 | 0.6704 | 0.7421 | 0.6626 |
| `local_temperature` | 1.0177 | 0.8799 | 1.0144 | 0.8837 |
| `local_current` | 0.8346 | 0.7338 | 0.8241 | 0.7271 |
| `local_operating_load` | 0.9479 | 0.8124 | 0.9737 | 0.8136 |

### 1.3 Detection methods

| Method name | Score for one row (per machine) | How parameters are learned | Key fixed settings |
|---|---|---|---|
| `pca_reconstruction` | Sum of squared reconstruction residuals across the 10 scaled features, using the retained principal components. Higher = more anomalous. | Principal components fitted on training-session scaled features only. Retain the smallest number of components explaining at least 90% of training variance, capped below full rank (9 of 10 when all 10 components are available). | `svd_solver="full"`; variance threshold 0.90. Explanation: feature with the largest share of the squared reconstruction residual. |
| `isolation_forest` | `anomaly_score = -score_samples(X)`. Higher = greater abnormality. | Isolation forest fitted on training-session scaled features only; no labels, no `predict()` calls, and `contamination="auto"` is not used for flags. | 300 trees; `max_samples = min(256, n_train) = 256`; `max_features = 1.0`; `bootstrap = False`; `random_state = 42`; `n_jobs = 1`. No per-feature explanation is provided. |
| `knn_distance` | Mean exact Euclidean distance to the `k` nearest training rows in the scaled 10-feature space. Higher = more anomalous. | Training rows are stored as the reference set. Training scores use leave-one-out neighbors, excluding the row's own index; evaluation scores use the 10 nearest training rows. | `k_requested = 10`; `k_training = min(10, n_train - 1) = 10`; `k_evaluation = min(10, n_train) = 10`; exact brute-force search; uniform neighbor weights. Explanation: feature with the largest mean absolute gap to the selected neighbors. |

The three methods cover three different views of "unusual": failure to reconstruct joint sensor structure (PCA), isolation by random splits (Isolation Forest), and local distance from training examples (kNN). Computation runs in a single-threaded numeric context with fixed seeds and `n_jobs=1` for deterministic output. NumPy and scikit-learn are imported lazily; a missing dependency raises a clear `MLDependencyError` that names `requirements-phase4.txt` and keeps Phases 1-3 importable without those packages.

### 1.4 Thresholds and PCA retention

The threshold rule is exactly Phase 3's rule: for a training alarm rate `a`, `threshold = linear_interpolated_quantile(training_scores, 1 - a)`. Only training scores enter calibration, never evaluation scores or labels. The primary rate is `a = 0.05`; sensitivity checks use `a = 0.01, 0.02, 0.05, 0.10`. A row is flagged when `score > threshold` (strictly greater).

| Machine | Method | Threshold | Training flagged rows | Training flagged % |
|---|---|---:|---:|---:|
| Simulated lathe | `pca_reconstruction` | 3.3373 | 310 / 6,182 | 5.01 |
| Simulated lathe | `isolation_forest` | 0.5242 | 310 / 6,182 | 5.01 |
| Simulated lathe | `knn_distance` | 2.4466 | 310 / 6,182 | 5.01 |
| Simulated router | `pca_reconstruction` | 3.6656 | 284 / 5,677 | 5.00 |
| Simulated router | `isolation_forest` | 0.5287 | 284 / 5,677 | 5.00 |
| Simulated router | `knn_distance` | 2.5262 | 284 / 5,677 | 5.00 |

The actual training percentages differ slightly from exactly 5% because of linear-interpolated quantiles and ties, exactly as in Phase 3. Thresholds are machine- and method-specific scores, not sensor values, and are not comparable across machines or methods.

## 2. Training/evaluation split and leakage prevention

### 2.1 Split rule and counts

The split is exactly the unchanged Phase 3 chronological session split: for each machine, the first `floor(0.5 * session_count)` sessions in processed order form the training set and the remaining sessions form the evaluation set. A session is never divided, and the code raises an error if an event ID appears in both sets. Phase 4 compares every split field against the in-memory Phase 3 split and stops if any value differs.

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

Training has 12 lathe + 7 router = 19 distinct events; evaluation has 7 lathe + 8 router = 15 distinct events; together they cover all 34 distinct events. Split counts match Phase 3 exactly (`split.matches_phase3 = true`, and every machine matches).

### 2.2 Leakage prevention

1. **Split first.** The chronological session split is fixed by session order before any feature parameter, model parameter, or threshold is calculated.
2. **Features use sensors only.** `fit_feature_pipeline()` reads only the five sensor values of training rows. It never reads `condition_label`, `is_active`, `active_event_count`, active event IDs, fault types, or label flags. Local deviations are a fixed, causal function of prior sensor samples in the same session.
3. **Scale on training rows only.** The robust fallback, feature medians, and feature scaled MADs are fitted on training rows only. The frozen `FeaturePipeline` is applied unchanged to evaluation rows; evaluation sensors cannot alter training scaling.
4. **Fit on training rows only.** All three ML models are fitted on training-session scaled features. Evaluation rows are transformed and scored only after the feature pipeline, model, and threshold are fixed.
5. **Thresholds from training scores only.** Training scores are calculated for training rows (kNN uses leave-one-out self-exclusion). The threshold is the quantile of those scores at `1 - train_alarm_rate`; evaluation scores and labels never enter threshold selection. Sensitivity thresholds also use training scores only.
6. **Labels do not enter fitting or threshold selection.** `active_event_count > 0` (equivalently processed `is_active`) is the evaluation positive. Labels are used for evaluation metrics, per-event evaluation, and the post-fitting training-row diagnostic only. Training sessions keep their active-event rows because labels are not used to filter them.
7. **Automated leakage checks.** Tests verify that changing training labels only leaves features, models, thresholds, scores, flags, and evaluation metrics unchanged while the post-fitting training diagnostic may change (and changes); changing evaluation labels leaves training models, thresholds, and evaluation scores/flags unchanged; changing evaluation sensors leaves training models and thresholds unchanged; changing evaluation sensors does not change the frozen training feature pipeline; local features are causal and reset at session boundaries; feature construction reads only allowed sensor fields; and an event crossing the split raises an error.

### 2.3 Evaluation definitions and event handling

All evaluation definitions are exactly Phase 3's definitions, applied to the Phase 4 flags:

| Term | Definition used in Phase 4 (unchanged from Phase 3) |
|---|---|
| Positive row | `active_event_count > 0` (synthetic active-event annotation). |
| Negative row | Any non-active row (`active_event_count = 0`). False positives are reported separately for `normal` and `normal_regime_change` rows. |
| Flagged row | Method score > fixed per-machine, per-method threshold. |
| Precision / recall / F1 / FPR | Row-level: `TP/(TP+FP)`, `TP/(TP+FN)`, harmonic mean, `FP/(FP+TN)`. `None` is reported when a denominator is zero. |
| Event detection | An evaluation event is detected when at least one flagged row lies inside its event span. `event recall = detected events / evaluation events`. Overlap rows count for both active events. Latency = first flagged event sample timestamp minus event start timestamp, in seconds. |
| False-positive episode | Flagged non-active rows in the same evaluation session are merged into one episode when the gap between consecutive false-positive rows is at most 10 seconds. Episodes never cross sessions. |
| `normal_regime_change` | Inactive rows treated as evaluation negatives, never as active events; flagged counts and false-positive rates are reported separately from normal rows. |

Phase 4 calls the unchanged Phase 3 `evaluate_predictions()` helper for every metric and passes the same 10-second episode gap and event definition constants. `comparison_metrics.csv` contains both Phase 3 reference rows (`source_phase = 3`) and Phase 4 rows (`source_phase = 4`); the Phase 3 reference rows were verified to match the existing `data/baselines/` CSV outputs.

### 2.4 Post-fitting training-threshold diagnostic

The training-row diagnostic runs after models and the primary 5% threshold are fixed. Labels are applied only afterward to classify already-flagged training rows into three categories: active-event rows (`active_event_count > 0`), normal rows (`condition_label = normal`), and `normal_regime_change` rows (`condition_label = normal_regime_change`). It does not fit models, filter training rows, score rows, select thresholds, or change any evaluation metric. The code checks that the diagnostic's flagged count matches `training_flagged_rows` from threshold calibration. Results are in Section 3.5 and `data/ml/ml_training_flag_diagnostic.csv`.

## 3. Results and comparison metrics

### 3.1 Fitted models and PCA retention

PCA retained 7 of 10 components on both machines: the cumulative explained training variance is 0.9237 on the lathe (threshold 0.90) and 0.9304 on the router. Full component loadings and explained-variance ratios for all 10 components are in `data/ml/ml_pca_components.csv` and the `models` block of `phase4_summary.json`.

| Machine | Components retained / available | Cumulative training variance retained | Largest first-component loadings |
|---|---:|---:|---|
| Simulated lathe | 7 / 10 | 0.9237 | `vibration` +0.51, `temperature` +0.49, `current` +0.47 |
| Simulated router | 7 / 10 | 0.9304 | `local_spindle_speed` +1.00 |

Isolation Forest used 300 trees, `max_samples = 256`, `max_features = 1.0`, `bootstrap = False`, `random_state = 42`, and `n_jobs = 1` on both machines. kNN used `k_training = 10`, `k_evaluation = 10`, exact brute-force Euclidean search, and uniform weights on both machines. The Isolation Forest score is explicitly `-score_samples(X)`; higher values always mean greater abnormality. None of the fitted models used labels, event fields, or evaluation rows.

### 3.2 Primary metrics (5% training alarm budget)

`Flagged` is the number of flagged evaluation rows. `Normal FP` and `Regime FP` show false-positive rows / rows and their false-positive rates. Row-level FPR uses all non-active rows (normal + regime change). Phase 3 rows are the unchanged reference; Phase 4 rows are the ML methods.

| Machine | Method | Flagged | TP | FP | FN | Precision | Recall | F1 | FPR | Events | FP episodes | Normal FP | Regime FP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Lathe | `global_zscore` (P3) | 294 | 168 | 126 | 809 | 0.571 | 0.172 | 0.264 | 0.0260 | 2 / 7 | 3 | 97 / 4,661 (0.0208) | 29 / 180 (0.1611) |
| Lathe | `robust_mad` (P3) | 172 | 156 | 16 | 821 | 0.907 | 0.160 | 0.272 | 0.0033 | 1 / 7 | 13 | 15 / 4,661 (0.0032) | 1 / 180 (0.0056) |
| Lathe | `rolling_robust` (P3) | 255 | 59 | 196 | 918 | 0.231 | 0.060 | 0.096 | 0.0405 | 6 / 7 | 70 | 163 / 4,661 (0.0350) | 33 / 180 (0.1833) |
| Lathe | `pca_reconstruction` (ML) | 252 | 223 | 29 | 754 | 0.885 | 0.228 | 0.363 | 0.0060 | 4 / 7 | 9 | 28 / 4,661 (0.0060) | 1 / 180 (0.0056) |
| Lathe | `isolation_forest` (ML) | 359 | 109 | 250 | 868 | 0.304 | 0.112 | 0.163 | 0.0516 | 7 / 7 | 47 | 212 / 4,661 (0.0455) | 38 / 180 (0.2111) |
| Lathe | `knn_distance` (ML) | 415 | 168 | 247 | 809 | 0.405 | 0.172 | 0.241 | 0.0510 | 7 / 7 | 81 | 209 / 4,661 (0.0448) | 38 / 180 (0.2111) |
| Router | `global_zscore` (P3) | 1,233 | 533 | 700 | 487 | 0.432 | 0.523 | 0.473 | 0.1320 | 7 / 8 | 35 | 628 / 5,078 (0.1237) | 72 / 225 (0.3200) |
| Router | `robust_mad` (P3) | 1,114 | 507 | 607 | 513 | 0.455 | 0.497 | 0.475 | 0.1145 | 7 / 8 | 35 | 538 / 5,078 (0.1059) | 69 / 225 (0.3067) |
| Router | `rolling_robust` (P3) | 219 | 51 | 168 | 969 | 0.233 | 0.050 | 0.082 | 0.0317 | 7 / 8 | 45 | 153 / 5,078 (0.0301) | 15 / 225 (0.0667) |
| Router | `pca_reconstruction` (ML) | 516 | 362 | 154 | 658 | 0.702 | 0.355 | 0.471 | 0.0290 | 7 / 8 | 32 | 149 / 5,078 (0.0293) | 5 / 225 (0.0222) |
| Router | `isolation_forest` (ML) | 614 | 209 | 405 | 811 | 0.340 | 0.205 | 0.256 | 0.0764 | 7 / 8 | 70 | 363 / 5,078 (0.0715) | 42 / 225 (0.1867) |
| Router | `knn_distance` (ML) | 664 | 338 | 326 | 682 | 0.509 | 0.331 | 0.401 | 0.0615 | 7 / 8 | 91 | 289 / 5,078 (0.0569) | 37 / 225 (0.1644) |

Additional details:

- Flagged percentage of evaluation rows: lathe 5.05% (`global_zscore`), 2.96% (`robust_mad`), 4.38% (`rolling_robust`), 4.33% (`pca_reconstruction`), 6.17% (`isolation_forest`), 7.13% (`knn_distance`); router 19.50%, 17.62%, 3.46%, 8.16%, 9.71%, 10.50% in the same method order.
- Median share of samples flagged inside detected events: lathe 46.3% (`global_zscore`), 87.2% (`robust_mad`), 5.3% (`rolling_robust`), 51.0% (`pca_reconstruction`), 3.5% (`isolation_forest`), 10.1% (`knn_distance`); router 59.6%, 60.6%, 6.4%, 44.1%, 27.2%, 42.6%.
- Median detection latency among detected events: lathe 90.5 s, 3.0 s, 17.5 s (P3) and 17.0 s, 17.0 s, 17.0 s (ML); router 18.0 s, 18.0 s, 52.0 s (P3) and 32.0 s, 10.0 s, 12.0 s (ML). Full min/median/max latency is in `data/ml/comparison_metrics.csv`.
- No method exceeds row-level F1 0.50 at any budget in this simulated evaluation.

![Figure 1. Phase 3 baseline and Phase 4 ML metrics by simulated machine](figures/phase4_comparison_metrics.svg)

### 3.3 Threshold sensitivity (training-only calibration)

All thresholds below were recalculated from training scores at the stated training alarm budget; no evaluation data or labels selected them. Phase 3 sensitivity rows are unchanged and are included in `data/ml/comparison_threshold_sensitivity.csv` (48 rows total: 24 Phase 3 + 24 ML); the ML rows are shown here.

| Machine | Method | Training budget | Flagged | Precision | Recall | F1 | FPR | Events detected | FP episodes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lathe | `pca_reconstruction` | 1% | 42 | 0.976 | 0.042 | 0.080 | 0.0002 | 3 / 7 | 1 |
| Lathe | `pca_reconstruction` | 2% | 79 | 0.975 | 0.079 | 0.146 | 0.0004 | 4 / 7 | 2 |
| Lathe | `pca_reconstruction` | 5% | 252 | 0.885 | 0.228 | 0.363 | 0.0060 | 4 / 7 | 9 |
| Lathe | `pca_reconstruction` | 10% | 518 | 0.712 | 0.378 | 0.494 | 0.0308 | 4 / 7 | 21 |
| Lathe | `isolation_forest` | 1% | 63 | 0.254 | 0.016 | 0.031 | 0.0097 | 5 / 7 | 20 |
| Lathe | `isolation_forest` | 2% | 137 | 0.299 | 0.042 | 0.074 | 0.0198 | 7 / 7 | 34 |
| Lathe | `isolation_forest` | 5% | 359 | 0.304 | 0.112 | 0.163 | 0.0516 | 7 / 7 | 47 |
| Lathe | `isolation_forest` | 10% | 741 | 0.300 | 0.227 | 0.258 | 0.1072 | 7 / 7 | 71 |
| Lathe | `knn_distance` | 1% | 119 | 0.420 | 0.051 | 0.091 | 0.0143 | 7 / 7 | 21 |
| Lathe | `knn_distance` | 2% | 185 | 0.432 | 0.082 | 0.138 | 0.0217 | 7 / 7 | 41 |
| Lathe | `knn_distance` | 5% | 415 | 0.405 | 0.172 | 0.241 | 0.0510 | 7 / 7 | 81 |
| Lathe | `knn_distance` | 10% | 816 | 0.379 | 0.316 | 0.345 | 0.1047 | 7 / 7 | 120 |
| Router | `pca_reconstruction` | 1% | 102 | 1.000 | 0.100 | 0.182 | 0.0000 | 2 / 8 | 0 |
| Router | `pca_reconstruction` | 2% | 180 | 0.972 | 0.172 | 0.292 | 0.0009 | 4 / 8 | 2 |
| Router | `pca_reconstruction` | 5% | 516 | 0.702 | 0.355 | 0.471 | 0.0290 | 7 / 8 | 32 |
| Router | `pca_reconstruction` | 10% | 955 | 0.491 | 0.460 | 0.475 | 0.0916 | 8 / 8 | 65 |
| Router | `isolation_forest` | 1% | 151 | 0.351 | 0.052 | 0.091 | 0.0185 | 6 / 8 | 33 |
| Router | `isolation_forest` | 2% | 294 | 0.357 | 0.103 | 0.160 | 0.0356 | 7 / 8 | 50 |
| Router | `isolation_forest` | 5% | 614 | 0.340 | 0.205 | 0.256 | 0.0764 | 7 / 8 | 70 |
| Router | `isolation_forest` | 10% | 1,080 | 0.279 | 0.295 | 0.287 | 0.1469 | 7 / 8 | 92 |
| Router | `knn_distance` | 1% | 150 | 0.573 | 0.084 | 0.147 | 0.0121 | 7 / 8 | 23 |
| Router | `knn_distance` | 2% | 293 | 0.539 | 0.155 | 0.241 | 0.0255 | 7 / 8 | 49 |
| Router | `knn_distance` | 5% | 664 | 0.509 | 0.331 | 0.401 | 0.0615 | 7 / 8 | 91 |
| Router | `knn_distance` | 10% | 1,256 | 0.431 | 0.530 | 0.475 | 0.1348 | 8 / 8 | 144 |

![Figure 3. Threshold sensitivity: event recall vs row FPR](figures/phase4_threshold_sensitivity.svg)

### 3.4 Comparison with the unchanged Phase 3 reference

The predefined strict-improvement rule is evaluated at the same training alarm budget (5%) on the same machine: an ML method is a strict improvement over a Phase 3 method only when at least one of precision, F1, or event recall is higher; none of precision, F1, or event recall is lower; row FPR is not higher; and the false-positive episode count is not higher. All other outcomes are trade-offs. All 18 pairwise checks are recorded in `improvement_checks` in `phase4_summary.json`.

| Machine | ML method | vs `global_zscore` | vs `robust_mad` | vs `rolling_robust` |
|---|---|---|---|---|
| Lathe | `pca_reconstruction` | Trade-off | Trade-off | Trade-off |
| Lathe | `isolation_forest` | Trade-off | Trade-off | Trade-off |
| Lathe | `knn_distance` | Trade-off | Trade-off | Trade-off |
| Router | `pca_reconstruction` | Trade-off | Trade-off | **Strict improvement** |
| Router | `isolation_forest` | Trade-off | Trade-off | Trade-off |
| Router | `knn_distance` | Trade-off | Trade-off | Trade-off |

- **Sole strict improvement: router PCA vs `rolling_robust`.** Precision 0.702 vs 0.233, row recall 0.355 vs 0.050, F1 0.471 vs 0.082, event recall 0.875 vs 0.875, FPR 0.0290 vs 0.0317, FP episodes 32 vs 45.
- **Router PCA vs `global_zscore` / `robust_mad`:** PCA has higher precision (0.702 vs 0.432 / 0.455), much lower FPR (0.0290 vs 0.1320 / 0.1145), and fewer FP episodes (32 vs 35), with the same event recall (7/8), but lower row recall (0.355 vs 0.523 / 0.497) and slightly lower F1 (0.471 vs 0.473 / 0.475); trade-off.
- **Lathe PCA:** higher F1 and event recall than `global_zscore` and `robust_mad` (4/7 events vs 2/7 and 1/7), and far fewer FP rows than `rolling_robust` (29 vs 196) and `global_zscore` (126); no strict improvement because versus `robust_mad` its precision is lower (0.885 vs 0.907) and FPR higher (0.0060 vs 0.0033), versus `global_zscore` it has more FP episodes (9 vs 3), and versus `rolling_robust` its event recall is lower (0.571 vs 0.857).
- **Isolation Forest and kNN:** both detect 7/7 lathe and 7/8 router events, but their 5% budgets go mostly to non-active rows (Section 3.5): precision is 0.304 and 0.405 on the lathe, 0.340 and 0.509 on the router; F1 is 0.163 and 0.241 on the lathe, 0.256 and 0.401 on the router; row-level FPR exceeds Phase 3 `rolling_robust` on both machines for both methods (including lathe IF, 0.0516 vs 0.0405); false-positive episodes exceed `rolling_robust` for router IF/kNN and lathe kNN, while lathe IF has 47 episodes versus 70 for `rolling_robust`; and F1 is below `global_zscore`/`robust_mad` (except router kNN precision above both, still lower F1); all trade-offs.

### 3.5 Post-fitting training-threshold diagnostic

Each category cell shows `flagged count (share of all flagged training rows; share of all training rows in that category)`. Training category totals are lathe 1,476 active-event, 4,526 normal, 180 `normal_regime_change`; router 869 active-event, 4,673 normal, 135 `normal_regime_change`. Percentages can fail to sum to 100 because of rounding. Full precision is in `data/ml/ml_training_flag_diagnostic.csv`.

| Machine | Method | Flagged training rows (% of training rows) | Active-event rows flagged (% of flagged; % of category) | Normal rows flagged (% of flagged; % of category) | `normal_regime_change` rows flagged (% of flagged; % of category) |
|---|---|---:|---:|---:|---:|
| Lathe | `pca_reconstruction` | 310 / 6,182 (5.01%) | 234 (75.5%; 15.9%) | 66 (21.3%; 1.5%) | 10 (3.2%; 5.6%) |
| Lathe | `isolation_forest` | 310 / 6,182 (5.01%) | 124 (40.0%; 8.4%) | 159 (51.3%; 3.5%) | 27 (8.7%; 15.0%) |
| Lathe | `knn_distance` | 310 / 6,182 (5.01%) | 141 (45.5%; 9.6%) | 147 (47.4%; 3.2%) | 22 (7.1%; 12.2%) |
| Router | `pca_reconstruction` | 284 / 5,677 (5.00%) | 235 (82.7%; 27.0%) | 49 (17.3%; 1.0%) | 0 (0.0%; 0.0%) |
| Router | `isolation_forest` | 284 / 5,677 (5.00%) | 48 (16.9%; 5.5%) | 202 (71.1%; 4.3%) | 34 (12.0%; 25.2%) |
| Router | `knn_distance` | 284 / 5,677 (5.00%) | 65 (22.9%; 7.5%) | 193 (68.0%; 4.1%) | 26 (9.2%; 19.3%) |

**What the diagnostic establishes.** The label mix of flagged training rows differs strongly by model and machine. PCA flags mostly active-event training rows: 234/310 (75.5%) on the lathe and 235/284 (82.7%) on the router, including 27.0% of all router active-event training rows while flagging only 1.0% of router normal rows. Isolation Forest and kNN flag mostly normal training rows: on the router, 202/284 (71.1%) and 193/284 (68.0%) of flagged rows are normal; on the lathe, 159/310 (51.3%) and 147/310 (47.4%) are normal. Isolation Forest also flags 25.2% of router `normal_regime_change` training rows and kNN 19.3%.

**What the diagnostic does not establish.** It does not show that active-event rows caused the threshold or what a threshold fitted without active rows would produce; no label-filtered variant was fitted. It does not measure evaluation performance and does not confirm that synthetic labels are physical faults. Labels are read only after models, scores, and thresholds are fixed.

### 3.6 Row-level evaluation flag output and explanations

`data/ml/ml_evaluation_flags.csv` has 12,141 rows and 38 columns: identity/split fields, condition labels and active-event fields, the five sensors, the 10 scaled features, and for each ML method the score, flag, explanation feature, and explanation value. Explanation fields are descriptive of already-flagged rows and do not alter flags or metrics.

- **PCA explanations:** the feature with the largest share of the squared reconstruction residual; the value is that feature's share of the row's total residual (0 to 1). Among flagged evaluation rows, the most frequent top residual features were: lathe 252 rows - `temperature` 141, `spindle_speed` 102, `current` 9; router 516 rows - `temperature` 255, `current` 155, `vibration` 53, `operating_load` 37, `spindle_speed` 16.
- **kNN explanations:** the feature with the largest mean absolute gap to the selected neighbors; the value is that scaled gap. Among flagged evaluation rows: lathe 415 rows - `vibration` 88, `local_spindle_speed` 74, `local_temperature` 53, `local_vibration` 53; router 664 rows - `current` 163, `temperature` 148, `local_current` 66, `local_temperature` 64.
- **Isolation Forest explanations:** none in this scope. The explanation feature and explanation value fields are blank for all 12,141 evaluation rows; the score is the tree-ensemble `-score_samples(X)` value.

## 4. False positives and missed detections

### 4.1 False positives

| Machine | Method | FP rows | FP episodes | Sessions with any FP | Largest episode | Normal FP rate | Regime FP rate |
|---|---|---:|---:|---:|---|---:|---:|
| Lathe | `pca_reconstruction` | 29 | 9 | 4 / 20 | 12 rows / 35 s | 0.0060 | 0.0056 |
| Lathe | `isolation_forest` | 250 | 47 | 18 / 20 | 47 rows / 85 s | 0.0455 | 0.2111 |
| Lathe | `knn_distance` | 247 | 81 | 19 / 20 | 14 rows / 17 s | 0.0448 | 0.2111 |
| Router | `pca_reconstruction` | 154 | 32 | 11 / 22 | 26 rows / 27 s | 0.0293 | 0.0222 |
| Router | `isolation_forest` | 405 | 70 | 19 / 22 | 47 rows / 91 s | 0.0715 | 0.1867 |
| Router | `knn_distance` | 326 | 91 | 19 / 22 | 20 rows / 45 s | 0.0569 | 0.1644 |

The full ML false-positive episode list is in `data/ml/ml_false_positive_episodes.csv` (330 episodes: 137 lathe + 193 router).

- **PCA false positives are few and clustered.** On the lathe, 29 FP rows form 9 episodes in 4 of 20 evaluation sessions (largest 12 rows / 35 s); on the router, 154 FP rows form 32 episodes in 11 of 22 sessions (largest 26 rows / 27 s). Compared with Phase 3, router PCA has fewer FP rows than `global_zscore` (700), `robust_mad` (607), and `rolling_robust` (168), and fewer episodes than `rolling_robust` (32 vs 45) with similar episodes to the static baselines (35 each). Lathe PCA has 29 FP rows vs 126 (`global_zscore`), 16 (`robust_mad`), and 196 (`rolling_robust`), and 9 episodes vs 3, 13, and 70.
- **Isolation Forest and kNN false positives are frequent and spread over sessions.** Lathe IF/kNN flag in 18/20 and 19/20 evaluation sessions, forming 47 and 81 episodes; router IF/kNN flag in 19/22 sessions, forming 70 and 91 episodes. Their FPR is 4.5-7.1% on normal rows and 16.4-21.1% on `normal_regime_change` rows.
- **`normal_regime_change` is still a distinct alarm source.** For IF and kNN, the regime-change false-positive rate is about 2.6-4.7 times the normal-row rate on both machines. PCA is different: its regime-change and normal false-positive rates are nearly equal on the lathe (0.0056 vs 0.0060) and its regime-change rate is slightly lower on the router (0.0222 vs 0.0293). The Phase 3 baselines generally had higher regime-change false-positive rates; the lathe `robust_mad` baseline matched PCA at 0.0056. This remains a descriptive difference in this split, not a general property of PCA.

### 4.2 Missed events and detected-event detail

Evaluation events: 7 lathe, 8 router (15 total).

| Machine | Method | Detected / total | Missed evaluation events |
|---|---|---:|---|
| Lathe | `pca_reconstruction` | 4 / 7 | EV015 (`multi_sensor_fault`), EV016 (`increased_current`), EV017 (`temperature_anomaly`) |
| Lathe | `isolation_forest` | 7 / 7 | None |
| Lathe | `knn_distance` | 7 / 7 | None |
| Router | `pca_reconstruction` | 7 / 8 | EV011 (`increased_vibration`) |
| Router | `isolation_forest` | 7 / 8 | EV015 (`temperature_anomaly`) |
| Router | `knn_distance` | 7 / 8 | EV015 (`temperature_anomaly`) |

- **PCA detected shares are often substantial.** Lathe PCA detected EV013 at 76.1% of samples (4 s latency), EV014 at 53.4% (56 s), EV018 at 48.6% (5 s), and EV019 at 14.5% (29 s). Router PCA detected EV008 (61.4%, 7 s), EV009 (44.1%, 58 s), EV010 (78.0%, 15 s), EV012 (79.8%, 32 s), EV013 (5.9%, 20 s), EV014 (4.5%, 65 s), and EV015 (10.7%, 93 s). It missed lathe EV015, EV016, and EV017 even at the 10% budget (event count stayed 4/7), and router EV011 (`increased_vibration`).
- **High event recall for Isolation Forest and kNN is often driven by a few flagged samples.** On the lathe, IF's flagged share for detected events ranges from 1.5% (EV016, 2/136 samples) and 1.6% (EV015) to 31.8% (EV018); kNN ranges from 2.9% (EV016) to 50.8% (EV018). Their median flagged shares within detected events are 3.5% and 10.1%. On the router both miss EV015 (`temperature_anomaly`) and reach 7/8; IF flags 6.5-53.5% of samples in detected events and kNN 5.2-68.6%. Event recall counts one flagged sample as a detection, so this must be read with row-level recall and precision.
- **Router EV015 is missed by Phase 3 and IF/kNN.** The `temperature_anomaly` event in session 36 (122 samples) is detected only by router PCA among the six methods, with 13/122 samples flagged (10.7%) at 93 s latency. Router EV011 (`increased_vibration`) is the reverse case: missed by PCA, detected by all Phase 3 methods, IF, and kNN.

Full per-event counts, flagged shares, first-flagged timestamps, and latencies for all 6 methods x 15 evaluation events are in `data/ml/comparison_per_event_detection.csv` (90 rows); ML-only rows are in `phase4_summary.json` under `per_event_detection`.

### 4.3 Detection by fault type

Cells are `detected events / evaluation events`; event detection needs at least one flagged sample.

| Machine | Fault type | Events | `global_zscore` | `robust_mad` | `rolling_robust` | `pca_reconstruction` | `isolation_forest` | `knn_distance` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Lathe | `increased_vibration` | 2 | 1 / 2 | 1 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 |
| Lathe | `temperature_anomaly` | 2 | 1 / 2 | 0 / 2 | 2 / 2 | 1 / 2 | 2 / 2 | 2 / 2 |
| Lathe | `increased_current` | 2 | 0 / 2 | 0 / 2 | 1 / 2 | 1 / 2 | 2 / 2 | 2 / 2 |
| Lathe | `multi_sensor_fault` | 1 | 0 / 1 | 0 / 1 | 1 / 1 | 0 / 1 | 1 / 1 | 1 / 1 |
| Router | `increased_vibration` | 2 | 2 / 2 | 2 / 2 | 2 / 2 | 1 / 2 | 2 / 2 | 2 / 2 |
| Router | `temperature_anomaly` | 2 | 1 / 2 | 1 / 2 | 1 / 2 | 2 / 2 | 1 / 2 | 1 / 2 |
| Router | `increased_current` | 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 |
| Router | `multi_sensor_fault` | 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 |

On the lathe, PCA covers vibration, one temperature anomaly, and one current event, but misses the only multi-sensor event and two other events; IF and kNN cover every evaluation event but with low row-level precision. On the router, PCA covers every type, including both temperature anomalies, while missing one of two vibration events; IF and kNN match Phase 3 event-type coverage. These are evaluation-split counts only and do not establish general fault-type capability.

![Figure 2. Evaluation event detection by method and fault type](figures/phase4_event_detection.svg)

## 5. Important findings

All findings describe this simulated dataset only. They do not describe a real ShopSabre IS408, a real Hardinge lathe, WinCNC, or any physical machine.

### F1. Only one of 18 ML-vs-Phase-3 comparisons is a strict improvement; PCA gives the best ML balance but remains a trade-off in most comparisons

- **Measurements:** Router `pca_reconstruction` vs `rolling_robust` meets the predefined rule: precision 0.702 vs 0.233, row recall 0.355 vs 0.050, F1 0.471 vs 0.082, event recall 0.875 = 0.875, FPR 0.0290 vs 0.0317, FP episodes 32 vs 45. PCA has the highest ML row-level precision and F1 on both machines: lathe 0.885 / 0.363, router 0.702 / 0.471. All 17 other checks are trade-offs. Router PCA vs `global_zscore` and `robust_mad` has higher precision, lower FPR, and fewer episodes, but lower row recall and slightly lower F1 (0.471 vs 0.473 and 0.475). Lathe PCA fails strict improvement against `robust_mad` on precision (0.885 vs 0.907) and FPR (0.0060 vs 0.0033), against `global_zscore` on episodes (9 vs 3), and against `rolling_robust` on event recall (0.571 vs 0.857).
- **Interpretation:** PCA's joint linear model of sensor levels and local deviations gives it the best row-level precision/F1 among the ML methods on this split. Only the router comparison against `rolling_robust` wins on every rule condition simultaneously; against the stronger router static baselines, PCA trades row recall/F1 for much lower false-positive burden. The rule-based outcome is specific to the 5% operating point and this synthetic split.
- **Limitations:** One chronological split, 15 evaluation events, and no confidence intervals or significance tests. The strict-improvement rule is applied only at the primary 5% budget; the sensitivity results in Section 3.3 show that other budgets would change the ordering. Synthetic annotations are not confirmed physical faults.

### F2. Isolation Forest and kNN gain event recall at a large false-positive and row-precision cost

- **Measurements:** At 5%, IF and kNN detect 7/7 lathe events and 7/8 router events (same router count as Phase 3) but precision is 0.304 and 0.405 (lathe), 0.340 and 0.509 (router), F1 is 0.163, 0.241, 0.256, and 0.401, and FP episodes are 47, 81, 70, and 91. Their median shares of detected-event samples flagged are only 3.5% and 10.1% (lathe) and 27.2% and 42.6% (router). Several lathe detections rest on very few samples, for example IF flags 1.5% of EV016 (2/136) and 1.6% of EV015 (3/193).
- **Interpretation:** Event recall counts any one flagged event sample. Local distance and isolation scores place a small fraction of event rows and many non-active rows above the training-derived threshold, so event recall rises without row precision. On the lathe, kNN at the 1% budget still detects 7/7 events with 119 flagged rows, precision 0.420, FPR 0.0143, and 21 FP episodes; this illustrates how event recall and row-level alarm burden answer different questions.
- **Limitations:** The result depends on the event-detection definition, the 10-second episode merge rule, and the fixed `k = 10`, 300-tree settings. The one-split, 15-event evaluation is small. False-positive cost to an operator is not modeled.

### F3. PCA reconstruction captures dominant correlation structure and supplies interpretable residual explanations, but its linear subspace misses some event patterns

- **Measurements:** PCA retains 7 of 10 components on both machines, covering 92.37% (lathe) and 93.04% (router) of training variance. Router component 1 is almost entirely `local_spindle_speed` (+1.00) and explains 41.1% of variance; lathe component 1 mixes vibration (+0.51), temperature (+0.49), and current (+0.47). Top squared-residual features among flagged evaluation rows are dominated by `temperature` (141 of 252 lathe; 255 of 516 router) and `spindle_speed` (102 lathe) / `current` (155 router). PCA misses lathe EV015 (`multi_sensor_fault`), EV016 (`increased_current`), EV017 (`temperature_anomaly`), and router EV011 (`increased_vibration`), while it is the only method to detect router EV015 (`temperature_anomaly`, 13/122 samples, 93 s latency).
- **Interpretation:** The retained components describe the highest-variance combinations of sensor levels and local deviations. Rows whose joint pattern lies in the residual subspace (smallest discarded components) get large reconstruction scores; this favors tightly correlated training structure and explains why PCA achieves high precision and low FPR. A disturbance that lies largely inside the retained subspace, or whose residual is small relative to the 5% quantile, can be missed. Residual explanations identify which scaled feature contributes most to a row's score, not which physical fault occurred.
- **Limitations:** PCA is linear and scaling-dependent (robust median/scaled MAD here). The 90% variance threshold and the 9-component cap are fixed design choices; other values would change scores and flags. Residual feature attribution is descriptive and can be split differently when features are correlated. IF provides no per-feature explanation in this scope.

### F4. The 5% training budget is spent on different training-row categories by model, and labels are only a post-fitting diagnostic

- **Measurements:** Flagged training rows are 310 / 6,182 (5.01%) on the lathe and 284 / 5,677 (5.00%) on the router for each ML method. PCA flags mostly active-event training rows: 234/310 (75.5% of flagged; 15.9% of active-event rows) on the lathe and 235/284 (82.7%; 27.0% of active-event rows) on the router. IF flags 124/310 (40.0%) and 48/284 (16.9%) active-event rows; kNN flags 141/310 (45.5%) and 65/284 (22.9%). Most IF/kNN flagged training rows are normal: lathe 159/310 (51.3%) and 147/310 (47.4%); router 202/284 (71.1%) and 193/284 (68.0%). IF also flags 25.2% of router `normal_regime_change` training rows and kNN 19.3%.
- **Interpretation:** Training sessions contain active-event rows (23.88% lathe, 15.31% router) because labels were not used to filter them. The top 5% of training scores is occupied by different categories depending on the model: PCA's residual score is enriched in active-event rows, while IF/kNN's top 5% is mostly normal and regime-change rows. The diagnostic describes this mix after fitting; it does not show that active rows caused any threshold or what a label-filtered threshold would produce. No label-filtered variant was fitted.
- **Limitations:** The diagnostic is post-fitting and descriptive. Training labels are synthetic annotations, not confirmed physical faults. The 5% budget and threshold rule are fixed; no alternative calibration was evaluated.

### F5. Threshold sensitivity differs by model: PCA offers very low FPR at 1-2% but limited event coverage, while IF and kNN reach high event recall early with a growing alarm burden

- **Measurements:** At 1%, lathe PCA flags 42 rows with precision 0.976, FPR 0.0002, 1 episode, and 3/7 events; at 5% it flags 252 rows, FPR 0.0060, 9 episodes, 4/7 events; at 10% it flags 518 rows, F1 0.494, FPR 0.0308, 21 episodes, still 4/7 events. Router PCA goes from 2/8 events at 1% (FPR 0.0000) to 4/8 at 2%, 7/8 at 5% (FPR 0.0290), and 8/8 at 10% (F1 0.475, FPR 0.0916, 65 episodes). Lathe IF reaches 7/7 events by 2% but FPR rises from 0.0198 at 2% to 0.0516 at 5% and 0.1072 at 10%, with episodes rising from 34 to 47 to 71. Lathe kNN reaches 7/7 by 1% with FPR 0.0143 and 21 episodes, then FPR 0.0510 and 81 episodes at 5%. Router IF/kNN reach 7/8 by 2% and remain at 7/8 at 10% while FPR rises to 0.1469 / 0.1348 and episodes to 92 / 144.
- **Interpretation:** All thresholds are recomputed from training scores only; no evaluation data selected the budget. PCA's precision falls and FPR rises with the budget, but event coverage grows from 3/7 to 4/7 lathe and from 2/8 to 8/8 router. IF and kNN can achieve high event recall at low nominal budgets, especially on the lathe, because their scores separate some event rows sharply from normal training rows; the cost is many false-positive rows and episodes. The best operating point depends on whether the application values few false alarms or broad event coverage.
- **Limitations:** Only four budgets were checked. At 1% the training flagged counts are small (62 lathe, 57 router), and linear interpolation/ties affect exact rates. The strict-improvement rule uses only 5%; no alert-cost model or validation-based budget selection was performed.

### F6. False-alarm episodes and `normal_regime_change` behavior differ across methods; PCA has fewer episodes than rolling/IF/kNN but not fewer than every Phase 3 baseline

- **Measurements:** Lathe PCA has 29 FP rows in 9 episodes across 4/20 sessions; router PCA has 154 FP rows in 32 episodes across 11/22 sessions. On the lathe that is fewer FP rows than `global_zscore` (126) and `rolling_robust` (196) but more than `robust_mad` (16), and fewer episodes than `rolling_robust` (70) and `robust_mad` (13) but more than `global_zscore` (3). On the router PCA has fewer episodes than `rolling_robust` (32 vs 45), similar to `global_zscore` and `robust_mad` (35 each), and far fewer FP rows than those static methods (154 vs 700 / 607). IF and kNN have 47-91 episodes across 18-19 sessions on each machine. IF/kNN regime-change FP rates (0.1644-0.2111) are much higher than their normal-row rates (0.0448-0.0715); PCA's rates are nearly equal on the lathe (0.0056 regime vs 0.0060 normal) and lower on the router (0.0222 vs 0.0293).
- **Interpretation:** Row counts hide alarm frequency: a few long episodes can dominate FP rows, while many short episodes can produce a small FP count. PCA's residual score avoids the strong regime-change over-flagging seen in IF, kNN, and most Phase 3 baselines, but its lathe false positives are still more frequent than `global_zscore`'s three episodes. The 10-second merge gap is a reporting convention, not a validated alert policy.
- **Limitations:** Episode and session counts are descriptive; operator cost, alarm fatigue, recovery time, and event severity are not modeled. `normal_regime_change` semantics are undocumented and this is one split.

## 6. Limitations and scientific caveats

- **Simulated data only.** Every result is a property of the seed-42 synthetic dataset. Nothing here shows that any method would detect real ShopSabre IS408, WinCNC, Hardinge, or other machine faults, and no claim of real-world predictive-maintenance capability is made.
- **Synthetic labels are annotations, not confirmed faults.** Events, fault types, `condition_label`, and `normal_regime_change` come from the simulator. Their definitions and generator code are absent. Labels were used for evaluation, split reporting, and the post-fitting diagnostic in Section 3.5, never for feature construction, fitting, filtering, scoring, or threshold selection.
- **Unknown units and valid ranges.** Sensor columns are stored decimals with undocumented units and machine-specific scales. All features, parameters, scores, thresholds, and explanations are per-machine and cannot be compared as physical quantities or transferred between machines.
- **Unlabeled active rows in training.** Because labels are not used to filter training rows, active-event rows remain in training (23.88% of lathe rows; 15.31% of router rows). Thresholds are quantiles of all training scores. The Section 3.5 diagnostic quantifies the label mix of flagged training rows, but it does not establish how much active rows influence the thresholds or what a label-filtered model would produce; no label-filtered training variant was evaluated.
- **Single chronological holdout.** Only one split (first half of sessions vs second half) was evaluated. There is no cross-validation, no repeated holdout, and no confidence interval or significance test. With 7 lathe and 8 router evaluation events, one event changes event recall by about 0.13-0.14.
- **Short event count and fault-type imbalance.** Evaluation has 7 lathe events (4 fault types; only 1 multi-sensor event) and 8 router events. Per-type results are sparse and descriptive.
- **Overlapping events.** Event detection counts a flagged overlap row for both active events. The per-event CSV reports overlap sample counts so this is visible. Row-level precision, recall, F1, and FPR count each row once.
- **Consecutive-row correlation.** At 1 Hz, neighboring rows are highly correlated. Row-level counts and rates treat rows as units and can be dominated by long episodes; they are not independent evidence. Event-level recall and false-positive episodes are reported to reduce this distortion, but they are also simple descriptive counts.
- **Fixed feature and model settings.** The 10-feature design (five current levels + five causal local deviations), 30-sample window, 10-sample minimum history, 10-second episode gap, 90% PCA variance threshold, 9-component PCA cap, 300-tree/256-sample Isolation Forest with seed 42, and kNN `k = 10` are fixed design choices, not tuned results. Different settings could change thresholds, flags, explanations, and comparisons. No hyperparameter search was performed on evaluation data.
- **Scaling and preprocessing.** Features use training median and 1.4826 x MAD; unusual stored values, regime shifts, and outliers can affect locations, scales, PCA axes, and nearest-neighbor distances. The `1e-9` zero-scale guard was tested only on synthetic edge cases; no full-dataset feature needed it.
- **Model-specific limits.** PCA is linear and its residual explanation is descriptive. Isolation Forest uses `-score_samples(X)` and has no per-feature explanation here; its `max_samples = 256` subsampling affects each tree's view of training data. kNN uses exact Euclidean distance in 10 standardized dimensions, leave-one-out training scoring, and 10-neighbor evaluation scoring; it is sensitive to scaling and dimensionality.
- **`normal_regime_change` semantics.** It is treated as a non-active evaluation negative (not an anomaly), with separate false-positive rates. Its purpose is undocumented; the higher false-positive rates for IF/kNN remain an open data-meaning question.
- **Unusual stored values.** The 319 `operating_load > 1.0` rows and 4 zero-vibration rows remain in the data, as in Phases 1-3. They were not cleaned or removed and can influence fitted locations, scales, PCA components, neighbor distances, scores, and thresholds.
- **No causal or operational claim.** No hypothesis tests, confidence intervals, alert-cost model, or causal analysis was performed. This phase does not include a dashboard, live machine connection, controller change, deployable model, or Phase 5 work.

## 7. Commands to reproduce the analysis

Run from the repository root. Phases 1-3 remain standard-library only; Phase 4 needs the optional pinned packages.

```bash
# 0. Phase 4 optional dependencies (tested on Python 3.14.10, Windows)
python -m pip install -r requirements-phase4.txt

# 1. Phase 1: verify or regenerate processed outputs (existing outputs can be reused)
python -m machine_intelligence run

# 2. Phase 3: unchanged reference outputs (optional if data/baselines already exists)
python -m machine_intelligence baselines

# 3. Phase 4: fit ML models, compare with Phase 3, write outputs and figures
python -m machine_intelligence.ml

# 4. Phase 4 tests only (29 tests)
python -m unittest tests.test_ml_features tests.test_ml_models tests.test_ml_outputs tests.test_full_dataset_phase4 -v

# 5. All tests
python -m unittest discover -s tests -t . -v
```

Optional arguments for `python -m machine_intelligence.ml`:

```bash
python -m machine_intelligence.ml \
  --processed-dir data/processed \
  --output-dir data/ml \
  --figures-dir reports/figures
```

The command verifies processed-file checksums and session/event integrity before calculating. A missing or tampered processed file stops it with exit code 1 and a clear `ML ERROR` message. Missing optional dependencies stop it with exit code 1 and a clear `ML DEPENDENCY ERROR` message that names `requirements-phase4.txt`. Existing Phase 1-3 commands remain available and unchanged.

New source and configuration files: `machine_intelligence/ml.py`, `ml_features.py`, `ml_models.py`, `ml_analysis.py`, `ml_charts.py`, `requirements-phase4.txt`, `tests/test_ml_features.py`, `tests/test_ml_models.py`, `tests/test_ml_outputs.py`, `tests/test_full_dataset_phase4.py`, and `data/ml/.gitkeep`. `README.md` and `.gitignore` were updated; `data/ml/*` is Git-ignored with `.gitkeep` kept. No existing Phase 1-3 source file was changed.

What the command writes:

| Path | Content | Git status |
|---|---|---|
| `data/ml/phase4_summary.json` | Complete numeric results: definitions, dependencies, split, feature design, scaling, models, thresholds, training diagnostic, metrics, per-event detection, false-positive episodes, sensitivity, comparison rows, strict-improvement checks | Ignored |
| `data/ml/ml_scaling.csv` | Per-machine, per-feature training locations and scales (20 rows: 2 machines x 10 features) | Ignored |
| `data/ml/ml_pca_components.csv` | All 10 PCA components per machine with retained flag, explained-variance ratios, cumulative ratios, and feature loadings (20 rows) | Ignored |
| `data/ml/comparison_thresholds.csv` | Primary thresholds for 6 methods x 2 machines, including `source_phase` (12 rows) | Ignored |
| `data/ml/comparison_metrics.csv` | Primary row-level, event-level, false-positive, and normal/regime metrics for 6 methods x 2 machines (12 rows) | Ignored |
| `data/ml/comparison_per_event_detection.csv` | Detection, flagged sample count/share, and latency for 15 evaluation events x 6 methods (90 rows) | Ignored |
| `data/ml/comparison_threshold_sensitivity.csv` | Metrics at 1%, 2%, 5%, and 10% training alarm budgets for 6 methods x 2 machines (48 rows: 24 Phase 3 + 24 ML) | Ignored |
| `data/ml/ml_false_positive_episodes.csv` | 330 ML false-positive episodes with session, time span, row count, and duration | Ignored |
| `data/ml/ml_training_flag_diagnostic.csv` | Post-fitting 5% training-threshold composition for 3 ML methods x 2 machines (6 rows) | Ignored |
| `data/ml/ml_evaluation_flags.csv` | All 12,141 evaluation rows with sensors, 10 scaled features, and per-ML scores, flags, explanations, and explanation values (38 columns) | Ignored |
| `reports/figures/phase4_comparison_metrics.svg` | Figure 1: six-method metric comparison by machine | Tracked report artefact (new) |
| `reports/figures/phase4_event_detection.svg` | Figure 2: event detection and flagged-sample share by method and fault type | Tracked report artefact (new) |
| `reports/figures/phase4_threshold_sensitivity.svg` | Figure 3: event recall vs row FPR across the four training budgets | Tracked report artefact (new) |
| `data/ml/.gitkeep` | Keeps the ignored output folder present in Git | Tracked placeholder (untracked until commit) |

Reproducibility checks performed:

- The raw CSV is never opened by Phase 4 code; its SHA-256 was rechecked after all tests and analysis and is still `d8d5c2eb897068d913ab956172308b685a3df4626f7fb0f2468b4afa4f50d65f`.
- Phase 1 processed outputs were verified by checksum and were not modified. SHA-256 checksums of all 77 unique pre-existing files under `data/raw`, `data/processed`, `data/analysis`, `data/baselines`, `reports`, `reports/figures`, `docs`, `machine_intelligence`, and `tests` (85 snapshot entries in `.freebuff/phase4_before_sha256.txt`, which lists the 8 figure files under both `reports/` and `reports/figures/`) matched after the final run and tests. No pre-existing file is missing, and no unexpected file was added in those directories. This confirms all pre-existing Phase 1-3 source files, reports, figures, and generated outputs remain unchanged.
- The Phase 3 reference rows embedded in the Phase 4 comparison outputs (metrics, thresholds, per-event detection, and threshold sensitivity) matched the existing `data/baselines/` CSV files in the full-dataset test.
- Repeated `python -m machine_intelligence.ml` runs on the full simulated processed dataset produced byte-identical JSON, CSV, and SVG files; a separate fresh run matched all generated repository outputs byte for byte.
- The three Phase 4 SVG figures were rendered in headless Chrome and inspected for layout, visibility, and absence of `NaN` or `None` labels.
- Optional dependencies are isolated: Phases 1-3 import and run without NumPy or scikit-learn, and the missing-dependency error path is covered by tests.

## 8. Tests performed and their results

Full test suite command:

```bash
python -m unittest discover -s tests -t . -v
```

**Result:** 122 tests passed, 0 failures, 0 errors. This includes all 93 existing Phase 1-3 tests plus 29 new Phase 4 tests. No existing test was modified.

| Test file | New tests | What was checked |
|---|---:|---|
| `tests/test_ml_features.py` | 6 | Fixed 10-feature set (5 level + 5 local); causal local features and session-boundary resets; training scaling matches median and 1.4826 x MAD; zero-scale guard keeps features finite; label fields are never read; changing evaluation sensors does not change the frozen training feature pipeline. |
| `tests/test_ml_models.py` | 13 | Feature matrix shape and input validation; PCA metadata, score non-negativity, retained component cap, residual explanations; Isolation Forest uses `-score_samples(X)` and metadata settings; kNN leave-one-out self-exclusion and evaluation `k`, including small-training-row edge cases; deterministic repeated fits and scores; invalid method/input rejection; training diagnostic contract; changing training labels only leaves features, models, thresholds, scores, flags, and evaluation metrics unchanged while the diagnostic changes; changing evaluation labels leaves training models, thresholds, and evaluation scores/flags unchanged; changing evaluation sensors leaves training models and thresholds unchanged; event crossing the split rejected; missing-dependency error message and cache behavior. |
| `tests/test_ml_outputs.py` | 4 | End-to-end run on a small processed fixture: expected files and row counts, JSON matches returned summary (without embedded `evaluation_flags`), CSV counts and reconciliation between primary/sensitivity/diagnostic rows, SVG XML validity and no `NaN`, raw and processed inputs unchanged, byte-identical repeat runs, missing and tampered processed inputs rejected, CLI success, failure, and dependency-error exit codes/messages. |
| `tests/test_full_dataset_phase4.py` | 6 | Full 24,000-row processed dataset: raw CSV unchanged and traceable; exact Phase 3 chronological split and event counts; Phase 3 reference rows match existing `data/baselines/` metrics, thresholds, per-event detection, and threshold sensitivity; ML threshold calibration, model settings, training counts, and output tables; strict-improvement checks implement the predefined rule; output counts, figures, and existing Phase 3 output hashes unchanged. |

Existing Phase 1-3 tests (93) still pass without modification. Phase 4 tests that require optional packages skip cleanly when NumPy/scikit-learn are absent, except the dependency-error test that verifies the clear failure message. No commit or push was made.
