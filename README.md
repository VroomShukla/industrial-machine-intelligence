# Industrial Machine Intelligence Platform

A read-only industrial machine monitoring and analysis platform.

## Target Machine
- Machine: ShopSabre IS408 CNC Router
- Controller: WinCNC
- CAM: VCarve Pro

## Project Goals
- Understand machine operating behavior.
- Organize and validate machine data.
- Identify unusual operating patterns.
- Develop an analysis dashboard.
- Explore machine learning where justified by the data.

## Current Stage
Phase 5 — Dashboard Development (Stages 1–4 approved; Stage 5 remaining)

## Safety
This project is intended for read-only monitoring and analysis.
No machine-control functionality is planned.

## Phase 1 — Data Foundation

Phase 1 adds a read-only Python data pipeline for the simulated dataset.
The dataset is simulated data, not real ShopSabre or WinCNC telemetry.

- Pipeline, validation rules, processed format, and clean-environment setup: `docs/data_pipeline.md`
- Phase 1 report: `reports/phase1_data_foundation.md`

## Phase 2 — Machine Behavior Analysis

Phase 2 analyzes the Phase 1 processed outputs only: sensor distributions, all 82 sessions,
all 34 events, overlapping events, sensor states, the 720 `normal_regime_change` rows,
unusual values, and the lathe-vs-router comparison.

- Methods, results, seven findings, limitations, and reproducibility: `reports/phase2_machine_behavior.md`
- Figures: `reports/figures/` (six SVG files)
- Numeric outputs (Git-ignored): `data/analysis/`

Quick start from the repository root (Python 3.11+, standard library only for Phases 1-3):

```bash
python -m machine_intelligence validate
python -m machine_intelligence run
python -m machine_intelligence analyze
python -m unittest discover -s tests -t . -v
```

Generated data stays in the Git-ignored `data/processed/`, `data/analysis/`, `data/baselines/`, and `data/ml/` folders.
All results describe the simulated dataset only.

## Phase 3 — Statistical Baselines

Phase 3 evaluates transparent statistical baselines on the processed data: a simple per-machine z-score baseline, a robust median/MAD method, and a causal within-session rolling robust method. It keeps the two simulated machines separate, splits sessions chronologically into training and evaluation sets, fits models and thresholds on training sessions only, and evaluates on later sessions. Synthetic labels never enter fitting or threshold selection; they are used only for evaluation and a post-fitting diagnostic of training rows flagged at the 5% threshold.

- Methods, split, metrics, false positives, missed detections, limitations, and reproducibility: `reports/phase3_statistical_baselines.md`
- Figures: `reports/figures/phase3_method_metrics.svg` and `reports/figures/phase3_event_detection.svg`
- Numeric outputs (Git-ignored): `data/baselines/`

```bash
python -m machine_intelligence baselines
```

## Phase 4 — Machine Learning

Phase 4 compares three unsupervised machine-learning anomaly detectors per simulated machine: PCA reconstruction, Isolation Forest, and kNN distance. Each uses one fixed 10-feature design: the five current sensor levels and five causal local robust deviations, all standardized with training-session median and scaled MAD. The models, features, split, thresholds, event definitions, and metrics are fitted or computed without synthetic labels; Phase 3 is recalculated in memory, remains unchanged, and serves as the fixed reference. The chronological split and the 5% training alarm budget are identical to Phase 3. Isolation Forest uses `-score_samples(X)` as its anomaly score so higher values always mean greater abnormality.

Phase 4 needs optional packages (Phases 1-3 remain standard-library only):

```bash
python -m pip install -r requirements-phase4.txt
python -m machine_intelligence.ml
```

- Methods, results, comparison with Phase 3, limitations, and reproducibility: `reports/phase4_machine_learning.md`
- Figures: `reports/figures/phase4_comparison_metrics.svg`, `reports/figures/phase4_event_detection.svg`, and `reports/figures/phase4_threshold_sensitivity.svg`
- Numeric outputs (Git-ignored): `data/ml/`
- Optional dependency pins (tested with Python 3.14.10, NumPy 2.6.0, scikit-learn 1.10.0): `requirements-phase4.txt`

## Phase 5 — Dashboard Development

Phase 5 adds a local, read-only browser dashboard for the existing generated outputs. All seven dashboard pages are implemented, and Stages 1–4 are approved. Stage 5 (documentation and final regression/manual verification) remains.

The dashboard is read-only. It runs locally, uses existing generated outputs, and does not connect to or control physical machines. It does not run pipelines, edit files, or duplicate Phase 2–4 analysis or ML calculations in JavaScript. The Events page shows stored statistical and ML evaluation flags from the existing sensor-trends API.

The current dataset is simulated historical data, not live telemetry. Sensor units are undocumented by the source data and are shown as undocumented in the dashboard. Sensor Trends, Events, and Sessions caveats remain visible; event IDs and fault types are synthetic annotations, not confirmed physical faults.

Phase 5 uses only Python's standard library and local HTML, CSS, and JavaScript. It adds no runtime dependencies. The local server keeps its loopback-only bind, GET/HEAD-only methods, security headers, and approved static and asset allowlists.

Start the dashboard from the repository root:

```bash
python -m machine_intelligence.dashboard_server
```

Open `http://127.0.0.1:8000` in a local browser. The server binds to `127.0.0.1` only. Press Ctrl+C in the terminal to stop it.

Direct page URLs and filters:

- `/overview` — historical simulated summary. Filter: `machine_id`.
- `/sensor-trends` — session sensor charts, events, regime runs, and evaluation flags. Filters: `machine_id`, `session_id`, `method`.
- `/sessions` — recorded session history and active-row share. Filters: `machine_id`, `split`.
- `/events` — synthetic event timeline, overlap pairs, regime runs, and stored evaluation flags. Filters: `machine_id`, `session_id`, `fault_type`, `method`.
- `/baselines` — Phase 3 methods, thresholds, evaluation metrics, sensitivity, and diagnostics. Filters: `machine_id`, `method`, `train_alarm_rate`.
- `/ml` — Phase 4 ML results, improvement checks, and comparisons against Phase 3 baselines. Filters: `machine_id`, `method`, `train_alarm_rate`.
- `/quality` — provenance, validation findings, unusual-record flags, output availability, and approved assets. Filters: `flag`, `machine_id`.

Browser back and forward navigation works for all pages and URL filters. The API endpoints remain `/api/status`, `/api/overview`, `/api/sensor-trends`, `/api/sessions`, `/api/events`, `/api/baselines`, `/api/ml`, and `/api/quality`.
