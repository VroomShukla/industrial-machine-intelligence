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
Phase 3 — Statistical Baselines (complete for the stated scope; Phase 4 not started)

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

Quick start from the repository root (Python 3.11+, standard library only):

```bash
python -m machine_intelligence validate
python -m machine_intelligence run
python -m machine_intelligence analyze
python -m unittest discover -s tests -t . -v
```

Generated data stays in the Git-ignored `data/processed/`, `data/analysis/`, and `data/baselines/` folders.
All results describe the simulated dataset only.

## Phase 3 — Statistical Baselines

Phase 3 evaluates transparent statistical baselines on the processed data: a simple per-machine z-score baseline, a robust median/MAD method, and a causal within-session rolling robust method. It keeps the two simulated machines separate, splits sessions chronologically into training and evaluation sets, fits models and thresholds on training sessions only, and evaluates on later sessions. Synthetic labels never enter fitting or threshold selection; they are used only for evaluation and a post-fitting diagnostic of training rows flagged at the 5% threshold.

- Methods, split, metrics, false positives, missed detections, limitations, and reproducibility: `reports/phase3_statistical_baselines.md`
- Figures: `reports/figures/phase3_method_metrics.svg` and `reports/figures/phase3_event_detection.svg`
- Numeric outputs (Git-ignored): `data/baselines/`

```bash
python -m machine_intelligence baselines
```
