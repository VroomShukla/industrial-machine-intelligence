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
Phase 2 — Machine Behavior Analysis (complete for the stated scope; Phase 3 not started)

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

Generated data stays in the Git-ignored `data/processed/` and `data/analysis/` folders.
All results describe the simulated dataset only.
