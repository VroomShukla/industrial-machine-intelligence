# Phase 0 — Project Inventory

- Audit date: 2026-12-29
- Repository: `industrial-machine-intelligence` (local only; no Git remote configured)
- Branch: `master`
- Only commit: `177cecd` — "Initialize industrial machine intelligence project"
- Audit scope: files, Git history, datasets, code, documentation and configuration inside this repository.

## 1. State found at the start of the audit

- The working tree contained only `.git/` and `.freebuff/`.
- `git status` showed all 9 files tracked in commit `177cecd` as deleted from the working tree:
  `README.md`, `.gitignore`, `data/raw/.gitkeep`, `data/processed/.gitkeep`,
  `docs/data_dictionary.md`, `docs/data_sources.md`, `docs/safety_and_permissions.md`,
  `reports/phase0_project_inventory.md`, `reports/phase0_data_audit.md`.
- The deleted files were recovered from commit `177cecd` with Git before any deliverable was written. Their content was not changed.
- `.freebuff/project-id` is tool metadata (Freebuff), untracked and ignored by Git. It is not project content.

Update after dataset supply: `data/raw/event_simulated_seed42.csv` was provided during Phase 0. It is ignored by `.gitignore` (`data/raw/*`) and is not tracked in Git.

## 2. Existing files and purposes

| Path | State | Purpose / content |
|---|---|---|
| `.gitignore` | Existed in commit | Git ignore rules: Python caches, virtual environments, `.env`, `data/raw/*`, `data/processed/*` (with `.gitkeep` exceptions), and OS files. It excludes raw and processed data from Git. |
| `README.md` | Existed in commit | Project overview. Read-only machine monitoring and analysis. Target machine: ShopSabre IS408 CNC Router. Controller: WinCNC. CAM: VCarve Pro. Current stage: Phase 0. Safety statement: read-only, no machine control planned. |
| `data/raw/event_simulated_seed42.csv` | Added during Phase 0; ignored by Git | The Phase 0 dataset. 4,775,415 bytes; SHA-256 `d8d5c2eb897068d913ab956172308b685a3df4626f7fb0f2468b4afa4f50d65f`; 24,000 rows, 19 columns; simulated data (seed 42). See `reports/phase0_data_audit.md`. |
| `data/raw/.gitkeep` | Existed in commit (empty) | Keeps the raw-data folder in Git. |
| `data/processed/.gitkeep` | Existed in commit (empty) | Keeps the processed-data folder in Git. No processed data exists. |
| `docs/data_dictionary.md` | Filled by this audit | Column definitions, types, missing behavior, and confirmed relationships for the dataset. |
| `docs/data_sources.md` | Filled by this audit | Source classification and provenance: confirmed simulated data, not real ShopSabre/WinCNC telemetry. |
| `docs/safety_and_permissions.md` | Filled by this audit | Read-only rules, permissions, data-handling limits, and integration boundaries. |
| `reports/phase0_project_inventory.md` | Filled by this audit | This file. |
| `reports/phase0_data_audit.md` | Filled by this audit | Full audit of the dataset, events, active rule, and preliminary statistics. |

Notes:

- The committed `README.md` contains a text-encoding artifact in "Phase 0 � Project and Data Audit". The content was left as committed.
- `.gitignore` excludes data files by design. The CSV remains untracked and must not be committed.

## 3. Existing datasets

One dataset exists:

| Property | Value |
|---|---|
| Path | `data/raw/event_simulated_seed42.csv` |
| Format | CSV, 24,001 lines (header + 24,000 rows), 19 columns, 4,775,415 bytes |
| SHA-256 | `d8d5c2eb897068d913ab956172308b685a3df4626f7fb0f2468b4afa4f50d65f` |
| Machines | `SIM-LATHE-001` (`hardinge_lathe`), 12,000 rows; `SIM-ROUTER-001` (`shopsabre_router`), 12,000 rows |
| Source | Simulated (`data_source = simulated` on all rows); seed 42 per filename and brief |
| Time range | 2026-01-05 08:00:00.000000000 to 2026-01-12 18:11:28.121447003; two blocks with session gaps |
| Events | 34 events (19 lathe, 15 router); 4,342 active rows (18.091667%) |
| Git status | Ignored by Git; not tracked |

- No other dataset exists in the working tree, ignored paths, Git history, or Git object store.
- `data/processed/` contains only `.gitkeep`.
- `git fsck --full` found no unreachable or dangling objects. No deleted dataset can be recovered from Git.
- The original CSV was not modified.

## 4. Existing code and project components

**None.**

| Component | Present? | Notes |
|---|---|---|
| Source code (any language) | No | No source files exist. |
| Dependency manifest | No | No `requirements.txt`, `pyproject.toml`, `package.json`, etc. |
| Notebooks or scripts | No | None exist in project folders. |
| Tests or CI workflows | No | None exist. |
| Data pipeline / ETL code | No | None exists. |
| Machine-learning code or models | No | None exist. |
| Dashboard / web application | No | None exists. |
| Machine connection or WinCNC integration code | No | None exists. |
| Configuration files | Only `.gitignore` | No application or machine configuration. |
| Documentation | `README.md`, `docs/`, `reports/` | Filled by this audit. |
| Prior reports | None | No earlier findings exist. |

## 5. Git history

- One commit on one branch (`master`). No other branches, tags, remotes, or stashes.
- Commit contains 9 files: 2 with content (`.gitignore`, `README.md`), 2 empty `.gitkeep` files, and 5 empty documentation/report placeholders.
- The dataset is not in Git history. No unreachable objects exist.

## 6. What the repository establishes

**Confirmed by repository content and the provided dataset:**

- The project intends to be a read-only monitoring and analysis platform for a ShopSabre IS408 CNC router with a WinCNC controller and VCarve Pro CAM software (source: `README.md`).
- The only dataset is a simulated two-machine dataset (`hardinge_lathe` + `shopsabre_router`), seed 42, with 24,000 rows, 34 events, and 18.091667% active rows.
- The dataset is not real machine telemetry.
- Raw and processed data are excluded from Git by `.gitignore`.

**Not established:**

- No real ShopSabre or WinCNC data exists.
- No generator code, field units, valid ranges, or generator definitions exist.
- No code, permissions, approvals, or access arrangements exist.

## 7. Implication for Phase 0

The project is a documentation scaffold plus one simulated dataset. The dataset audit is complete for the provided file, with open questions listed in `reports/phase0_data_audit.md`. No Phase 1 work has started.
