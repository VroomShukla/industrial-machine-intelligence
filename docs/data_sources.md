# Data Sources and Provenance

- Last updated: 2026-12-29
- Machine context (from `README.md`): ShopSabre IS408 CNC Router, WinCNC controller, VCarve Pro CAM software.
  This is the intended target machine. It is **not evidence** that any dataset is real machine telemetry.

## 1. Provenance of the current dataset

| Item | Finding |
|---|---|
| File | `data/raw/event_simulated_seed42.csv` |
| SHA-256 | `d8d5c2eb897068d913ab956172308b685a3df4626f7fb0f2468b4afa4f50d65f` |
| Classification | **Confirmed simulated data** |
| Seed | **42**, reported in the filename and the Phase 0 brief |
| Rows | 24,000 (12,000 simulated lathe + 12,000 simulated router) |
| Evidence of simulation | Filename contains `event_simulated_seed42`; `data_source = simulated` on every row; machine IDs are `SIM-LATHE-001` and `SIM-ROUTER-001`; event IDs and labels are synthetic annotations |
| Real ShopSabre IS408 telemetry? | **No.** The router block is a simulated `shopsabre_router`, not recorded ShopSabre controller data |
| WinCNC export or log? | **No evidence; not a WinCNC export.** The dataset is self-labelled as simulated and has no controller metadata |
| Other physical machine? | **No.** Both machine blocks are simulated; one is a simulated `hardinge_lathe` |
| Generator code | **Unavailable.** No generator script, parameters, or metadata file exists in the repository |

The seed value 42 comes from the filename and the Phase 0 brief. The generation method is not in the repository, so the seed and the data cannot be independently reproduced yet. The generator author, date, and exact fault/event definitions are unknown.

The statement below replaces the earlier unknown status of the reported dataset:

- **Simulation or synthetic data: confirmed** for `data/raw/event_simulated_seed42.csv`.
- **Actual Team 254 ShopSabre IS408 data: not available and not confirmed.**
- **WinCNC export or log: not available and not confirmed.**
- **Another physical machine: not available and not confirmed.**
- **Unknown or mixed source: resolved for this file** — it is a two-machine simulation (lathe + router), not a mixture with real telemetry.

## 2. Classification key

| Class | Meaning |
|---|---|
| Confirmed | Evidence ties the source to the current dataset or to its origin. |
| Unconfirmed | Possible source, but no evidence exists yet. Needs verification. |
| Unavailable | Not present or not provided. Cannot be used now. |
| Unsafe or unapproved | Would need machine/controller access or permission that is not granted. Must not be used in Phase 0. |

## 3. Potential data sources

| Potential source | Classification | Provenance / availability status | Confirmation | Remaining questions / next step |
|---|---|---|---|---|
| `data/raw/event_simulated_seed42.csv` (current Phase 0 dataset) | **Confirmed — simulated** | Present locally; ignored by Git. 24,000 rows, 19 columns; 50% simulated lathe, 50% simulated router; seed 42 per filename and brief. | Confirmed by filename, `data_source = simulated` on all rows, and `SIM-*` machine IDs. | Ask the author for the generator code, units, label/event definitions, and timezone. |
| Generator script or metadata for the simulation | **Unavailable** | Not in the repository. Seed 42 cannot be reproduced from the repository alone. | No | Request the script, version, random seed, and list of injected events. |
| Real exports or logs from the current workflow | **Unavailable** | No real export files exist in the working tree, ignored paths, or Git history. | No | Ask the team whether real exports exist and whether they may be shared. |
| Existing WinCNC logs or exported history from the controller PC | **Unavailable** | Not provided and not inspected. Location, format, contents, and retention are unknown. No connection was attempted. | No | Ask the machine operator how logs are stored and whether read-only copies may be made. |
| WinCNC built-in read-only export or logging function | **Unconfirmed** | Not documented in this repository. Vendor documentation was not reviewed during this audit. No feature is assumed. | No | Obtain WinCNC documentation or vendor confirmation. Verify that any export is read-only and does not change controller state. |
| MTConnect | **Unconfirmed** | MTConnect is an open standard for publishing machine data (general knowledge). No adapter, agent, endpoint, or configuration is documented here for the ShopSabre IS408 or WinCNC. | No | Ask the team and vendor whether an MTConnect adapter exists. An adapter would be a new integration and needs approval and a read-only check. Do not probe the machine. |
| OPC UA | **Unconfirmed** | OPC UA is a general industrial communication standard (general knowledge). No OPC UA server is documented here for WinCNC. | No | Ask the vendor whether it is supported. Any use must be restricted to read-only and approved before a connection is considered. Do not probe the machine. |
| Additional sensors (for example vibration or current sensors) | **Unavailable** | None installed or listed. Installing sensors is outside Phase 0 scope. | No | Needs a separate decision, machine-owner approval, and a safety review. |
| VCarve Pro job files / CAM output | **Unconfirmed** | `README.md` names VCarve Pro as the CAM software. No files were provided. | No | Clarify whether files exist. CAM files describe planned jobs, not confirmed actual machine state. |
| Operator-maintained records (job sheets, shift notes) | **Unconfirmed** | Not provided. | No | Ask whether records exist. They may help label jobs or events if they are accurate. |
| Live connection to WinCNC or direct controller query | **Unsafe or unapproved** | No connection attempted. Phase 0 forbids connecting to WinCNC or the machine. Read-only behavior and side effects are not established. | No | Not permitted in Phase 0. Any later live read-only interface needs written approval, a safety and network review, and vendor confirmation. |

**Confirmed sources:** `data/raw/event_simulated_seed42.csv` only, and only as **simulated** data.

## 4. Evidence needed to confirm the simulation details

1. Generator script or notebook, with version and random seed (to confirm seed 42).
2. Definition of the simulated lathe (`hardinge_lathe`) and router (`shopsabre_router`) models.
3. Definition of the four fault types, events, active flag, `condition_label`, and `normal_regime_change`.
4. Units and valid ranges of the five sensor columns.
5. Timezone and clock source of `timestamp`.
6. Name of the person or tool that generated the file and the generation date.

Until these items are supplied, the data is confirmed simulated, but its field meanings and generation details remain unconfirmed.

## 5. Remaining questions

- Who generated this file, when, and with what code?
- Can the generator script confirm seed 42 and allow reproduction?
- Do units and valid ranges exist for all five sensors? Why are 319 `operating_load` values above 1.0 and 4 `vibration` values exactly 0?
- What are the exact definitions of the four fault types, an event, active, and `normal_regime_change`?
- What timezone applies to the timestamps, and what causes the session gaps?
- Will real Team 254 ShopSabre IS408 data be added later? If yes, who owns it and who approves its use?
- Does the team permit copying existing WinCNC logs or exports for this project?
- Does WinCNC or ShopSabre document any read-only data interface for this machine?
- Is there an approved storage location for real data outside Git?
