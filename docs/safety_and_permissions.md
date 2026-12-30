# Safety and Permissions

- Status date: 2026-12-29
- Phase: Phase 0 (audit only).
- Current approvals: **none recorded.** No machine connection, data access, or sensor work was requested or performed during Phase 0.
- Data present: `data/raw/event_simulated_seed42.csv` (simulated only; ignored by Git). No real machine data exists in the repository.

## 1. Read-only monitoring requirements

The platform is a read-only monitoring and analysis system. It must never control the CNC machine or interfere with WinCNC.

**Hard rules:**

1. Never send commands, G-code, job files, resets, parameters, or settings to the machine, WinCNC, or any controller.
2. Never write to machine configuration, controller files, tool tables, PLC logic, calibration, or network settings.
3. Do not connect to WinCNC or the machine during Phase 0.
4. Use only data that is copied or exported through an approved read-only path.
5. If read-only behavior of a source cannot be proven, do not use that source.
6. Do not scan, probe, or test the machine network or controller ports.
7. Do not install software, drivers, agents, or certificates on the controller PC without written approval from the machine owner.
8. Do not install sensors or hardware without separate written approval and a safety review.
9. Data collection must not change machine timing, motion, safety systems, or availability.
10. This platform is not a safety system. Machine operation and safety remain with the operator and the existing safety equipment.
11. A failure of the platform or its storage must never affect machine operation.
12. Any live read-only connection in a later phase needs written approval, a network review, and vendor/operator confirmation before it starts.

## 2. Integration boundaries

| Level | Integration type | Status | Conditions |
|---|---|---|---|
| A | Offline analysis of approved data copies | Allowed in principle | A simulated dataset is present locally and is ignored by Git. Offline analysis of approved copies is allowed in principle. Real machine data still needs an approved copy and provenance. |
| B | Read-only copy of existing WinCNC logs or exports from an approved location | Not approved | Needs machine-owner approval, proof that the copy does not alter the controller, and provenance records. |
| C | Networked read-only data interface (for example MTConnect or OPC UA, if supported) | Not approved and unconfirmed | Needs vendor confirmation that it exists, written approval, network review, and proof of read-only behavior. Do not probe the machine. |
| D | Direct query, command, or any write to the controller | **Prohibited** | Never allowed for this platform. |
| E | Additional sensors or hardware | Out of scope for Phase 0 | Needs a separate proposal, machine-owner approval, and safety review. |

## 3. Required permissions

Approver roles below are proposed. The repository does not name the responsible people, so the team must confirm who approves each item.

| Permission | Why it is needed | Proposed approver | Status |
|---|---|---|---|
| Approval to use exported machine data for this project | Needed to audit and later process data | Machine owner/operator and Team 254 leadership | Not recorded |
| Written provenance statement for the reported dataset | Needed to confirm the source | Team 254 mentor or operator who supplied the file | Not obtained |
| Permission to copy existing WinCNC logs or exports in read-only mode | Needed for any future WinCNC-based source | Machine owner/operator and Team 254 mentor | Not requested |
| Approval of a storage location for raw and processed data | Needed to protect operational information | Team 254 leadership or mentor | Not obtained |
| Network/IT approval for any read-only network interface | Needed to prevent interference with the machine network | Machine owner, team leadership, and network administrator | Not requested |
| Vendor documentation or confirmation of read-only interfaces | Needed to confirm what the controller supports | Team 254 leadership to request from ShopSabre/WinCNC | Not obtained |
| Approval for additional sensors or hardware | Needed for safety and machine integrity | Machine owner and team leadership | Not requested |

## 4. Data-handling restrictions

1. **Keep originals immutable.** Never edit or overwrite a raw dataset. Compute and record a SHA-256 checksum when a file is received.
2. **Work on copies.** Keep original files in `data/raw/` and derived files in `data/processed/`. Document every transformation.
3. **Do not silently drop records.** If records are excluded, record the count, the rule, and the reason.
4. **Keep machine data out of Git.** `.gitignore` excludes `data/raw/*` and `data/processed/*`. Do not force-add machine data to Git. Do not change this rule without approval.
5. **Do not commit secrets.** No credentials, API keys, passwords, `.env` files, tokens, or private team information in the repository or reports.
6. **Treat machine data as sensitive.** Job names, part designs, toolpaths, production schedules, operator names, and machine identifiers may be private to Team 254. Share only with approved people.
7. **Protect personal and student information.** If a dataset contains names, student IDs, or similar data, redact or exclude them before sharing. Document what was removed.
8. **Minimize identifying details in shared docs.** Avoid serial numbers, hostnames, IP addresses, usernames, and file paths unless the team approves them.
9. **Label synthetic data.** Any future synthetic or test data must be clearly marked as synthetic. Never mix it with real machine data.
10. **Separate facts from assumptions.** Every report must show whether a statement is confirmed, unconfirmed, or unknown.
11. **Use approved storage with least privilege.** Access to raw data should go only to people who need it. No storage location has been approved yet.

## 5. Machine integration boundaries — quick list

**Must:**

- Use approved copies or exports.
- Record provenance for every dataset.
- Keep all access read-only.
- Keep human oversight of the machine.
- Stop and ask when a source or permission is unclear.

**Must not:**

- Connect to WinCNC or the machine in Phase 0.
- Send data, commands, or configuration changes to the machine.
- Change machine settings, network settings, or controller files.
- Disable or bypass safety systems.
- Install sensors or software without approval.
- Test or probe interfaces on the live machine.
- Publish machine data or team information without approval.

## 6. Open safety and permission questions

- Who is the machine owner/operator, and who has authority to approve data access?
- May existing WinCNC logs be copied? From where? Would that require touching the controller PC?
- What is Team 254's policy for storing and sharing machine data?
- Could the dataset contain private team, student, or job information?
- Does ShopSabre or WinCNC document a read-only data interface for this machine?
- Where will raw and processed data be stored, and who can access it?
