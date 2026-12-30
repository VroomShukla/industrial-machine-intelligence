"""Storage for processed outputs. All outputs are deterministic and Git-ignored."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

from .ingestion import RawDataset
from .processing import ProcessedDataset
from .schema import (
    ACTIVE_DEFINITION,
    EXPECTED_COLUMNS,
    PIPELINE_VERSION,
    SCHEMA_VERSION,
    SESSION_KEY_FORMAT,
)
from .validation import ValidationReport

SESSION_FIELDS: tuple[str, ...] = (
    "machine_id",
    "machine_type",
    "session_id",
    "session_key",
    "row_count",
    "active_row_count",
    "start_timestamp",
    "end_timestamp",
    "first_source_line",
    "last_source_line",
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def write_validation_report(report: ValidationReport, path: str | Path) -> Path:
    path = Path(path)
    write_json(path, report.to_dict())
    return path


def _safe_stem(machine_id: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", machine_id).strip("._-")
    return stem or "machine"


def write_processed(output_dir: str | Path, raw: RawDataset, report: ValidationReport,
                    processed: ProcessedDataset) -> dict[str, object]:
    """Write per-machine JSONL, sessions.csv, validation report, and manifest."""
    output_dir = Path(output_dir)
    samples_dir = output_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    used_stems: set[str] = set()
    machine_files: dict[str, str] = {}
    for machine_id, samples in processed.samples_by_machine.items():
        stem = _safe_stem(machine_id)
        base = stem
        counter = 2
        while stem.lower() in used_stems:
            stem = f"{base}_{counter}"
            counter += 1
        used_stems.add(stem.lower())
        relative = f"samples/{stem}.jsonl"
        machine_files[machine_id] = relative
        lines = [json.dumps(sample, ensure_ascii=False, separators=(",", ":")) for sample in samples]
        content = "\n".join(lines) + "\n"
        (output_dir / relative).write_text(content, encoding="utf-8", newline="\n")

    sessions_path = output_dir / "sessions.csv"
    with sessions_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SESSION_FIELDS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(processed.sessions)

    report_path = output_dir / "validation_report.json"
    write_validation_report(report, report_path)

    generated = [machine_files[mid] for mid in processed.samples_by_machine] + ["sessions.csv", "validation_report.json"]
    processed_files: dict[str, dict[str, object]] = {}
    for relative in sorted(generated):
        file_path = output_dir / relative
        processed_files[relative] = {
            "sha256": sha256_file(file_path),
            "bytes": file_path.stat().st_size,
        }

    machines_manifest = []
    for machine in processed.machines:
        entry = dict(machine)
        entry["processed_file"] = machine_files[str(machine["machine_id"])]
        entry["processed_sha256"] = processed_files[entry["processed_file"]]["sha256"]
        machines_manifest.append(entry)

    manifest: dict[str, object] = {
        "pipeline_version": PIPELINE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "source": {
            "path": raw.path.as_posix(),
            "sha256": raw.sha256,
            "size_bytes": raw.size_bytes,
            "row_count": report.rows_read,
        },
        "columns": list(EXPECTED_COLUMNS),
        "active_definition": ACTIVE_DEFINITION,
        "session_key_format": SESSION_KEY_FORMAT,
        "row_count": processed.total_rows,
        "active_row_count": processed.active_rows,
        "active_proportion": (processed.active_rows / processed.total_rows) if processed.total_rows else 0.0,
        "event_count": processed.event_count,
        "session_count": len(processed.sessions),
        "machine_count": len(processed.machines),
        "machines": machines_manifest,
        "sessions_file": "sessions.csv",
        "validation_report_file": "validation_report.json",
        "validation": {
            "error_count": len(report.errors),
            "warning_count": len(report.warnings),
            "warnings_by_code": report.warnings_by_code(),
        },
        "processed_files": processed_files,
    }
    manifest_path = output_dir / "manifest.json"
    write_json(manifest_path, manifest)

    return {
        "output_dir": output_dir.as_posix(),
        "manifest": manifest_path.as_posix(),
        "validation_report": report_path.as_posix(),
        "sessions": sessions_path.as_posix(),
        "samples": {mid: (output_dir / rel).as_posix() for mid, rel in machine_files.items()},
    }
