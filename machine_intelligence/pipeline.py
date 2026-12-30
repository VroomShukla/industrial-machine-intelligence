"""End-to-end Phase 1 pipeline: ingest, validate, process, and store."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .ingestion import RawDataset, ingest_csv
from .processing import ProcessedDataset, build_processed
from .storage import write_processed
from .validation import ValidationReport, validate_dataset


@dataclass
class PipelineResult:
    ok: bool
    raw: RawDataset
    report: ValidationReport
    processed: ProcessedDataset | None = None
    outputs: dict[str, object] | None = None


def run_pipeline(input_path: str | Path, output_dir: str | Path) -> PipelineResult:
    """Run the pipeline. Invalid data stops the run; no processed outputs are written."""
    raw = ingest_csv(input_path)
    report = validate_dataset(raw)
    if not report.is_valid:
        return PipelineResult(ok=False, raw=raw, report=report)
    processed = build_processed(report)
    outputs = write_processed(output_dir, raw, report, processed)
    return PipelineResult(ok=True, raw=raw, report=report, processed=processed, outputs=outputs)
