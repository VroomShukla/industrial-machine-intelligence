"""Command-line interface: validate or run the Phase 1 data pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .analysis import run_analysis
from .behavior import BehaviorError
from .ingestion import IngestionError, ingest_csv
from .pipeline import run_pipeline
from .schema import EXPECTED_COLUMNS
from .storage import write_validation_report
from .validation import Issue, ValidationReport, validate_dataset

DEFAULT_INPUT = Path("data/raw/event_simulated_seed42.csv")
DEFAULT_OUTPUT_DIR = Path("data/processed")
DEFAULT_ANALYSIS_DIR = Path("data/analysis")
DEFAULT_FIGURES_DIR = Path("reports/figures")


def _print_issue_groups(report: ValidationReport) -> None:
    for label, issues in (("Errors", report.errors), ("Warnings", report.warnings)):
        if not issues:
            continue
        print(f"{label} by code:")
        by_code: dict[str, list[Issue]] = {}
        for issue in issues:
            by_code.setdefault(issue.code, []).append(issue)
        for code in sorted(by_code):
            items = by_code[code]
            print(f"  - {code}: {len(items)}")
            for issue in items[:2]:
                location = f"line {issue.line}" if issue.line is not None else "file"
                column = f", column {issue.column}" if issue.column else ""
                print(f"      {location}{column}: {issue.message}")
            if len(items) > 2:
                print(f"      ... {len(items) - 2} more with code {code}")


def print_report_summary(report: ValidationReport) -> None:
    print(f"Rows read: {report.rows_read}")
    print(f"Errors: {len(report.errors)}; rows with errors: {report.rows_with_errors}")
    print(f"Warnings: {len(report.warnings)}")
    _print_issue_groups(report)
    print("Missing values:")
    for column in EXPECTED_COLUMNS:
        count = report.empty_cells_by_column.get(column, 0)
        label = "empty (structural when inactive)" if column in ("active_event_ids", "active_fault_types") else "empty"
        print(f"  {column}: {count} {label}")
    print(f"  required empty cells: {report.required_empty_cells}; missing-value tokens: {report.missing_value_token_count}")
    print(
        "Duplicates: "
        f"exact rows={report.duplicate_exact_row_count}, "
        f"(machine_id, timestamp) pairs={report.duplicate_machine_timestamp_count}"
    )
    print("Machines:")
    for machine_id, stats in report.machine_summary.items():
        print(
            f"  {machine_id} ({stats['machine_type']}): rows={stats['rows']}, sessions={stats['sessions']}, "
            f"active_rows={stats['active_rows']}, events={stats['events']}"
        )


def _source_lines(report: ValidationReport) -> None:
    print(f"Dataset: {report.source_path}")
    print(f"SHA-256: {report.source_sha256}")
    print(f"Size: {report.source_size_bytes} bytes; columns: {len(report.header)}")


def _cmd_validate(args: argparse.Namespace) -> int:
    try:
        raw = ingest_csv(args.input)
    except IngestionError as exc:
        print(f"INGESTION ERROR: {exc}", file=sys.stderr)
        return 1
    report = validate_dataset(raw)
    _source_lines(report)
    print_report_summary(report)
    if args.report is not None:
        path = write_validation_report(report, args.report)
        print(f"Validation report written to: {path.as_posix()}")
    if report.is_valid:
        print("RESULT: VALID" + (f" ({len(report.warnings)} warnings)" if report.warnings else ""))
        return 0
    print("RESULT: INVALID")
    return 1


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        result = run_pipeline(args.input, args.output_dir)
    except IngestionError as exc:
        print(f"INGESTION ERROR: {exc}", file=sys.stderr)
        return 1
    report = result.report
    _source_lines(report)
    print_report_summary(report)
    if not result.ok:
        print("RESULT: INVALID — no processed outputs were written.")
        return 1
    assert result.processed is not None and result.outputs is not None
    print("RESULT: VALID — processed data written.")
    print(f"Row count: {result.processed.total_rows}; active rows: {result.processed.active_rows} "
          f"({100.0 * result.processed.active_rows / result.processed.total_rows:.6f}%)")
    print(f"Sessions: {len(result.processed.sessions)}; events: {result.processed.event_count}; "
          f"machines: {len(result.processed.machines)}")
    print(f"Manifest: {result.outputs['manifest']}")
    print(f"Validation report: {result.outputs['validation_report']}")
    print(f"Sessions table: {result.outputs['sessions']}")
    for machine_id, path in result.outputs["samples"].items():  # type: ignore[union-attr]
        print(f"Samples ({machine_id}): {path}")
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    try:
        result = run_analysis(args.processed_dir, args.output_dir, args.figures_dir)
    except BehaviorError as exc:
        print(f"ANALYSIS ERROR: {exc}", file=sys.stderr)
        return 1
    dataset = result.summary["dataset"]
    events = result.summary["event_summary"]
    unusual = result.summary["unusual_records"]
    by_flag: dict[str, int] = {}
    for record in unusual:  # type: ignore[union-attr]
        by_flag[record["flag"]] = by_flag.get(record["flag"], 0) + 1
    print("RESULT: ANALYSIS COMPLETE — Phase 2 outputs written.")
    print(f"Processed input: {Path(args.processed_dir).as_posix()}")
    print(f"Rows: {dataset['row_count']}; active rows: {dataset['active_row_count']} "
          f"({float(dataset['active_percentage']):.6f}%)")
    print(f"Machines: {dataset['machine_count']}; sessions: {dataset['session_count']}; "
          f"events: {dataset['event_count']}; overlap pairs: {events['overlap_pair_count']}; "
          f"double-event rows: {events['double_event_rows']}")
    print(f"Regime-change runs: {len(result.summary['regime_runs'])}; "
          f"unusual records kept: {len(unusual)} ({by_flag})")
    print(f"Analysis summary: {result.outputs['summary']}")
    for name, path in result.outputs["csv"].items():  # type: ignore[union-attr]
        print(f"CSV ({name}): {path}")
    for path in result.outputs["figures"]:  # type: ignore[union-attr]
        print(f"Figure: {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m machine_intelligence",
        description="Machine data pipeline (Phase 1) and behavior analysis (Phase 2) for simulated CNC machine data. Read-only on raw input.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser("validate", help="Validate the CSV and print errors/warnings.")
    validate_parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Raw CSV path.")
    validate_parser.add_argument("--report", type=Path, default=None, help="Optional path for the full JSON validation report.")
    validate_parser.set_defaults(func=_cmd_validate)

    run_parser = subparsers.add_parser("run", help="Validate, process, and store the dataset.")
    run_parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Raw CSV path.")
    run_parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for processed outputs.")
    run_parser.set_defaults(func=_cmd_run)

    analyze_parser = subparsers.add_parser(
        "analyze", help="Analyze processed outputs (Phase 2 machine behavior). Reads only processed data."
    )
    analyze_parser.add_argument("--processed-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                                help="Directory with Phase 1 processed outputs.")
    analyze_parser.add_argument("--output-dir", type=Path, default=DEFAULT_ANALYSIS_DIR,
                                help="Directory for Phase 2 JSON/CSV outputs.")
    analyze_parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR,
                                help="Directory for Phase 2 SVG figures.")
    analyze_parser.set_defaults(func=_cmd_analyze)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
