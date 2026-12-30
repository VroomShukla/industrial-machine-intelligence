"""Phase 4 command-line entry point: python -m machine_intelligence.ml.

All existing Phase 1-3 CLI commands remain unchanged in cli.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .baselines import BaselineError
from .behavior import BehaviorError
from .ml_analysis import MLError, run_ml
from .ml_models import (
    MLDependencyError,
    MLModelError,
    ML_METHODS,
)

DEFAULT_PROCESSED_DIR = Path("data/processed")
DEFAULT_ML_DIR = Path("data/ml")
DEFAULT_FIGURES_DIR = Path("reports/figures")


def _format_optional(value: object, digits: int = 3) -> str:
    return "n/a" if value is None else f"{float(value):.{digits}f}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m machine_intelligence.ml",
        description=(
            "Phase 4 machine-learning anomaly comparison on verified Phase 1 processed data. "
            "Reads processed data only; Phase 3 stays unchanged as the reference."
        ),
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=DEFAULT_PROCESSED_DIR,
        help="Directory with Phase 1 processed outputs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_ML_DIR,
        help="Directory for Phase 4 JSON/CSV outputs.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=DEFAULT_FIGURES_DIR,
        help="Directory for Phase 4 SVG figures.",
    )
    return parser


def _cmd_ml(args: argparse.Namespace) -> int:
    try:
        result = run_ml(args.processed_dir, args.output_dir, args.figures_dir)
    except MLDependencyError as exc:
        print(f"ML DEPENDENCY ERROR: {exc}", file=sys.stderr)
        return 1
    except (BehaviorError, BaselineError, MLError, MLModelError) as exc:
        print(f"ML ERROR: {exc}", file=sys.stderr)
        return 1
    summary = result.summary
    dataset = summary["dataset"]
    dependencies = summary["dependencies"]
    print("RESULT: MACHINE LEARNING COMPLETE — Phase 4 outputs written.")
    print(f"Processed input: {Path(args.processed_dir).as_posix()}")
    print(f"Split rule: {summary['split']['rule']} (matches Phase 3: {summary['split']['matches_phase3']})")
    print(
        f"Rows: {dataset['row_count']}; training rows: {dataset['training_row_count']}; "
        f"evaluation rows: {dataset['evaluation_row_count']}"
    )
    print(f"Primary training alarm budget: {100.0 * float(dataset['primary_train_alarm_rate']):.2f}%")
    print(
        f"Dependencies: Python {dependencies.get('python')}, NumPy {dependencies.get('numpy')}, "
        f"scikit-learn {dependencies.get('scikit-learn')}"
    )
    for machine_id, machine_metrics in summary["metrics"].items():  # type: ignore[union-attr]
        for method in ML_METHODS:
            metric = machine_metrics[method]
            events = metric["events"]
            print(
                f"  {machine_id} / {method}: flagged={metric['flagged_record_count']}, "
                f"precision={_format_optional(metric['precision'])}, "
                f"recall={_format_optional(metric['recall'])}, "
                f"F1={_format_optional(metric['f1_score'])}, "
                f"FPR={_format_optional(metric['false_positive_rate'], 4)}, "
                f"events={events['detected_event_count']}/{events['eval_event_count']} "
                f"(event recall {_format_optional(events['event_recall'])}), "
                f"false-positive episodes={metric['false_positive_episodes']['count']}"
            )
    print(f"Analysis summary: {result.outputs['summary']}")
    for name, path in result.outputs["csv"].items():  # type: ignore[union-attr]
        print(f"CSV ({name}): {path}")
    for path in result.outputs["figures"]:  # type: ignore[union-attr]
        print(f"Figure: {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return _cmd_ml(args)


if __name__ == "__main__":
    raise SystemExit(main())
