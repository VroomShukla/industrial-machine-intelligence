import csv
import io
import json
import shutil
import tempfile
import unittest
import xml.etree.ElementTree as ET
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from machine_intelligence.behavior import BehaviorError
from machine_intelligence.ml import main as ml_main
from machine_intelligence.ml_analysis import run_ml
from machine_intelligence.ml_features import FEATURE_NAMES
from machine_intelligence.ml_models import ML_METHODS, clear_dependency_cache, ml_dependencies_available
from machine_intelligence.pipeline import run_pipeline
from machine_intelligence.storage import sha256_file
from tests.helpers import event_row, make_row, timestamp_at, write_csv

HAS_ML = ml_dependencies_available()
LATHE = "SIM-LATHE-001"
EXPECTED_CSVS = {
    "ml_scaling.csv",
    "ml_pca_components.csv",
    "comparison_thresholds.csv",
    "comparison_metrics.csv",
    "comparison_per_event_detection.csv",
    "comparison_threshold_sensitivity.csv",
    "ml_false_positive_episodes.csv",
    "ml_training_flag_diagnostic.csv",
    "ml_evaluation_flags.csv",
}
EXPECTED_FIGURES = {
    "phase4_comparison_metrics.svg",
    "phase4_event_detection.svg",
    "phase4_threshold_sensitivity.svg",
}


def _fixture_rows() -> list[dict[str, str]]:
    def sensors(session_id: int, index: int) -> dict[str, str]:
        return {
            "spindle_speed": f"{1200.0 + session_id * 80.0 + index * 2.5:.4f}",
            "vibration": f"{1.5 + session_id * 0.10 + index * 0.02:.4f}",
            "temperature": f"{36.0 + session_id * 1.5 + index * 0.08:.4f}",
            "current": f"{8.5 + session_id * 0.20 + index * 0.02:.4f}",
            "operating_load": f"{0.60 + session_id * 0.02 + index * 0.003:.4f}",
        }

    rows: list[dict[str, str]] = []
    for index in range(6):
        rows.append(make_row(timestamp=timestamp_at(index), session_id="0", **sensors(0, index)))
    for index in range(4):
        timestamp = timestamp_at(120 + index)
        if index == 1:
            rows.append(event_row(
                [f"{LATHE}-EV010"],
                ["increased_vibration"],
                timestamp=timestamp,
                session_id="1",
                condition_label="increased_vibration",
                **sensors(1, index),
            ))
        else:
            rows.append(make_row(timestamp=timestamp, session_id="1", **sensors(1, index)))
    return rows


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@unittest.skipUnless(HAS_ML, "Optional Phase 4 ML dependencies are not installed.")
class MLOutputTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.raw_path = write_csv(self.tmp / "raw.csv", _fixture_rows())
        self.processed_dir = self.tmp / "processed"
        result = run_pipeline(self.raw_path, self.processed_dir)
        self.assertTrue(result.ok, result.report.errors)
        self.raw_hash_before = sha256_file(self.raw_path)

    def tearDown(self):
        self._tmp.cleanup()

    def test_outputs_are_written_valid_and_do_not_touch_inputs(self):
        output_dir = self.tmp / "ml"
        figures_dir = self.tmp / "figures"
        result = run_ml(self.processed_dir, output_dir, figures_dir)
        summary = result.summary
        self.assertEqual(summary["analysis"]["phase"], 4)
        self.assertEqual(summary["analysis"]["data_status"], "simulated")
        self.assertEqual(summary["dataset"]["row_count"], 10)
        self.assertEqual(summary["dataset"]["training_row_count"], 6)
        self.assertEqual(summary["dataset"]["evaluation_row_count"], 4)
        self.assertEqual(summary["dataset"]["feature_count"], 10)
        self.assertEqual(summary["split"]["matches_phase3"], True)
        self.assertEqual(summary["split"]["machines"][LATHE]["train_session_ids"], [0])
        self.assertEqual(summary["split"]["machines"][LATHE]["eval_session_ids"], [1])
        self.assertEqual(set(summary["models"][LATHE]), set(ML_METHODS))
        self.assertEqual(summary["models"][LATHE]["pca_reconstruction"]["n_components_available"], 6)
        self.assertIn("-score_samples(X)", summary["models"][LATHE]["isolation_forest"]["score_definition"])
        self.assertEqual(summary["models"][LATHE]["knn_distance"]["k_training"], 5)
        self.assertEqual(summary["models"][LATHE]["knn_distance"]["k_evaluation"], 6)
        self.assertEqual(set(summary["feature_models"][LATHE]["features"]), set(FEATURE_NAMES))
        self.assertEqual(len(summary["comparison_metrics"]), 6)
        self.assertEqual(len(summary["comparison_thresholds"]), 6)
        self.assertEqual(len(summary["threshold_sensitivity"]), 12)
        self.assertEqual(len(summary["comparison_threshold_sensitivity"]), 24)
        self.assertEqual(len(summary["per_event_detection"]), 3)
        self.assertEqual(len(summary["comparison_per_event_detection"]), 6)
        self.assertEqual(len(summary["training_flag_diagnostic"]), 3)
        self.assertEqual(len(summary["improvement_checks"]), 9)

        for method in ML_METHODS:
            threshold = summary["thresholds"][LATHE][method]
            diagnostic = next(
                row for row in summary["training_flag_diagnostic"] if row["method"] == method
            )
            self.assertEqual(diagnostic["flagged_training_rows"], threshold["training_flagged_rows"])
            self.assertEqual(
                diagnostic["active_event_rows_flagged"]
                + diagnostic["normal_rows_flagged"]
                + diagnostic["normal_regime_change_rows_flagged"],
                threshold["training_flagged_rows"],
            )
            primary = next(
                row for row in summary["comparison_metrics"]
                if row["method"] == method and row["source_phase"] == 4
            )
            sensitivity = next(
                row for row in summary["comparison_threshold_sensitivity"]
                if row["method"] == method
                and row["source_phase"] == 4
                and abs(float(row["train_alarm_rate"]) - 0.05) < 1e-12
            )
            for field in ("threshold", "flagged_record_count", "precision", "f1_score",
                          "detected_events", "event_recall", "false_positive_episodes"):
                self.assertEqual(sensitivity[field], primary[field], field)

        self.assertEqual({p.name for p in output_dir.glob("*.csv")}, EXPECTED_CSVS)
        self.assertEqual({p.name for p in figures_dir.glob("*.svg")}, EXPECTED_FIGURES)
        with (output_dir / "comparison_metrics.csv").open(encoding="utf-8", newline="") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 6)
        with (output_dir / "comparison_thresholds.csv").open(encoding="utf-8", newline="") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 6)
        with (output_dir / "comparison_per_event_detection.csv").open(encoding="utf-8", newline="") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 6)
        with (output_dir / "comparison_threshold_sensitivity.csv").open(encoding="utf-8", newline="") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 24)
        with (output_dir / "ml_scaling.csv").open(encoding="utf-8", newline="") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 10)
        with (output_dir / "ml_pca_components.csv").open(encoding="utf-8", newline="") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 6)
        with (output_dir / "ml_training_flag_diagnostic.csv").open(encoding="utf-8", newline="") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 3)
        with (output_dir / "ml_evaluation_flags.csv").open(encoding="utf-8", newline="") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 4)
        with (output_dir / "ml_false_positive_episodes.csv").open(encoding="utf-8", newline="") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), len(summary["false_positive_episodes"]))

        saved = json.loads((output_dir / "phase4_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, summary)
        self.assertNotIn("evaluation_flags", saved)
        for figure in sorted(figures_dir.glob("*.svg")):
            text = figure.read_text(encoding="utf-8")
            root = ET.fromstring(text)
            self.assertTrue(root.tag.endswith("svg"))
            self.assertNotIn("nan", text.lower())
            self.assertIn("simulated", text.lower())
        self.assertEqual(sha256_file(self.raw_path), self.raw_hash_before)
        manifest = json.loads((self.processed_dir / "manifest.json").read_text(encoding="utf-8"))
        for relative, info in manifest["processed_files"].items():
            self.assertEqual(sha256_file(self.processed_dir / relative), info["sha256"])

    def test_ml_outputs_are_deterministic(self):
        out_a, fig_a = self.tmp / "a_out", self.tmp / "a_fig"
        out_b, fig_b = self.tmp / "b_out", self.tmp / "b_fig"
        run_ml(self.processed_dir, out_a, fig_a)
        run_ml(self.processed_dir, out_b, fig_b)
        for folder_a, folder_b in ((out_a, out_b), (fig_a, fig_b)):
            files_a = sorted(path.name for path in folder_a.iterdir())
            files_b = sorted(path.name for path in folder_b.iterdir())
            self.assertEqual(files_a, files_b)
            for name in files_a:
                self.assertEqual((folder_a / name).read_bytes(), (folder_b / name).read_bytes(), name)

    def test_missing_and_tampered_processed_outputs_raise_clear_errors(self):
        with self.assertRaises(BehaviorError):
            run_ml(self.tmp / "missing", self.tmp / "out", self.tmp / "fig")
        tampered = self.tmp / "tampered"
        shutil.copytree(self.processed_dir, tampered)
        sample_path = tampered / "samples" / f"{LATHE}.jsonl"
        original = sample_path.read_text(encoding="utf-8")
        changed = original.replace('"spindle_speed":1200.0', '"spindle_speed":1201.0', 1)
        self.assertNotEqual(changed, original)
        sample_path.write_text(changed, encoding="utf-8", newline="\n")
        with self.assertRaises(BehaviorError) as context:
            run_ml(tampered, self.tmp / "out", self.tmp / "fig")
        self.assertIn("Checksum mismatch", str(context.exception))

    def test_cli_success_failure_and_dependency_error(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        out_dir, fig_dir = self.tmp / "cli_out", self.tmp / "cli_fig"
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = ml_main([
                "--processed-dir", str(self.processed_dir),
                "--output-dir", str(out_dir),
                "--figures-dir", str(fig_dir),
            ])
        self.assertEqual(code, 0)
        self.assertIn("MACHINE LEARNING COMPLETE", stdout.getvalue())
        self.assertIn(f"{LATHE} / pca_reconstruction", stdout.getvalue())
        self.assertEqual(stderr.getvalue(), "")
        self.assertTrue((out_dir / "phase4_summary.json").is_file())
        self.assertEqual(len(list(fig_dir.glob("*.svg"))), 3)

        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = ml_main([
                "--processed-dir", str(self.tmp / "missing"),
                "--output-dir", str(out_dir),
                "--figures-dir", str(fig_dir),
            ])
        self.assertEqual(code, 1)
        self.assertIn("ML ERROR", stderr.getvalue())

        clear_dependency_cache()
        stdout, stderr = io.StringIO(), io.StringIO()
        try:
            with patch("machine_intelligence.ml_models.importlib.import_module",
                       side_effect=ImportError("simulated missing optional package")):
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    code = ml_main([
                        "--processed-dir", str(self.processed_dir),
                        "--output-dir", str(out_dir),
                        "--figures-dir", str(fig_dir),
                    ])
        finally:
            clear_dependency_cache()
        self.assertEqual(code, 1)
        self.assertIn("ML DEPENDENCY ERROR", stderr.getvalue())
        self.assertIn("requirements-phase4.txt", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
