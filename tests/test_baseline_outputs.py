import csv
import io
import json
import shutil
import tempfile
import unittest
import xml.etree.ElementTree as ET
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from machine_intelligence.baseline_analysis import run_baselines
from machine_intelligence.behavior import BehaviorError
from machine_intelligence.cli import main
from machine_intelligence.pipeline import run_pipeline
from machine_intelligence.storage import sha256_file
from tests.helpers import valid_lathe_rows, write_csv

EXPECTED_CSVS = {
    "split_sessions.csv",
    "baseline_models.csv",
    "baseline_thresholds.csv",
    "training_flag_diagnostic.csv",
    "method_metrics.csv",
    "sensor_flag_counts.csv",
    "per_event_detection.csv",
    "false_positive_episodes.csv",
    "threshold_sensitivity.csv",
    "evaluation_flags.csv",
}
EXPECTED_FIGURES = {
    "phase3_method_metrics.svg",
    "phase3_event_detection.svg",
}


class BaselineOutputTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.raw_path = write_csv(self.tmp / "raw.csv", valid_lathe_rows())
        self.processed_dir = self.tmp / "processed"
        result = run_pipeline(self.raw_path, self.processed_dir)
        self.assertTrue(result.ok, result.report.errors)
        self.raw_hash_before = sha256_file(self.raw_path)

    def tearDown(self):
        self._tmp.cleanup()

    def test_outputs_are_written_valid_and_do_not_touch_inputs(self):
        output_dir = self.tmp / "baselines"
        figures_dir = self.tmp / "figures"
        result = run_baselines(self.processed_dir, output_dir, figures_dir)
        summary = result.summary
        self.assertEqual(summary["dataset"]["row_count"], 6)
        self.assertEqual(summary["dataset"]["training_row_count"], 5)
        self.assertEqual(summary["dataset"]["evaluation_row_count"], 1)
        self.assertEqual(summary["analysis"]["data_status"], "simulated")
        self.assertEqual(list(summary["metrics"]), ["SIM-LATHE-001"])
        self.assertIn("robust_mad", summary["metrics"]["SIM-LATHE-001"])
        self.assertEqual({p.name for p in output_dir.glob("*.csv")}, EXPECTED_CSVS)
        self.assertEqual({p.name for p in figures_dir.glob("*.svg")}, EXPECTED_FIGURES)

        with (output_dir / "split_sessions.csv").open(encoding="utf-8", newline="") as handle:
            split_rows = list(csv.DictReader(handle))
        self.assertEqual(len(split_rows), 2)
        self.assertEqual([row["split"] for row in split_rows], ["train", "eval"])
        self.assertEqual([row["row_count"] for row in split_rows], ["5", "1"])
        with (output_dir / "baseline_thresholds.csv").open(encoding="utf-8", newline="") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 3)
        with (output_dir / "training_flag_diagnostic.csv").open(encoding="utf-8", newline="") as handle:
            diagnostic_rows = list(csv.DictReader(handle))
        self.assertEqual(len(diagnostic_rows), 3)
        self.assertEqual(
            {row["method"] for row in diagnostic_rows},
            {"global_zscore", "robust_mad", "rolling_robust"},
        )
        for row in diagnostic_rows:
            category_flagged = sum(
                int(row[f"{category}_rows_flagged"])
                for category in ("active_event", "normal", "normal_regime_change")
            )
            self.assertEqual(int(row["flagged_training_rows"]), category_flagged)
        with (output_dir / "method_metrics.csv").open(encoding="utf-8", newline="") as handle:
            metric_rows = list(csv.DictReader(handle))
        self.assertEqual(len(metric_rows), 3)
        self.assertEqual({row["method"] for row in metric_rows},
                         {"global_zscore", "robust_mad", "rolling_robust"})
        with (output_dir / "evaluation_flags.csv").open(encoding="utf-8", newline="") as handle:
            flag_rows = list(csv.DictReader(handle))
        self.assertEqual(len(flag_rows), 1)
        self.assertEqual(flag_rows[0]["split"], "eval")
        with (output_dir / "per_event_detection.csv").open(encoding="utf-8", newline="") as handle:
            self.assertEqual(list(csv.DictReader(handle)), [])
        with (output_dir / "false_positive_episodes.csv").open(encoding="utf-8", newline="") as handle:
            self.assertEqual(list(csv.DictReader(handle)), [])
        with (output_dir / "threshold_sensitivity.csv").open(encoding="utf-8", newline="") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 12)

        for figure in sorted(figures_dir.glob("*.svg")):
            text = figure.read_text(encoding="utf-8")
            root = ET.fromstring(text)
            self.assertTrue(root.tag.endswith("svg"))
            self.assertNotIn("nan", text.lower())
            self.assertIn("simulated", text.lower())
        saved = json.loads((output_dir / "phase3_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, summary)
        self.assertNotIn("evaluation_flags", saved)
        self.assertEqual(sha256_file(self.raw_path), self.raw_hash_before)
        manifest = json.loads((self.processed_dir / "manifest.json").read_text(encoding="utf-8"))
        for relative, info in manifest["processed_files"].items():
            self.assertEqual(sha256_file(self.processed_dir / relative), info["sha256"])

    def test_baseline_outputs_are_deterministic(self):
        out_a, fig_a = self.tmp / "a_out", self.tmp / "a_fig"
        out_b, fig_b = self.tmp / "b_out", self.tmp / "b_fig"
        run_baselines(self.processed_dir, out_a, fig_a)
        run_baselines(self.processed_dir, out_b, fig_b)
        for folder_a, folder_b in ((out_a, out_b), (fig_a, fig_b)):
            files_a = sorted(p.name for p in folder_a.iterdir())
            files_b = sorted(p.name for p in folder_b.iterdir())
            self.assertEqual(files_a, files_b)
            for name in files_a:
                self.assertEqual((folder_a / name).read_bytes(), (folder_b / name).read_bytes(), name)

    def test_missing_and_tampered_processed_outputs_raise_clear_errors(self):
        with self.assertRaises(BehaviorError):
            run_baselines(self.tmp / "missing", self.tmp / "out", self.tmp / "fig")
        tampered = self.tmp / "tampered"
        shutil.copytree(self.processed_dir, tampered)
        sample_path = tampered / "samples" / "SIM-LATHE-001.jsonl"
        original = sample_path.read_text(encoding="utf-8")
        changed = original.replace("1200.0", "1201.0", 1)
        self.assertNotEqual(changed, original)
        sample_path.write_text(changed, encoding="utf-8", newline="\n")
        with self.assertRaises(BehaviorError) as context:
            run_baselines(tampered, self.tmp / "out", self.tmp / "fig")
        self.assertIn("Checksum mismatch", str(context.exception))

    def test_cli_baselines_success_and_failure(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        out_dir, fig_dir = self.tmp / "cli_out", self.tmp / "cli_fig"
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(["baselines", "--processed-dir", str(self.processed_dir),
                         "--output-dir", str(out_dir), "--figures-dir", str(fig_dir)])
        self.assertEqual(code, 0)
        self.assertIn("BASELINES COMPLETE", stdout.getvalue())
        self.assertIn("SIM-LATHE-001 / global_zscore", stdout.getvalue())
        self.assertEqual(stderr.getvalue(), "")
        self.assertTrue((out_dir / "phase3_summary.json").is_file())
        self.assertEqual(len(list(fig_dir.glob("*.svg"))), 2)

        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(["baselines", "--processed-dir", str(self.tmp / "missing"),
                         "--output-dir", str(out_dir), "--figures-dir", str(fig_dir)])
        self.assertEqual(code, 1)
        self.assertIn("BASELINE ERROR", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
