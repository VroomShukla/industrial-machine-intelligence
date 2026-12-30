import csv
import io
import json
import shutil
import tempfile
import unittest
import xml.etree.ElementTree as ET
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from machine_intelligence.analysis import run_analysis
from machine_intelligence.behavior import BehaviorError, load_processed
from machine_intelligence.cli import main
from machine_intelligence.pipeline import run_pipeline
from machine_intelligence.storage import sha256_file
from tests.helpers import valid_lathe_rows, write_csv

EXPECTED_FIGURES = {
    "fig1_sensor_distributions.svg",
    "fig2_session_overview.svg",
    "fig3_event_timeline.svg",
    "fig4_state_profiles.svg",
    "fig5_event_type_effects.svg",
    "fig6_machine_comparison.svg",
}
EXPECTED_CSVS = {
    "sessions_analysis.csv",
    "session_sensor_summary.csv",
    "events_analysis.csv",
    "event_overlaps.csv",
    "regime_runs.csv",
    "unusual_records.csv",
    "sensor_summary.csv",
}


class AnalysisOutputTests(unittest.TestCase):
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

    def test_analysis_writes_all_outputs_and_valid_svg(self):
        output_dir = self.tmp / "analysis"
        figures_dir = self.tmp / "figures"
        result = run_analysis(self.processed_dir, output_dir, figures_dir)
        self.assertEqual(result.summary["dataset"]["row_count"], 6)
        self.assertEqual(result.summary["dataset"]["session_count"], 2)
        self.assertEqual(result.summary["dataset"]["event_count"], 2)
        self.assertEqual(result.summary["event_summary"]["double_event_rows"], 1)
        self.assertEqual(len(result.summary["regime_runs"]), 1)
        self.assertEqual(len(result.summary["unusual_records"]), 0)

        self.assertTrue((output_dir / "phase2_summary.json").is_file())
        self.assertEqual({p.name for p in output_dir.glob("*.csv")}, EXPECTED_CSVS)
        self.assertEqual({p.name for p in figures_dir.glob("*.svg")}, EXPECTED_FIGURES)
        with (output_dir / "sessions_analysis.csv").open(encoding="utf-8", newline="") as handle:
            sessions = list(csv.DictReader(handle))
        self.assertEqual(len(sessions), 2)
        self.assertEqual(sessions[0]["session_key"], "SIM-LATHE-001:0")
        self.assertEqual(sessions[0]["sample_count"], "5")
        self.assertEqual(sessions[0]["event_ids"], "SIM-LATHE-001-EV001|SIM-LATHE-001-EV002")
        self.assertEqual(sessions[1]["gap_before_seconds"], "116.000000")
        with (output_dir / "events_analysis.csv").open(encoding="utf-8", newline="") as handle:
            events = list(csv.DictReader(handle))
        self.assertEqual(len(events), 2)
        self.assertEqual({e["fault_type"] for e in events}, {"temperature_anomaly", "increased_current"})
        self.assertEqual({e["always_overlapped"] for e in events}, {"false"})
        with (output_dir / "event_overlaps.csv").open(encoding="utf-8", newline="") as handle:
            overlaps = list(csv.DictReader(handle))
        self.assertEqual(len(overlaps), 1)
        self.assertEqual(overlaps[0]["shared_sample_count"], "1")
        with (output_dir / "sensor_summary.csv").open(encoding="utf-8", newline="") as handle:
            sensor_rows = list(csv.DictReader(handle))
        self.assertEqual(len(sensor_rows), 7 * 5)
        with (output_dir / "session_sensor_summary.csv").open(encoding="utf-8", newline="") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 2 * 5)

        for figure in sorted(figures_dir.glob("*.svg")):
            text = figure.read_text(encoding="utf-8")
            root = ET.fromstring(text)  # must be well-formed XML
            self.assertTrue(root.tag.endswith("svg"))
            self.assertNotIn("nan", text.lower())
            self.assertIn("simulated", text.lower())

        summary = json.loads((output_dir / "phase2_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary, result.summary)
        self.assertEqual(summary["analysis"]["active_definition"], "active_event_count > 0")
        # Analysis must not modify the raw CSV or processed outputs.
        self.assertEqual(sha256_file(self.raw_path), self.raw_hash_before)
        manifest = json.loads((self.processed_dir / "manifest.json").read_text(encoding="utf-8"))
        for relative, info in manifest["processed_files"].items():
            self.assertEqual(sha256_file(self.processed_dir / relative), info["sha256"])

    def test_analysis_is_deterministic(self):
        out_a, fig_a = self.tmp / "a_out", self.tmp / "a_fig"
        out_b, fig_b = self.tmp / "b_out", self.tmp / "b_fig"
        run_analysis(self.processed_dir, out_a, fig_a)
        run_analysis(self.processed_dir, out_b, fig_b)
        for folder_a, folder_b in ((out_a, out_b), (fig_a, fig_b)):
            files_a = sorted(p.name for p in folder_a.iterdir())
            files_b = sorted(p.name for p in folder_b.iterdir())
            self.assertEqual(files_a, files_b)
            for name in files_a:
                self.assertEqual((folder_a / name).read_bytes(), (folder_b / name).read_bytes(), name)

    def test_missing_processed_outputs_raise_clear_error(self):
        with self.assertRaises(BehaviorError) as context:
            load_processed(self.tmp / "does_not_exist")
        self.assertIn("machine_intelligence run", str(context.exception))
        with self.assertRaises(BehaviorError):
            run_analysis(self.tmp / "does_not_exist", self.tmp / "out", self.tmp / "fig")

    def test_tampered_processed_file_is_rejected(self):
        tampered = self.tmp / "tampered_processed"
        shutil.copytree(self.processed_dir, tampered)
        sample_path = tampered / "samples" / "SIM-LATHE-001.jsonl"
        original = sample_path.read_text(encoding="utf-8")
        changed = original.replace("1200.0", "1201.0", 1)
        self.assertNotEqual(changed, original)
        sample_path.write_text(changed, encoding="utf-8", newline="\n")
        with self.assertRaises(BehaviorError) as context:
            load_processed(tampered)
        self.assertIn("Checksum mismatch", str(context.exception))

    def test_cli_analyze_success_and_failure(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        out_dir, fig_dir = self.tmp / "cli_out", self.tmp / "cli_fig"
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(["analyze", "--processed-dir", str(self.processed_dir),
                         "--output-dir", str(out_dir), "--figures-dir", str(fig_dir)])
        self.assertEqual(code, 0)
        self.assertIn("ANALYSIS COMPLETE", stdout.getvalue())
        self.assertEqual(stderr.getvalue(), "")
        self.assertTrue((out_dir / "phase2_summary.json").is_file())
        self.assertEqual(len(list(fig_dir.glob("*.svg"))), 6)

        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(["analyze", "--processed-dir", str(self.tmp / "missing"),
                         "--output-dir", str(out_dir), "--figures-dir", str(fig_dir)])
        self.assertEqual(code, 1)
        self.assertIn("ANALYSIS ERROR", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
