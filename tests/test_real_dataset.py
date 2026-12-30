import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from machine_intelligence.ingestion import ingest_csv
from machine_intelligence.pipeline import run_pipeline
from machine_intelligence.schema import EXPECTED_COLUMNS
from machine_intelligence.validation import validate_dataset

RAW_PATH = Path("data/raw/event_simulated_seed42.csv")
EXPECTED_SHA256 = "d8d5c2eb897068d913ab956172308b685a3df4626f7fb0f2468b4afa4f50d65f"


@unittest.skipUnless(
    RAW_PATH.exists(),
    "Raw dataset is Git-ignored and not present; full-dataset tests need data/raw/event_simulated_seed42.csv.",
)
class RealDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.output_dir = Path(cls._tmp.name) / "processed"
        cls.raw = ingest_csv(RAW_PATH)
        cls.report = validate_dataset(cls.raw)
        cls.result = run_pipeline(RAW_PATH, cls.output_dir)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_original_csv_is_present_and_unchanged(self):
        digest = hashlib.sha256(RAW_PATH.read_bytes()).hexdigest()
        self.assertEqual(digest, EXPECTED_SHA256)
        self.assertEqual(self.raw.sha256, EXPECTED_SHA256)
        self.assertEqual(RAW_PATH.stat().st_size, 4_775_415)

    def test_real_dataset_validates_with_expected_structure(self):
        self.assertEqual(self.report.header, EXPECTED_COLUMNS)
        self.assertEqual(self.report.rows_read, 24_000)
        self.assertEqual(len(self.report.parsed_rows), 24_000)
        self.assertTrue(self.report.is_valid)
        self.assertEqual(self.report.errors, [])
        self.assertEqual(self.report.warnings_by_code(), {"operating_load_above_one": 319, "vibration_zero": 4})
        self.assertEqual(len(self.report.warnings), 323)
        self.assertEqual(self.report.duplicate_exact_row_count, 0)
        self.assertEqual(self.report.duplicate_machine_timestamp_count, 0)
        self.assertEqual(self.report.required_empty_cells, 0)
        self.assertEqual(self.report.empty_cells_by_column["active_event_ids"], 19_658)
        self.assertEqual(self.report.empty_cells_by_column["active_fault_types"], 19_658)
        for column in EXPECTED_COLUMNS:
            if column not in ("active_event_ids", "active_fault_types"):
                self.assertEqual(self.report.empty_cells_by_column[column], 0)

    def test_real_dataset_machine_sessions_events_and_active_counts(self):
        self.assertEqual(self.report.machine_summary, {
            "SIM-LATHE-001": {"machine_type": "hardinge_lathe", "rows": 12_000, "sessions": 39, "active_rows": 2_453, "events": 19},
            "SIM-ROUTER-001": {"machine_type": "shopsabre_router", "rows": 12_000, "sessions": 43, "active_rows": 1_889, "events": 15},
        })
        self.assertEqual(self.result.report.errors, [])
        self.assertTrue(self.result.ok)
        self.assertEqual(self.result.processed.total_rows, 24_000)
        self.assertEqual(self.result.processed.active_rows, 4_342)
        self.assertEqual(self.result.processed.event_count, 34)
        self.assertEqual(len(self.result.processed.sessions), 82)
        self.assertEqual(len(self.result.processed.machines), 2)
        active_flags = [row.is_anomaly == 1 for row in self.report.parsed_rows]
        active_rule = [row.active_event_count > 0 for row in self.report.parsed_rows]
        self.assertEqual(active_flags, active_rule)
        self.assertEqual(sum(active_rule), 4_342)
        regime_rows = [row for row in self.report.parsed_rows if row.condition_label == "normal_regime_change"]
        self.assertEqual(len(regime_rows), 720)
        self.assertTrue(all(row.active_event_count == 0 and row.is_anomaly == 0 for row in regime_rows))
        non_normal = sum(1 for row in self.report.parsed_rows if row.condition_label != "normal")
        self.assertEqual(non_normal, 5_062)

    def test_real_dataset_processed_outputs(self):
        self.assertTrue(self.result.ok)
        manifest = json.loads((self.output_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["row_count"], 24_000)
        self.assertEqual(manifest["active_row_count"], 4_342)
        self.assertAlmostEqual(manifest["active_proportion"], 4_342 / 24_000)
        self.assertEqual(manifest["event_count"], 34)
        self.assertEqual(manifest["session_count"], 82)
        self.assertEqual(manifest["machine_count"], 2)
        self.assertEqual(manifest["source"]["sha256"], EXPECTED_SHA256)
        self.assertEqual(manifest["validation"]["warning_count"], 323)
        with (self.output_dir / "sessions.csv").open(encoding="utf-8", newline="") as handle:
            sessions = list(csv.DictReader(handle))
        self.assertEqual(len(sessions), 82)
        self.assertEqual(len({(s["machine_id"], s["session_id"]) for s in sessions}), 82)
        for machine_id in ("SIM-LATHE-001", "SIM-ROUTER-001"):
            path = self.output_dir / "samples" / f"{machine_id}.jsonl"
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 12_000)
            first = json.loads(lines[0])
            last = json.loads(lines[-1])
            self.assertEqual(first["machine_id"], machine_id)
            self.assertEqual(last["machine_id"], machine_id)
            self.assertTrue(all(json.loads(line)["machine_id"] == machine_id for line in lines[:50]))
        report = json.loads((self.output_dir / "validation_report.json").read_text(encoding="utf-8"))
        self.assertTrue(report["is_valid"])
        self.assertEqual(report["rows_read"], 24_000)
        self.assertEqual(len(report["issues"]), 323)
        # Pipeline run must not alter the raw file.
        self.assertEqual(hashlib.sha256(RAW_PATH.read_bytes()).hexdigest(), EXPECTED_SHA256)


if __name__ == "__main__":
    unittest.main()
