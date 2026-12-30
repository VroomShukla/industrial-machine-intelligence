import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from machine_intelligence.ingestion import ingest_csv
from machine_intelligence.pipeline import run_pipeline
from machine_intelligence.processing import ProcessingError, build_processed
from machine_intelligence.schema import EXPECTED_COLUMNS
from machine_intelligence.storage import sha256_file
from machine_intelligence.validation import validate_dataset
from tests.helpers import (
    event_row,
    make_row,
    timestamp_at,
    valid_lathe_rows,
    write_csv,
)


class ProcessingAndStorageTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_valid_pipeline_produces_documented_outputs(self):
        input_path = write_csv(self.tmp / "lathe.csv", valid_lathe_rows())
        output_dir = self.tmp / "processed"
        result = run_pipeline(input_path, output_dir)
        self.assertTrue(result.ok)
        self.assertEqual(result.report.errors, [])
        self.assertIsNotNone(result.processed)

        manifest_path = output_dir / "manifest.json"
        self.assertTrue(manifest_path.exists())
        self.assertTrue((output_dir / "validation_report.json").exists())
        self.assertTrue((output_dir / "sessions.csv").exists())
        sample_path = output_dir / "samples" / "SIM-LATHE-001.jsonl"
        self.assertTrue(sample_path.exists())

        samples = [json.loads(line) for line in sample_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(samples), 6)
        expected_keys = [
            "source_line", "timestamp", "timestamp_ns", "machine_id", "machine_type", "session_id",
            "session_key", "spindle_speed", "vibration", "temperature", "current", "operating_load",
            "condition_label", "is_anomaly", "is_active", "active_event_count", "active_event_ids",
            "active_fault_types", "fault_increased_vibration", "fault_temperature_anomaly",
            "fault_increased_current", "fault_multi_sensor_fault", "data_source",
        ]
        self.assertEqual(list(samples[0].keys()), expected_keys)
        self.assertEqual([s["source_line"] for s in samples], [2, 3, 4, 5, 6, 7])
        self.assertEqual([s["is_active"] for s in samples], [False, True, True, True, False, False])
        self.assertEqual(samples[0]["session_key"], "SIM-LATHE-001:0")
        self.assertEqual(samples[5]["session_key"], "SIM-LATHE-001:1")
        self.assertEqual(samples[2]["active_event_ids"], ["SIM-LATHE-001-EV001", "SIM-LATHE-001-EV002"])
        self.assertEqual(samples[2]["active_event_count"], 2)
        self.assertEqual(samples[2]["is_anomaly"], 1)
        self.assertEqual(samples[2]["condition_label"], "temperature_anomaly")
        for fault_type in ("increased_vibration", "temperature_anomaly", "increased_current", "multi_sensor_fault"):
            self.assertEqual(
                samples[2][f"fault_{fault_type}"],
                1 if fault_type in ("temperature_anomaly", "increased_current") else 0,
            )

        with (output_dir / "sessions.csv").open(encoding="utf-8", newline="") as handle:
            sessions = list(csv.DictReader(handle))
        self.assertEqual(len(sessions), 2)
        self.assertEqual(sessions[0]["session_key"], "SIM-LATHE-001:0")
        self.assertEqual(sessions[0]["row_count"], "5")
        self.assertEqual(sessions[0]["active_row_count"], "3")
        self.assertEqual(sessions[1]["session_key"], "SIM-LATHE-001:1")
        self.assertEqual(sessions[1]["row_count"], "1")
        self.assertEqual(sessions[1]["active_row_count"], "0")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["row_count"], 6)
        self.assertEqual(manifest["active_row_count"], 3)
        self.assertEqual(manifest["event_count"], 2)
        self.assertEqual(manifest["session_count"], 2)
        self.assertEqual(manifest["machine_count"], 1)
        self.assertEqual(manifest["active_definition"], "active_event_count > 0")
        self.assertEqual(manifest["validation"]["warning_count"], 0)
        self.assertAlmostEqual(manifest["active_proportion"], 0.5)
        self.assertEqual(manifest["machines"][0]["processed_file"], "samples/SIM-LATHE-001.jsonl")
        for relative, info in manifest["processed_files"].items():
            target = output_dir / relative
            self.assertTrue(target.exists(), relative)
            self.assertEqual(info["sha256"], sha256_file(target))
            self.assertEqual(info["bytes"], target.stat().st_size)

        report = json.loads((output_dir / "validation_report.json").read_text(encoding="utf-8"))
        self.assertTrue(report["is_valid"])
        self.assertEqual(report["rows_read"], 6)

    def test_two_machines_keep_identity_and_sessions_separate(self):
        rows = [
            make_row(timestamp=timestamp_at(0), session_id="0"),
            make_row(timestamp=timestamp_at(1), session_id="0"),
            make_row(
                timestamp=timestamp_at(0, day=12), machine_id="SIM-ROUTER-001",
                machine_type="shopsabre_router", session_id="0",
            ),
            make_row(
                timestamp=timestamp_at(1, day=12), machine_id="SIM-ROUTER-001",
                machine_type="shopsabre_router", session_id="0",
            ),
        ]
        input_path = write_csv(self.tmp / "two_machines.csv", rows)
        output_dir = self.tmp / "out"
        result = run_pipeline(input_path, output_dir)
        self.assertTrue(result.ok, result.report.errors)
        self.assertEqual(set(result.processed.samples_by_machine), {"SIM-LATHE-001", "SIM-ROUTER-001"})

        with (output_dir / "sessions.csv").open(encoding="utf-8", newline="") as handle:
            sessions = list(csv.DictReader(handle))
        self.assertEqual(len(sessions), 2)
        self.assertEqual({s["session_id"] for s in sessions}, {"0"})
        self.assertEqual({s["session_key"] for s in sessions}, {"SIM-LATHE-001:0", "SIM-ROUTER-001:0"})
        self.assertEqual({(s["machine_id"], s["row_count"]) for s in sessions},
                         {("SIM-LATHE-001", "2"), ("SIM-ROUTER-001", "2")})
        for machine_id in ("SIM-LATHE-001", "SIM-ROUTER-001"):
            path = output_dir / "samples" / f"{machine_id}.jsonl"
            self.assertTrue(path.exists())
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(records), 2)
            self.assertTrue(all(r["machine_id"] == machine_id for r in records))
            self.assertTrue(all(r["session_key"] == f"{machine_id}:0" for r in records))
        manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["machine_count"], 2)
        self.assertEqual(manifest["session_count"], 2)
        self.assertEqual({m["machine_id"] for m in manifest["machines"]}, {"SIM-LATHE-001", "SIM-ROUTER-001"})

    def test_outputs_are_reproducible(self):
        input_path = write_csv(self.tmp / "repro.csv", valid_lathe_rows())
        out_a = self.tmp / "out_a"
        out_b = self.tmp / "out_b"
        result_a = run_pipeline(input_path, out_a)
        result_b = run_pipeline(input_path, out_b)
        self.assertTrue(result_a.ok and result_b.ok)
        manifest_a = json.loads((out_a / "manifest.json").read_text(encoding="utf-8"))
        manifest_b = json.loads((out_b / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest_a, manifest_b)
        self.assertEqual((out_a / "manifest.json").read_bytes(), (out_b / "manifest.json").read_bytes())
        for relative in manifest_a["processed_files"]:
            self.assertEqual((out_a / relative).read_bytes(), (out_b / relative).read_bytes())

    def test_invalid_dataset_produces_no_processed_outputs(self):
        from machine_intelligence.schema import EXPECTED_COLUMNS

        columns = tuple(c for c in EXPECTED_COLUMNS if c != "temperature")
        input_path = write_csv(self.tmp / "invalid.csv", valid_lathe_rows(), columns=columns)
        output_dir = self.tmp / "should_not_exist"
        result = run_pipeline(input_path, output_dir)
        self.assertFalse(result.ok)
        self.assertIsNone(result.processed)
        self.assertFalse(output_dir.exists())

    def test_build_processed_rejects_invalid_report(self):
        rows = [event_row(["SIM-LATHE-001-EV001"], ["temperature_anomaly"], timestamp=timestamp_at(0), is_anomaly="0")]
        input_path = write_csv(self.tmp / "bad.csv", rows)
        report = validate_dataset(ingest_csv(input_path))
        self.assertFalse(report.is_valid)
        with self.assertRaises(ProcessingError):
            build_processed(report)

    def test_sessions_do_not_merge_across_gaps(self):
        rows = [
            make_row(timestamp=timestamp_at(0), session_id="0"),
            make_row(timestamp=timestamp_at(1), session_id="0"),
            make_row(timestamp=timestamp_at(300), session_id="1"),
            make_row(timestamp=timestamp_at(301), session_id="1"),
        ]
        report = validate_dataset(ingest_csv(write_csv(self.tmp / "gaps.csv", rows)))
        self.assertTrue(report.is_valid)
        processed = build_processed(report)
        self.assertEqual(len(processed.sessions), 2)
        self.assertEqual(processed.sessions[0]["end_timestamp"], timestamp_at(1))
        self.assertEqual(processed.sessions[1]["start_timestamp"], timestamp_at(300))
        self.assertEqual(processed.sessions[0]["session_key"], "SIM-LATHE-001:0")
        self.assertEqual(processed.sessions[1]["session_key"], "SIM-LATHE-001:1")

    def test_processed_rows_use_expected_column_conversion(self):
        report = validate_dataset(ingest_csv(write_csv(self.tmp / "cols.csv", valid_lathe_rows())))
        processed = build_processed(report)
        sample = processed.samples_by_machine["SIM-LATHE-001"][0]
        for column in EXPECTED_COLUMNS:
            self.assertIn(column, sample)
        self.assertIsInstance(sample["spindle_speed"], float)
        self.assertIsInstance(sample["session_id"], int)
        self.assertIsInstance(sample["is_active"], bool)
        self.assertIsInstance(sample["active_event_ids"], list)


if __name__ == "__main__":
    unittest.main()
