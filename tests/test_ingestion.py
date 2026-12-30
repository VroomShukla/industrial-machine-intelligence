import hashlib
import tempfile
import unittest
from pathlib import Path

from machine_intelligence.ingestion import IngestionError, ingest_csv
from machine_intelligence.schema import EXPECTED_COLUMNS
from machine_intelligence.validation import validate_dataset
from tests.helpers import load_report, make_row, timestamp_at, valid_lathe_rows, write_csv


class IngestionTests(unittest.TestCase):
    def test_ingest_reads_header_and_all_rows_without_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_csv(Path(tmp) / "sample.csv", valid_lathe_rows())
            before = path.read_bytes()
            raw = ingest_csv(path)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(raw.header, EXPECTED_COLUMNS)
            self.assertEqual(len(raw.records), 6)
            self.assertEqual([r.line_number for r in raw.records], [2, 3, 4, 5, 6, 7])
            self.assertEqual(raw.sha256, hashlib.sha256(before).hexdigest())
            self.assertEqual(raw.size_bytes, len(before))
            self.assertEqual(raw.records[0].fields[1], "SIM-LATHE-001")

    def test_missing_file_raises(self):
        with self.assertRaises(IngestionError):
            ingest_csv(Path("does_not_exist.csv"))

    def test_empty_file_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.csv"
            path.write_text("", encoding="utf-8")
            with self.assertRaises(IngestionError):
                ingest_csv(path)

    def test_wrong_field_count_is_an_error_and_row_is_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                handle.write(",".join(EXPECTED_COLUMNS) + "\n")
                handle.write("too,few,fields\n")
                handle.write(",".join(make_row()[c] for c in EXPECTED_COLUMNS) + "\n")
            raw = ingest_csv(path)
            self.assertEqual(len(raw.records), 2)
            report = validate_dataset(raw)
            self.assertEqual(report.rows_read, 2)
            self.assertIn("wrong_field_count", report.errors_by_code())
            self.assertFalse(report.is_valid)

    def test_missing_value_and_missing_token_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = [
                make_row(timestamp=timestamp_at(0), spindle_speed=""),
                make_row(timestamp=timestamp_at(1), temperature="NA"),
            ]
            report = load_report(write_csv(Path(tmp) / "missing.csv", rows))
            self.assertIn("missing_required_value", report.errors_by_code())
            self.assertIn("missing_value_token", report.errors_by_code())
            self.assertEqual(report.empty_cells_by_column["spindle_speed"], 1)
            self.assertEqual(report.missing_value_token_count, 1)
            self.assertEqual(report.required_empty_cells, 1)


if __name__ == "__main__":
    unittest.main()
