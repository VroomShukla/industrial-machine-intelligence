import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from machine_intelligence.cli import main
from machine_intelligence.schema import EXPECTED_COLUMNS
from tests.helpers import valid_lathe_rows, write_csv


class CliTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def run_cli(self, argv):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_validate_valid_file_returns_zero_and_writes_optional_report(self):
        path = write_csv(self.tmp / "valid.csv", valid_lathe_rows())
        report_path = self.tmp / "report.json"
        code, out, err = self.run_cli(["validate", "--input", str(path), "--report", str(report_path)])
        self.assertEqual(code, 0)
        self.assertIn("RESULT: VALID", out)
        self.assertEqual(err, "")
        self.assertTrue(report_path.exists())

    def test_run_valid_file_returns_zero_and_writes_outputs(self):
        path = write_csv(self.tmp / "valid.csv", valid_lathe_rows())
        out_dir = self.tmp / "out"
        code, out, err = self.run_cli(["run", "--input", str(path), "--output-dir", str(out_dir)])
        self.assertEqual(code, 0)
        self.assertIn("processed data written", out)
        self.assertEqual(err, "")
        self.assertTrue((out_dir / "manifest.json").exists())

    def test_run_invalid_file_returns_one_and_writes_no_outputs(self):
        columns = tuple(c for c in EXPECTED_COLUMNS if c != "temperature")
        path = write_csv(self.tmp / "invalid.csv", valid_lathe_rows(), columns=columns)
        out_dir = self.tmp / "out"
        code, out, err = self.run_cli(["run", "--input", str(path), "--output-dir", str(out_dir)])
        self.assertEqual(code, 1)
        self.assertIn("no processed outputs were written", out)
        self.assertFalse(out_dir.exists())

    def test_missing_input_file_returns_one(self):
        code, out, err = self.run_cli(["validate", "--input", str(self.tmp / "missing.csv")])
        self.assertEqual(code, 1)
        self.assertIn("INGESTION ERROR", err)


if __name__ == "__main__":
    unittest.main()
