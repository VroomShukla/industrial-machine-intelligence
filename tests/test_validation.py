import tempfile
import unittest
from pathlib import Path

from machine_intelligence.processing import build_processed
from tests.helpers import (
    event_row,
    load_report,
    make_row,
    timestamp_at,
    valid_lathe_rows,
    write_csv,
)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def report_for(self, rows, name="data.csv", columns=None):
        if columns is None:
            return load_report(write_csv(self.tmp / name, rows))
        return load_report(write_csv(self.tmp / name, rows, columns=columns))

    def test_valid_dataset_has_no_errors_or_warnings(self):
        report = self.report_for(valid_lathe_rows())
        self.assertTrue(report.is_valid)
        self.assertEqual(report.errors, [])
        self.assertEqual(report.warnings, [])
        self.assertEqual(report.rows_read, 6)
        self.assertEqual(report.duplicate_exact_row_count, 0)
        self.assertEqual(report.required_empty_cells, 0)
        self.assertEqual(report.empty_cells_by_column["active_event_ids"], 3)
        self.assertEqual(report.empty_cells_by_column["active_fault_types"], 3)

    def test_missing_required_column_is_detected(self):
        from machine_intelligence.schema import EXPECTED_COLUMNS

        columns = tuple(c for c in EXPECTED_COLUMNS if c != "temperature")
        report = self.report_for(valid_lathe_rows(), columns=columns)
        self.assertFalse(report.is_valid)
        self.assertIn("missing_required_column", report.errors_by_code())
        cols = [i.column for i in report.errors if i.code == "missing_required_column"]
        self.assertEqual(cols, ["temperature"])
        self.assertEqual(report.parsed_rows, [])

    def test_unexpected_column_is_detected(self):
        from machine_intelligence.schema import EXPECTED_COLUMNS

        columns = EXPECTED_COLUMNS + ("extra_column",)
        rows = []
        for row in valid_lathe_rows():
            item = dict(row)
            item["extra_column"] = "x"
            rows.append(item)
        report = self.report_for(rows, columns=columns)
        self.assertFalse(report.is_valid)
        self.assertIn("unexpected_column", report.errors_by_code())

    def test_invalid_data_types_are_detected(self):
        rows = [
            make_row(timestamp=timestamp_at(0), spindle_speed="not_a_number"),
            make_row(timestamp=timestamp_at(1), vibration="1e999"),
            make_row(timestamp=timestamp_at(2), is_anomaly="2"),
            make_row(timestamp=timestamp_at(3), session_id="abc"),
            make_row(timestamp=timestamp_at(4), active_event_count="-1"),
            make_row(timestamp=timestamp_at(5), current="inf"),
        ]
        report = self.report_for(rows)
        codes = report.errors_by_code()
        self.assertFalse(report.is_valid)
        self.assertIn("invalid_numeric", codes)
        self.assertIn("invalid_binary_flag", codes)
        self.assertIn("invalid_integer", codes)
        numeric_errors = [i for i in report.errors if i.code == "invalid_numeric"]
        self.assertEqual({i.column for i in numeric_errors}, {"spindle_speed", "vibration", "current"})

    def test_invalid_timestamp_format_and_values_are_detected(self):
        rows = [
            make_row(timestamp="2026-01-05 08:00:00"),
            make_row(timestamp="2026-13-40 25:61:61.000000000"),
            make_row(timestamp="not-a-timestamp"),
        ]
        report = self.report_for(rows)
        self.assertFalse(report.is_valid)
        self.assertEqual(report.errors_by_code().get("invalid_timestamp"), 3)

    def test_duplicate_records_are_detected(self):
        rows = valid_lathe_rows()
        duplicate = dict(rows[1])  # same timestamp as rows[1], immediately after it
        rows.insert(2, duplicate)
        report = self.report_for(rows)
        self.assertFalse(report.is_valid)
        self.assertIn("duplicate_exact_row", report.errors_by_code())
        self.assertIn("duplicate_timestamp", report.errors_by_code())
        self.assertEqual(report.duplicate_exact_row_count, 1)
        self.assertEqual(report.duplicate_machine_timestamp_count, 1)
        self.assertEqual(report.rows_read, 7)

    def test_decreasing_and_bad_in_session_timestamps_are_detected(self):
        rows = [
            make_row(timestamp=timestamp_at(5)),
            make_row(timestamp=timestamp_at(4)),
        ]
        report = self.report_for(rows, name="decreasing.csv")
        self.assertIn("timestamp_decreasing", report.errors_by_code())

        rows = [
            make_row(timestamp=timestamp_at(0)),
            make_row(timestamp=timestamp_at(2)),  # same session, 2 s step
        ]
        report = self.report_for(rows, name="gap.csv")
        self.assertIn("in_session_step_not_1s", report.errors_by_code())

    def test_session_boundary_without_gap_is_a_warning(self):
        rows = [
            make_row(timestamp=timestamp_at(0), session_id="0"),
            make_row(timestamp=timestamp_at(1), session_id="1"),
        ]
        report = self.report_for(rows)
        self.assertTrue(report.is_valid)
        self.assertIn("session_boundary_without_gap", report.warnings_by_code())
        self.assertEqual(report.errors, [])

    def test_same_timestamp_on_different_machines_is_allowed(self):
        rows = [
            make_row(timestamp=timestamp_at(0), machine_id="SIM-LATHE-001", machine_type="hardinge_lathe"),
            make_row(timestamp=timestamp_at(0), machine_id="SIM-ROUTER-001", machine_type="shopsabre_router"),
        ]
        report = self.report_for(rows)
        self.assertTrue(report.is_valid)
        self.assertEqual(report.duplicate_machine_timestamp_count, 0)
        self.assertEqual(set(report.machine_summary), {"SIM-LATHE-001", "SIM-ROUTER-001"})

    def test_session_id_recurrence_is_detected(self):
        rows = [
            make_row(timestamp=timestamp_at(0), session_id="0"),
            make_row(timestamp=timestamp_at(1), session_id="1"),
            make_row(timestamp=timestamp_at(2), session_id="0"),
        ]
        report = self.report_for(rows)
        self.assertFalse(report.is_valid)
        self.assertIn("session_id_not_contiguous", report.errors_by_code())

    def test_same_session_id_on_two_machines_is_not_a_recurrence(self):
        rows = [
            make_row(timestamp=timestamp_at(0), machine_id="SIM-LATHE-001", machine_type="hardinge_lathe", session_id="0"),
            make_row(timestamp=timestamp_at(1), machine_id="SIM-LATHE-001", machine_type="hardinge_lathe", session_id="0"),
            make_row(timestamp=timestamp_at(0, day=12), machine_id="SIM-ROUTER-001", machine_type="shopsabre_router", session_id="0"),
            make_row(timestamp=timestamp_at(1, day=12), machine_id="SIM-ROUTER-001", machine_type="shopsabre_router", session_id="0"),
        ]
        report = self.report_for(rows)
        self.assertTrue(report.is_valid)
        self.assertEqual(report.machine_summary["SIM-LATHE-001"]["sessions"], 1)
        self.assertEqual(report.machine_summary["SIM-ROUTER-001"]["sessions"], 1)

    def test_machine_mapping_and_type_conflicts_are_detected(self):
        rows = [
            make_row(timestamp=timestamp_at(0), machine_id="SIM-LATHE-001", machine_type="shopsabre_router"),
        ]
        report = self.report_for(rows, name="mapping.csv")
        self.assertIn("documented_machine_mapping_mismatch", report.errors_by_code())

        rows = [
            make_row(timestamp=timestamp_at(0), machine_id="SIM-LATHE-001", machine_type="hardinge_lathe"),
            make_row(timestamp=timestamp_at(1), machine_id="SIM-LATHE-001", machine_type="shopsabre_router"),
        ]
        report = self.report_for(rows, name="conflict.csv")
        self.assertIn("machine_type_conflict", report.errors_by_code())
        self.assertIn("documented_machine_mapping_mismatch", report.errors_by_code())

    def test_event_and_active_state_consistency(self):
        ev1 = "SIM-LATHE-001-EV001"
        ev2 = "SIM-LATHE-001-EV002"

        cases = {
            "count_mismatch": (
                [event_row([ev1], ["temperature_anomaly"], timestamp=timestamp_at(0), active_event_count="2")],
                "active_event_count_mismatch_ids",
            ),
            "anomaly_mismatch": (
                [event_row([ev1], ["temperature_anomaly"], timestamp=timestamp_at(0), is_anomaly="0")],
                "is_anomaly_active_mismatch",
            ),
            "label_mismatch": (
                [event_row([ev1], ["temperature_anomaly"], timestamp=timestamp_at(0), condition_label="normal")],
                "condition_label_not_active_fault_type",
            ),
            "flag_mismatch": (
                [event_row([ev1], ["temperature_anomaly"], timestamp=timestamp_at(0), fault_temperature_anomaly="0")],
                "fault_flag_mismatch",
            ),
            "bad_event_id": (
                [event_row(["SIM-ROUTER-001-EV001"], ["temperature_anomaly"], timestamp=timestamp_at(0))],
                "invalid_event_id",
            ),
            "unknown_fault_type": (
                [event_row([ev1], ["new_fault"], timestamp=timestamp_at(0), condition_label="new_fault")],
                "unknown_fault_type",
            ),
            "duplicate_event_id": (
                [event_row([ev1, ev1], ["temperature_anomaly", "increased_current"], timestamp=timestamp_at(0))],
                "duplicate_active_event_id",
            ),
            "inactive_with_fault_label": (
                [make_row(timestamp=timestamp_at(0), condition_label="temperature_anomaly")],
                "condition_label_active_mismatch",
            ),
            "empty_ids_on_active_row": (
                [event_row([], [], timestamp=timestamp_at(0), active_event_count="1", condition_label="temperature_anomaly")],
                "active_event_count_mismatch_ids",
            ),
        }
        for name, (rows, expected_code) in cases.items():
            with self.subTest(case=name):
                report = self.report_for(rows, name=f"{name}.csv")
                self.assertFalse(report.is_valid)
                self.assertIn(expected_code, report.errors_by_code())

    def test_event_type_conflict_and_order_are_checked(self):
        ev1 = "SIM-LATHE-001-EV001"
        ev2 = "SIM-LATHE-001-EV002"

        conflict_rows = [
            event_row([ev1], ["temperature_anomaly"], timestamp=timestamp_at(0)),
            event_row([ev1], ["increased_current"], timestamp=timestamp_at(1)),
        ]
        report = self.report_for(conflict_rows, name="type_conflict.csv")
        self.assertIn("event_type_conflict", report.errors_by_code())

        order_rows = [
            event_row([ev1], ["temperature_anomaly"], timestamp=timestamp_at(0)),
            event_row([ev2], ["increased_current"], timestamp=timestamp_at(1)),
            event_row([ev1, ev2], ["increased_current", "temperature_anomaly"], timestamp=timestamp_at(2)),
        ]
        report = self.report_for(order_rows, name="order.csv")
        self.assertIn("fault_type_order_mismatch", report.errors_by_code())

    def test_valid_overlapping_events_and_inferred_second_event_type(self):
        ev1 = "SIM-LATHE-001-EV001"
        ev2 = "SIM-LATHE-001-EV002"
        rows = [
            event_row([ev1], ["multi_sensor_fault"], timestamp=timestamp_at(0)),
            event_row([ev1, ev2], ["multi_sensor_fault", "temperature_anomaly"], timestamp=timestamp_at(1)),
        ]
        report = self.report_for(rows)
        self.assertTrue(report.is_valid, report.errors)
        self.assertEqual(report.errors_by_code(), {})

    def test_normal_regime_change_is_not_active(self):
        rows = [make_row(timestamp=timestamp_at(0), condition_label="normal_regime_change")]
        report = self.report_for(rows)
        self.assertTrue(report.is_valid)
        self.assertEqual(report.errors, [])
        processed = build_processed(report)
        sample = processed.samples_by_machine["SIM-LATHE-001"][0]
        self.assertEqual(sample["condition_label"], "normal_regime_change")
        self.assertFalse(sample["is_active"])
        self.assertEqual(sample["active_event_count"], 0)

        active_rows = [
            event_row(["SIM-LATHE-001-EV001"], ["temperature_anomaly"], timestamp=timestamp_at(0)),
            event_row(
                ["SIM-LATHE-001-EV001"],
                ["temperature_anomaly"],
                timestamp=timestamp_at(1),
                condition_label="normal_regime_change",
            ),
        ]
        report = self.report_for(active_rows, name="active_regime.csv")
        self.assertIn("condition_label_not_active_fault_type", report.errors_by_code())

    def test_unusual_values_are_warnings_not_errors(self):
        rows = [
            make_row(timestamp=timestamp_at(0), operating_load="1.05"),
            make_row(timestamp=timestamp_at(1), vibration="0.0"),
            make_row(timestamp=timestamp_at(2), temperature="-1.0"),
        ]
        report = self.report_for(rows)
        self.assertTrue(report.is_valid)
        self.assertEqual(report.errors, [])
        codes = report.warnings_by_code()
        self.assertEqual(codes.get("operating_load_above_one"), 1)
        self.assertEqual(codes.get("vibration_zero"), 1)
        self.assertEqual(codes.get("negative_sensor_value"), 1)

    def test_unknown_categorical_values_are_warnings(self):
        rows = [
            make_row(
                timestamp=timestamp_at(0),
                machine_id="SIM-OTHER-001",
                machine_type="other_machine",
                data_source="recorded",
            ),
            make_row(timestamp=timestamp_at(1), condition_label="new_normal_state"),
        ]
        report = self.report_for(rows)
        self.assertTrue(report.is_valid)
        self.assertEqual(report.errors, [])
        codes = report.warnings_by_code()
        for code in ("unexpected_machine_id", "unexpected_machine_type", "unexpected_data_source", "unexpected_condition_label"):
            self.assertIn(code, codes)


if __name__ == "__main__":
    unittest.main()
