import csv
import hashlib
import json
import math
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from machine_intelligence.ml_analysis import (
    ML_METHODS,
    run_ml,
)
from machine_intelligence.ml_features import FEATURE_NAMES
from machine_intelligence.ml_models import ml_dependencies_available
from machine_intelligence.pipeline import run_pipeline
from machine_intelligence.storage import sha256_file

RAW_PATH = Path("data/raw/event_simulated_seed42.csv")
PHASE3_DIR = Path("data/baselines")
EXPECTED_SHA256 = "d8d5c2eb897068d913ab956172308b685a3df4626f7fb0f2468b4afa4f50d65f"
LATHE = "SIM-LATHE-001"
ROUTER = "SIM-ROUTER-001"
HAS_ML = ml_dependencies_available()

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


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _compare_csv_value(test: unittest.TestCase, field: str, raw: str, expected: object) -> None:
    if raw == "":
        test.assertIsNone(expected, field)
        return
    test.assertIsNotNone(expected, field)
    test.assertAlmostEqual(float(expected), float(raw), places=5, msg=field)  # type: ignore[arg-type]


@unittest.skipUnless(
    RAW_PATH.exists() and HAS_ML,
    "Phase 4 full-dataset tests need the Git-ignored raw dataset and optional ML dependencies.",
)
class FullDatasetPhase4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        cls.processed_dir = root / "processed"
        cls.output_dir = root / "ml"
        cls.figures_dir = root / "figures"
        cls.phase3_hashes_before = {
            path.name: sha256_file(path)
            for path in sorted(PHASE3_DIR.glob("*"))
            if path.is_file()
        } if PHASE3_DIR.is_dir() else {}
        pipeline_result = run_pipeline(RAW_PATH, cls.processed_dir)
        assert pipeline_result.ok
        cls.result = run_ml(cls.processed_dir, cls.output_dir, cls.figures_dir)
        cls.summary = cls.result.summary

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_raw_csv_unchanged_and_analysis_traceable(self):
        self.assertEqual(hashlib.sha256(RAW_PATH.read_bytes()).hexdigest(), EXPECTED_SHA256)
        self.assertEqual(self.summary["analysis"]["source"]["raw_sha256"], EXPECTED_SHA256)
        self.assertEqual(self.summary["analysis"]["data_status"], "simulated")
        self.assertEqual(self.summary["analysis"]["phase"], 4)
        self.assertEqual(self.summary["dataset"]["row_count"], 24_000)
        self.assertEqual(self.summary["dataset"]["session_count"], 82)
        self.assertEqual(self.summary["dataset"]["training_row_count"], 11_859)
        self.assertEqual(self.summary["dataset"]["evaluation_row_count"], 12_141)
        self.assertEqual(self.summary["dataset"]["feature_count"], 10)
        self.assertEqual(self.summary["analysis"]["source"]["processed_manifest_sha256"],
                         sha256_file(self.processed_dir / "manifest.json"))
        manifest = json.loads((self.processed_dir / "manifest.json").read_text(encoding="utf-8"))
        for relative, info in manifest["processed_files"].items():
            self.assertEqual(sha256_file(self.processed_dir / relative), info["sha256"])
        saved = json.loads((self.output_dir / "phase4_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, self.summary)
        self.assertNotIn("evaluation_flags", saved)
        for name, digest in self.phase3_hashes_before.items():
            self.assertEqual(sha256_file(PHASE3_DIR / name), digest, name)

    def test_split_is_exactly_the_phase3_chronological_split(self):
        lathe = self.summary["split"]["machines"][LATHE]
        router = self.summary["split"]["machines"][ROUTER]
        self.assertTrue(lathe["matches_phase3"])
        self.assertTrue(router["matches_phase3"])
        self.assertTrue(self.summary["split"]["matches_phase3"])
        self.assertTrue(self.summary["reference"]["split_matches_phase3"])
        self.assertEqual((lathe["train_session_count"], lathe["eval_session_count"]), (19, 20))
        self.assertEqual((router["train_session_count"], router["eval_session_count"]), (21, 22))
        self.assertEqual(lathe["train_session_ids"], list(range(0, 19)))
        self.assertEqual(lathe["eval_session_ids"], list(range(19, 39)))
        self.assertEqual(router["train_session_ids"], list(range(0, 21)))
        self.assertEqual(router["eval_session_ids"], list(range(21, 43)))
        self.assertEqual((lathe["train_row_count"], lathe["eval_row_count"]), (6_182, 5_818))
        self.assertEqual((router["train_row_count"], router["eval_row_count"]), (5_677, 6_323))
        self.assertEqual((lathe["train_active_rows"], lathe["eval_active_rows"]), (1_476, 977))
        self.assertEqual((router["train_active_rows"], router["eval_active_rows"]), (869, 1_020))
        self.assertEqual((lathe["train_event_count"], lathe["eval_event_count"]), (12, 7))
        self.assertEqual((router["train_event_count"], router["eval_event_count"]), (7, 8))
        self.assertEqual(
            lathe["train_event_count"] + router["train_event_count"]
            + lathe["eval_event_count"] + router["eval_event_count"],
            34,
        )
        self.assertEqual((lathe["eval_normal_rows"], lathe["eval_regime_change_rows"]), (4_661, 180))
        self.assertEqual((router["eval_normal_rows"], router["eval_regime_change_rows"]), (5_078, 225))

    def test_phase3_reference_matches_existing_outputs(self):
        metrics_path = PHASE3_DIR / "method_metrics.csv"
        thresholds_path = PHASE3_DIR / "baseline_thresholds.csv"
        events_path = PHASE3_DIR / "per_event_detection.csv"
        sensitivity_path = PHASE3_DIR / "threshold_sensitivity.csv"
        if (not metrics_path.is_file() or not thresholds_path.is_file()
                or not events_path.is_file() or not sensitivity_path.is_file()):
            self.skipTest("Generated Phase 3 reference outputs are not present.")
        comparison_metrics = {
            (row["machine_id"], row["method"]): row
            for row in self.summary["comparison_metrics"]
            if row["source_phase"] == 3
        }
        for csv_row in _read_csv(metrics_path):
            key = (csv_row["machine_id"], csv_row["method"])
            reference = comparison_metrics[key]
            for field, raw in csv_row.items():
                if field in ("machine_id", "method"):
                    continue
                _compare_csv_value(self, field, raw, reference.get(field))
        comparison_thresholds = {
            (row["machine_id"], row["method"]): row
            for row in self.summary["comparison_thresholds"]
            if row["source_phase"] == 3
        }
        for csv_row in _read_csv(thresholds_path):
            key = (csv_row["machine_id"], csv_row["method"])
            reference = comparison_thresholds[key]
            for field, raw in csv_row.items():
                if field in ("machine_id", "method"):
                    continue
                _compare_csv_value(self, field, raw, reference.get(field))
        csv_events = sorted(
            _read_csv(events_path),
            key=lambda row: (row["machine_id"], row["method"], row["event_id"]),
        )
        reference_events = sorted(
            (row for row in self.summary["comparison_per_event_detection"] if row["source_phase"] == 3),
            key=lambda row: (row["machine_id"], row["method"], row["event_id"]),
        )
        self.assertEqual(len(csv_events), len(reference_events))
        for csv_row, reference in zip(csv_events, reference_events):
            self.assertEqual(csv_row["machine_id"], reference["machine_id"])
            self.assertEqual(csv_row["method"], reference["method"])
            self.assertEqual(csv_row["event_id"], reference["event_id"])
            for field, raw in csv_row.items():
                if field in ("machine_id", "method", "event_id"):
                    continue
                if field in ("detected",):
                    self.assertEqual(raw, "true" if reference[field] else "false", field)
                elif field in ("fault_type", "session_key", "start_timestamp", "end_timestamp",
                               "first_flagged_timestamp"):
                    self.assertEqual(raw, "" if reference.get(field) is None else str(reference[field]), field)
                else:
                    _compare_csv_value(self, field, raw, reference.get(field))
        comparison_sensitivity = {
            (row["machine_id"], row["method"], float(row["train_alarm_rate"])): row
            for row in self.summary["comparison_threshold_sensitivity"]
            if row["source_phase"] == 3
        }
        sensitivity_rows = _read_csv(sensitivity_path)
        self.assertEqual(len(sensitivity_rows), len(comparison_sensitivity))
        for csv_row in sensitivity_rows:
            key = (csv_row["machine_id"], csv_row["method"], float(csv_row["train_alarm_rate"]))
            reference = comparison_sensitivity[key]
            for field, raw in csv_row.items():
                if field in ("machine_id", "method"):
                    continue
                _compare_csv_value(self, field, raw, reference.get(field))

    def test_ml_thresholds_models_and_training_counts(self):
        requirements = Path("requirements-phase4.txt").read_text(encoding="utf-8")
        for distribution in ("numpy", "scikit-learn"):
            self.assertIsNotNone(self.summary["dependencies"][distribution])
            self.assertIn(f"{distribution}=={self.summary['dependencies'][distribution]}", requirements)
        for machine_id in (LATHE, ROUTER):
            train_count = self.summary["split"]["machines"][machine_id]["train_row_count"]
            self.assertEqual(
                set(self.summary["feature_models"][machine_id]["features"]), set(FEATURE_NAMES)
            )
            for method in ML_METHODS:
                model = self.summary["models"][machine_id][method]
                threshold = self.summary["thresholds"][machine_id][method]
                self.assertEqual(threshold["training_rows"], train_count)
                self.assertAlmostEqual(threshold["train_alarm_rate"], 0.05)
                self.assertAlmostEqual(threshold["score_quantile"], 0.95)
                self.assertGreaterEqual(threshold["threshold"], 0.0)
                self.assertLessEqual(threshold["training_flagged_percentage"], 5.1)
                diagnostic = next(
                    row for row in self.summary["training_flag_diagnostic"]
                    if row["machine_id"] == machine_id and row["method"] == method
                )
                self.assertEqual(diagnostic["flagged_training_rows"], threshold["training_flagged_rows"])
                self.assertEqual(
                    diagnostic["active_event_rows_flagged"]
                    + diagnostic["normal_rows_flagged"]
                    + diagnostic["normal_regime_change_rows_flagged"],
                    diagnostic["flagged_training_rows"],
                )
                self.assertEqual(diagnostic["active_event_rows_total"],
                                 self.summary["split"]["machines"][machine_id]["train_active_rows"])
                primary = next(
                    row for row in self.summary["comparison_metrics"]
                    if row["machine_id"] == machine_id
                    and row["method"] == method
                    and row["source_phase"] == 4
                )
                sensitivity_5 = next(
                    row for row in self.summary["comparison_threshold_sensitivity"]
                    if row["machine_id"] == machine_id
                    and row["method"] == method
                    and row["source_phase"] == 4
                    and abs(float(row["train_alarm_rate"]) - 0.05) < 1e-12
                )
                for field in ("threshold", "flagged_record_count", "precision", "f1_score",
                              "detected_events", "event_recall", "false_positive_episodes"):
                    self.assertEqual(sensitivity_5[field], primary[field], field)
                if method == "pca_reconstruction":
                    self.assertGreaterEqual(model["n_components_retained"], 1)
                    self.assertLessEqual(model["n_components_retained"], 9)
                    self.assertEqual(len(model["components"]), 10)
                elif method == "isolation_forest":
                    self.assertIn("-score_samples(X)", str(model["score_definition"]))
                    self.assertEqual(model["n_estimators"], 300)
                    self.assertEqual(model["n_jobs"], 1)
                else:
                    self.assertEqual(model["k_requested"], 10)
                    self.assertEqual(model["k_training"], 10)
                    self.assertEqual(model["k_evaluation"], 10)
                    self.assertIn("leave-one-out", str(model["training_score_rule"]))
                for value in (primary["precision"], primary["f1_score"], primary["event_recall"],
                              primary["false_positive_rate"]):
                    if value is not None:
                        self.assertTrue(math.isfinite(float(value)))

    def test_improvement_checks_follow_the_predefined_rule(self):
        checks = self.summary["improvement_checks"]
        self.assertEqual(len(checks), 2 * 3 * 3)
        primary = {
            (row["machine_id"], row["method"]): row
            for row in self.summary["comparison_metrics"]
            if abs(float(row["train_alarm_rate"]) - 0.05) < 1e-12
        }
        for check in checks:
            ml_row = primary[(check["machine_id"], check["ml_method"])]
            phase3_row = primary[(check["machine_id"], check["phase3_method"])]
            keys = ("precision", "f1_score", "event_recall")
            expected = False
            if all(ml_row[key] is not None and phase3_row[key] is not None for key in keys):
                expected = (
                    any(float(ml_row[key]) > float(phase3_row[key]) + 1e-12 for key in keys)
                    and all(float(ml_row[key]) >= float(phase3_row[key]) - 1e-12 for key in keys)
                    and float(ml_row["false_positive_rate"]) <= float(phase3_row["false_positive_rate"]) + 1e-12
                    and int(ml_row["false_positive_episodes"]) <= int(phase3_row["false_positive_episodes"])
                )
            self.assertEqual(check["strict_improvement"], expected)

    def test_output_tables_counts_and_figures(self):
        self.assertEqual({p.name for p in self.output_dir.glob("*.csv")}, EXPECTED_CSVS)
        self.assertEqual({p.name for p in self.figures_dir.glob("*.svg")}, EXPECTED_FIGURES)
        self.assertEqual(len(self.summary["comparison_metrics"]), 12)
        self.assertEqual(len(self.summary["comparison_thresholds"]), 12)
        self.assertEqual(len(self.summary["comparison_threshold_sensitivity"]), 48)
        self.assertEqual(len(self.summary["comparison_per_event_detection"]), 90)
        self.assertEqual(len(self.summary["per_event_detection"]), 45)
        self.assertEqual(len(self.summary["threshold_sensitivity"]), 24)
        self.assertEqual(len(self.summary["training_flag_diagnostic"]), 6)
        self.assertEqual(len(_read_csv(self.output_dir / "comparison_metrics.csv")), 12)
        self.assertEqual(len(_read_csv(self.output_dir / "comparison_thresholds.csv")), 12)
        self.assertEqual(len(_read_csv(self.output_dir / "comparison_threshold_sensitivity.csv")), 48)
        self.assertEqual(len(_read_csv(self.output_dir / "comparison_per_event_detection.csv")), 90)
        self.assertEqual(len(_read_csv(self.output_dir / "ml_scaling.csv")), 20)
        self.assertEqual(len(_read_csv(self.output_dir / "ml_pca_components.csv")), 20)
        self.assertEqual(len(_read_csv(self.output_dir / "ml_training_flag_diagnostic.csv")), 6)
        self.assertEqual(len(_read_csv(self.output_dir / "ml_false_positive_episodes.csv")),
                         len(self.summary["false_positive_episodes"]))
        flags_lines = (self.output_dir / "ml_evaluation_flags.csv").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(flags_lines), 12_142)
        for figure in sorted(self.figures_dir.glob("*.svg")):
            text = figure.read_text(encoding="utf-8")
            root = ET.fromstring(text)
            self.assertTrue(root.tag.endswith("svg"))
            self.assertNotIn("nan", text.lower())
            self.assertIn("simulated", text.lower())
            self.assertIn("Phase 4", text)


if __name__ == "__main__":
    unittest.main()
