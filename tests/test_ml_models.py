import math
import unittest

from machine_intelligence.baselines import BaselineError
from machine_intelligence.ml_analysis import (
    MLError,
    build_ml_summary,
    training_flag_diagnostic_ml,
)
from machine_intelligence.ml_features import FEATURE_NAMES
from machine_intelligence.ml_models import (
    KNN_NEIGHBORS,
    ML_METHODS,
    MLDependencyError,
    MLModelError,
    clear_dependency_cache,
    feature_matrix,
    fit_ml_model,
    ml_dependencies_available,
    model_summary,
    require_ml_dependencies,
    score_evaluation,
    score_training,
)
from machine_intelligence.schema import SENSOR_COLUMNS
from tests.phase2_helpers import LATHE, analysis_input, sample

HAS_ML = ml_dependencies_available()
EVENT_TRAIN = f"{LATHE}-EV001"
EVENT_EVAL = f"{LATHE}-EV002"


def _feature_rows(count: int = 36) -> list[dict[str, float]]:
    rows = []
    for i in range(count):
        x = float(i)
        rows.append({
            "spindle_speed": 1000.0 + 15.0 * x,
            "vibration": 1.4 + 0.03 * x + 0.15 * math.sin(x),
            "temperature": 32.0 + 0.4 * x + 0.2 * math.cos(x / 2.0),
            "current": 8.0 + 0.08 * x + 0.05 * math.sin(x / 3.0),
            "operating_load": 0.55 + 0.006 * x + 0.02 * math.cos(x / 4.0),
            "local_spindle_speed": 0.2 + 0.25 * abs(math.sin(x / 3.0)),
            "local_vibration": 0.4 + 0.2 * abs(math.cos(x / 2.0)),
            "local_temperature": 0.3 + 0.18 * abs(math.sin(x / 4.0)),
            "local_current": 0.35 + 0.12 * abs(math.cos(x / 5.0)),
            "local_operating_load": 0.25 + 0.1 * abs(math.sin(x / 6.0)),
        })
    return rows


def _outlier(rows: list[dict[str, float]]) -> dict[str, float]:
    row = dict(rows[0])
    row["vibration"] += 100.0
    row["local_vibration"] += 100.0
    row["temperature"] += 60.0
    return row


def _analysis_rows(
    *,
    train_active: bool = False,
    eval_active: bool = True,
    eval_sensor_offset: float = 0.0,
) -> list[dict[str, object]]:
    rows = []
    for session_id in range(4):
        for local in range(12):
            index = session_id * 100 + local
            sensors = {
                "spindle_speed": 1000.0 + session_id * 40.0 + local * 1.5,
                "vibration": 1.3 + session_id * 0.1 + local * 0.02,
                "temperature": 31.0 + session_id * 1.2 + local * 0.03,
                "current": 8.0 + session_id * 0.25 + local * 0.02,
                "operating_load": 0.5 + session_id * 0.03 + local * 0.004,
            }
            if eval_sensor_offset and session_id in (2, 3):
                sensors["temperature"] += eval_sensor_offset
                sensors["vibration"] += eval_sensor_offset * 0.05
            is_train_active = train_active and session_id in (0, 1) and 2 <= local <= 5
            is_eval_active = eval_active and session_id == 2 and 2 <= local <= 5
            active = is_train_active or is_eval_active
            event_id = EVENT_TRAIN if is_train_active else EVENT_EVAL if is_eval_active else None
            rows.append(sample(
                session_id=session_id,
                index=index,
                source_line=10 + index,
                sensors=sensors,
                condition_label="increased_vibration" if active else "normal",
                event_ids=[event_id] if event_id is not None else None,
                fault_types=["increased_vibration"] if event_id is not None else None,
            ))
    return rows


@unittest.skipUnless(HAS_ML, "Optional Phase 4 ML dependencies are not installed.")
class MLModelTests(unittest.TestCase):
    def test_feature_matrix_validates_input(self):
        rows = _feature_rows(3)
        matrix = feature_matrix(rows)
        self.assertEqual(matrix.shape, (3, 10))
        with self.assertRaises(MLModelError):
            feature_matrix([])
        with self.assertRaises(MLModelError):
            feature_matrix([{"spindle_speed": 1.0}])
        bad = dict(rows[0])
        bad["vibration"] = float("nan")
        with self.assertRaises(MLModelError):
            feature_matrix([bad])

    def test_pca_reconstruction_metadata_and_scores(self):
        rows = _feature_rows()
        model = fit_ml_model("pca_reconstruction", LATHE, rows)
        metadata = model.metadata
        self.assertEqual(model.method, "pca_reconstruction")
        self.assertEqual(model.training_rows, len(rows))
        self.assertEqual(metadata["n_components_available"], 10)
        self.assertGreaterEqual(metadata["n_components_retained"], 1)
        self.assertLessEqual(metadata["n_components_retained"], 9)
        self.assertEqual(metadata["variance_threshold"], 0.9)
        self.assertEqual(metadata["svd_solver"], "full")
        components = metadata["components"]
        self.assertEqual(len(components), 10)
        self.assertEqual(sum(1 for c in components if c["retained"]), metadata["n_components_retained"])
        for component in components:
            self.assertEqual(set(component["loadings"]), set(FEATURE_NAMES))
        train_result = score_training(model, rows)
        self.assertEqual(train_result.explanation_type, "reconstruction_residual_share")
        self.assertEqual(len(train_result.scores), len(rows))
        for score, value in zip(train_result.scores, train_result.explanation_value):
            self.assertTrue(math.isfinite(score))
            self.assertGreaterEqual(score, 0.0)
            self.assertIsNotNone(value)
            self.assertGreaterEqual(float(value), 0.0)
            self.assertLessEqual(float(value), 1.0)
        outlier_score = score_evaluation(model, [_outlier(rows)]).scores[0]
        self.assertGreater(outlier_score, sorted(train_result.scores)[len(rows) // 2])
        outlier_result = score_evaluation(model, [_outlier(rows)])
        self.assertIn(outlier_result.explanation_feature[0], FEATURE_NAMES)

    def test_isolation_forest_uses_negative_score_samples(self):
        rows = _feature_rows()
        model = fit_ml_model("isolation_forest", LATHE, rows)
        self.assertEqual(model.metadata["n_estimators"], 300)
        self.assertEqual(model.metadata["random_state"], 42)
        self.assertEqual(model.metadata["n_jobs"], 1)
        self.assertIn("-score_samples(X)", str(model.metadata["score_definition"]))
        query = rows[:6]
        result = score_evaluation(model, query)
        deps = require_ml_dependencies()
        np = deps["np"]
        matrix = feature_matrix(query)
        estimator = model.state["estimator"]
        expected = [-float(value) for value in estimator.score_samples(matrix)]
        self.assertEqual(result.scores, expected)
        self.assertEqual(result.explanation_type, "none")
        self.assertEqual(result.explanation_feature, [None] * len(query))
        self.assertEqual(result.explanation_value, [None] * len(query))
        train_scores = score_training(model, rows).scores
        outlier_score = score_evaluation(model, [_outlier(rows)]).scores[0]
        self.assertGreater(outlier_score, sorted(train_scores)[len(rows) // 2])
        self.assertTrue(all(math.isfinite(value) for value in result.scores))

    def test_knn_training_scores_exclude_self_and_evaluation_uses_k(self):
        rows = _feature_rows(25)
        model = fit_ml_model("knn_distance", LATHE, rows)
        self.assertEqual(model.metadata["k_requested"], KNN_NEIGHBORS)
        self.assertEqual(model.metadata["k_training"], 10)
        self.assertEqual(model.metadata["k_evaluation"], 10)
        self.assertIn("leave-one-out", str(model.metadata["training_score_rule"]))
        deps = require_ml_dependencies()
        np = deps["np"]
        matrix = feature_matrix(rows)
        train_result = score_training(model, rows)
        differences = matrix - matrix[0]
        distances = np.sqrt(np.sum(differences * differences, axis=1))
        distances[0] = np.inf
        expected_train = float(np.mean(np.sort(distances)[:10]))
        self.assertAlmostEqual(train_result.scores[0], expected_train, places=10)
        self.assertEqual(train_result.explanation_type, "nearest_neighbor_feature_gap")
        self.assertIn(train_result.explanation_feature[0], FEATURE_NAMES)

        eval_result = score_evaluation(model, [rows[0]])
        all_distances = np.sqrt(np.sum((matrix - matrix[0]) ** 2, axis=1))
        expected_eval = float(np.mean(np.sort(all_distances)[:10]))
        self.assertAlmostEqual(eval_result.scores[0], expected_eval, places=10)

        small = _feature_rows(3)
        small_model = fit_ml_model("knn_distance", LATHE, small)
        self.assertEqual(small_model.metadata["k_training"], 2)
        self.assertEqual(small_model.metadata["k_evaluation"], 3)
        self.assertEqual(len(score_training(small_model, small).scores), 3)
        self.assertEqual(len(score_evaluation(small_model, small[:1]).scores), 1)

    def test_models_are_deterministic(self):
        rows = _feature_rows(42)
        evaluation_rows = rows[:8] + [_outlier(rows)]
        for method in ML_METHODS:
            first = fit_ml_model(method, LATHE, rows)
            second = fit_ml_model(method, LATHE, rows)
            self.assertEqual(model_summary(first), model_summary(second), method)
            self.assertEqual(score_training(first, rows), score_training(second, rows), method)
            self.assertEqual(
                score_evaluation(first, evaluation_rows),
                score_evaluation(second, evaluation_rows),
                method,
            )

    def test_invalid_methods_and_inputs_are_rejected(self):
        rows = _feature_rows(12)
        with self.assertRaises(MLModelError):
            fit_ml_model("unknown_method", LATHE, rows)
        with self.assertRaises(MLModelError):
            fit_ml_model("knn_distance", LATHE, rows[:1])
        model = fit_ml_model("pca_reconstruction", LATHE, rows)
        with self.assertRaises(MLModelError):
            score_training(model, rows[:11])
        with self.assertRaises(MLModelError):
            score_evaluation(model, [])

    def test_training_diagnostic_contract(self):
        rows = [
            sample(index=0, condition_label="normal"),
            sample(index=1, condition_label="normal_regime_change"),
            sample(
                index=2,
                condition_label="temperature_anomaly",
                event_ids=[f"{LATHE}-EV010"],
                fault_types=["temperature_anomaly"],
            ),
        ]
        flags = [True, False, True]
        diagnostic = training_flag_diagnostic_ml(
            LATHE, "pca_reconstruction", rows, flags, 2.5
        )
        self.assertEqual(diagnostic["source_phase"], 4)
        self.assertEqual(diagnostic["flagged_training_rows"], 2)
        self.assertEqual(diagnostic["active_event_rows_flagged"], 1)
        self.assertEqual(diagnostic["normal_rows_flagged"], 1)
        self.assertEqual(diagnostic["normal_regime_change_rows_flagged"], 0)
        self.assertAlmostEqual(diagnostic["active_event_flagged_percentage_of_flagged_rows"], 50.0)
        self.assertAlmostEqual(diagnostic["normal_flagged_percentage_of_category_rows"], 100.0)
        self.assertAlmostEqual(diagnostic["normal_regime_change_flagged_percentage_of_category_rows"], 0.0)
        with self.assertRaises(MLError):
            training_flag_diagnostic_ml(LATHE, "global_zscore", rows, flags, 2.5)
        with self.assertRaises(MLError):
            training_flag_diagnostic_ml(LATHE, "pca_reconstruction", rows, [True], 2.5)

    def test_training_labels_do_not_change_models_thresholds_scores_flags_or_metrics(self):
        base = build_ml_summary(
            analysis_input({LATHE: _analysis_rows()}),
            include_evaluation_flags=True,
        )
        labeled = build_ml_summary(
            analysis_input({LATHE: _analysis_rows(train_active=True)}),
            include_evaluation_flags=True,
        )
        for key in (
            "feature_models", "models", "thresholds", "metrics", "per_event_detection",
            "false_positive_episodes", "threshold_sensitivity", "comparison_metrics",
            "comparison_thresholds", "comparison_per_event_detection",
            "comparison_threshold_sensitivity",
        ):
            self.assertEqual(base[key], labeled[key], key)
        self.assertEqual(base["evaluation_flags"], labeled["evaluation_flags"])
        self.assertNotEqual(base["training_flag_diagnostic"], labeled["training_flag_diagnostic"])

    def test_evaluation_labels_do_not_change_models_thresholds_scores_or_flags(self):
        base = build_ml_summary(
            analysis_input({LATHE: _analysis_rows()}),
            include_evaluation_flags=True,
        )
        changed = build_ml_summary(
            analysis_input({LATHE: _analysis_rows(eval_active=False)}),
            include_evaluation_flags=True,
        )
        for key in ("feature_models", "models", "thresholds", "training_flag_diagnostic"):
            self.assertEqual(base[key], changed[key], key)
        stable_fields = (
            "machine_id", "session_id", "session_key", "source_line", "timestamp",
            *SENSOR_COLUMNS,
        )
        for left, right in zip(base["evaluation_flags"], changed["evaluation_flags"]):
            for field in stable_fields:
                self.assertEqual(left[field], right[field], field)
            for field in left:
                if field.startswith(("feature_", "score_", "flagged_", "explanation_")):
                    self.assertEqual(left[field], right[field], field)
        self.assertGreater(
            base["metrics"][LATHE]["pca_reconstruction"]["eval_active_row_count"],
            changed["metrics"][LATHE]["pca_reconstruction"]["eval_active_row_count"],
        )

    def test_evaluation_sensors_do_not_change_training_models_or_thresholds(self):
        base = build_ml_summary(
            analysis_input({LATHE: _analysis_rows()}),
            include_evaluation_flags=True,
        )
        shifted = build_ml_summary(
            analysis_input({LATHE: _analysis_rows(eval_sensor_offset=25.0)}),
            include_evaluation_flags=True,
        )
        for key in ("feature_models", "models", "thresholds", "training_flag_diagnostic"):
            self.assertEqual(base[key], shifted[key], key)
        self.assertNotEqual(base["evaluation_flags"][-1]["feature_temperature"],
                            shifted["evaluation_flags"][-1]["feature_temperature"])

    def test_event_crossing_the_split_is_rejected(self):
        rows = _analysis_rows(eval_active=False)
        shared_event = f"{LATHE}-EV099"

        def activate(row: dict[str, object]) -> None:
            row.update(
                condition_label="increased_vibration",
                is_anomaly=1,
                is_active=True,
                active_event_count=1,
                active_event_ids=[shared_event],
                active_fault_types=["increased_vibration"],
                fault_increased_vibration=1,
            )

        activate(rows[0])
        activate(rows[24])
        with self.assertRaises((MLError, BaselineError)) as context:
            build_ml_summary(analysis_input({LATHE: rows}))
        self.assertIn("cross", str(context.exception).lower())


class MLDependencyBehaviorTests(unittest.TestCase):
    @unittest.skipUnless(HAS_ML, "Optional Phase 4 ML dependencies are not installed.")
    def test_available_flag_and_versions(self):
        self.assertTrue(ml_dependencies_available())
        clear_dependency_cache()
        self.assertTrue(require_ml_dependencies())
        self.assertTrue(ml_dependencies_available())

    def test_missing_dependency_has_clear_error(self):
        from unittest.mock import patch

        clear_dependency_cache()
        try:
            with patch("machine_intelligence.ml_models.importlib.import_module",
                       side_effect=ImportError("simulated missing optional package")):
                with self.assertRaises(MLDependencyError) as context:
                    require_ml_dependencies()
                self.assertIn("requirements-phase4.txt", str(context.exception))
                self.assertFalse(ml_dependencies_available())
        finally:
            clear_dependency_cache()


if __name__ == "__main__":
    unittest.main()
