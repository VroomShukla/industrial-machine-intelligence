import math
import unittest

from machine_intelligence import stats
from machine_intelligence.baselines import (
    EPSILON_SCALE,
    MAD_SCALE,
    flatten_blocks,
    score_rolling_sensor_scores,
    split_sessions_into_blocks,
)
from machine_intelligence.ml_features import (
    FEATURE_BLOCKS,
    FEATURE_NAMES,
    LOCAL_FEATURE_NAMES,
    build_base_feature_rows,
    fit_feature_pipeline,
    pipeline_to_dict,
    transform_feature_rows,
)
from machine_intelligence.schema import SENSOR_COLUMNS
from tests.phase2_helpers import LATHE, sample


def _session_rows(
    session_id: int,
    count: int = 14,
    index_base: int = 0,
    sensor_offset: float = 0.0,
    constant: float | None = None,
) -> list[dict[str, object]]:
    rows = []
    for i in range(count):
        if constant is not None:
            sensors = {sensor: constant for sensor in SENSOR_COLUMNS}
        else:
            sensors = {
                "spindle_speed": 1000.0 + 25.0 * session_id + 0.5 * i + sensor_offset,
                "vibration": 1.2 + 0.06 * session_id + 0.01 * i + sensor_offset * 0.01,
                "temperature": 30.0 + 1.1 * session_id + 0.04 * i + sensor_offset * 0.1,
                "current": 8.0 + 0.2 * session_id + 0.02 * i + sensor_offset * 0.02,
                "operating_load": 0.5 + 0.03 * session_id + 0.004 * i + sensor_offset * 0.001,
            }
        rows.append(sample(
            session_id=session_id,
            index=index_base + i,
            source_line=10 + index_base + i,
            sensors=sensors,
        ))
    return rows


def _blocks(*specs):
    rows: list[dict[str, object]] = []
    for session_id, count, index_base, offset in specs:
        rows.extend(_session_rows(session_id, count=count, index_base=index_base, sensor_offset=offset))
    return split_sessions_into_blocks(rows)


def _relabel(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    changed = []
    for index, row in enumerate(rows):
        item = dict(row)
        if index % 2 == 0:
            item.update(
                condition_label="temperature_anomaly",
                is_anomaly=1,
                is_active=True,
                active_event_count=1,
                active_event_ids=[f"{LATHE}-EV999"],
                active_fault_types=["temperature_anomaly"],
                fault_temperature_anomaly=1,
            )
        else:
            item.update(
                condition_label="normal_regime_change",
                is_anomaly=0,
                is_active=False,
                active_event_count=0,
                active_event_ids=[],
                active_fault_types=[],
                fault_temperature_anomaly=0,
            )
        changed.append(item)
    return changed


class MLFeatureTests(unittest.TestCase):
    def test_fixed_feature_set_has_five_level_and_five_local_features(self):
        self.assertEqual(len(FEATURE_NAMES), 10)
        self.assertEqual(FEATURE_NAMES[:5], SENSOR_COLUMNS)
        self.assertEqual(FEATURE_NAMES[5:], LOCAL_FEATURE_NAMES)
        for sensor in SENSOR_COLUMNS:
            self.assertEqual(FEATURE_BLOCKS[sensor], "level")
            self.assertEqual(FEATURE_BLOCKS[f"local_{sensor}"], "local")
        self.assertEqual(len(set(FEATURE_NAMES)), 10)

    def test_local_features_are_causal_and_reset_at_session_boundaries(self):
        train_blocks = _blocks((0, 14, 0, 0.0), (1, 14, 100, 0.0))
        eval_blocks = _blocks((2, 14, 200, 0.0), (3, 14, 300, 0.0))
        pipeline = fit_feature_pipeline(LATHE, train_blocks)
        original = transform_feature_rows(eval_blocks, pipeline)
        eval_rows = flatten_blocks(eval_blocks)
        altered_blocks = [(key, [dict(row) for row in block]) for key, block in eval_blocks]
        # Change the last row of session 2 (a future row for earlier session-2 rows).
        altered_blocks[0][1][-1]["vibration"] = 99.0
        altered = transform_feature_rows(altered_blocks, pipeline)
        self.assertEqual(original[:13], altered[:13])
        # Session 3 starts from training fallback, not from session 2 history.
        self.assertEqual(original[14:], altered[14:])
        for sensor in SENSOR_COLUMNS:
            fallback = pipeline.fallback_robust[sensor]
            first = eval_rows[14]
            base_local = abs(float(first[sensor]) - fallback.location) / fallback.scale
            feature = f"local_{sensor}"
            expected = (base_local - pipeline.locations[feature]) / pipeline.scales[feature]
            self.assertAlmostEqual(original[14][feature], expected, places=12)

        # Changing the whole prior session must not change the next session's first row.
        altered_eval_blocks = [(key, [dict(row) for row in block]) for key, block in eval_blocks]
        for row in altered_eval_blocks[0][1]:
            for sensor in SENSOR_COLUMNS:
                row[sensor] = float(row[sensor]) + 50.0
        altered_eval = transform_feature_rows(altered_eval_blocks, pipeline)
        self.assertEqual(original[14:], altered_eval[14:])

    def test_training_scaling_matches_median_and_scaled_mad(self):
        train_blocks = _blocks((0, 14, 0, 0.0), (1, 14, 100, 0.0))
        pipeline = fit_feature_pipeline(LATHE, train_blocks)
        base_rows = build_base_feature_rows(train_blocks, pipeline.fallback_robust)
        for feature in FEATURE_NAMES:
            values = [row[feature] for row in base_rows]
            location = stats.median(values)
            scale = MAD_SCALE * stats.median([abs(value - location) for value in values])
            self.assertAlmostEqual(pipeline.locations[feature], location, places=12)
            self.assertGreater(scale, 0.0)
            self.assertAlmostEqual(pipeline.scales[feature], scale, places=12)
        transformed = transform_feature_rows(train_blocks, pipeline)
        self.assertEqual(len(transformed), len(base_rows))
        for feature in FEATURE_NAMES:
            values = [row[feature] for row in transformed]
            self.assertAlmostEqual(stats.median(values), 0.0, places=10)
            scaled_mad = MAD_SCALE * stats.median([abs(value) for value in values])
            self.assertAlmostEqual(scaled_mad, 1.0, places=10)
        description = pipeline_to_dict(pipeline)
        self.assertEqual(len(description["features"]), 10)
        self.assertEqual(len(description["fallback_robust"]), 5)
        self.assertEqual(description["features"]["vibration"]["block"], "level")
        self.assertEqual(description["features"]["local_vibration"]["block"], "local")

    def test_pipeline_and_features_do_not_read_label_fields(self):
        train_blocks = _blocks((0, 14, 0, 0.0), (1, 14, 100, 0.0))
        eval_blocks = _blocks((2, 14, 200, 0.0))
        pipeline_a = fit_feature_pipeline(LATHE, train_blocks)
        features_a = transform_feature_rows(eval_blocks, pipeline_a)
        relabeled_blocks = [(key, _relabel(block)) for key, block in train_blocks]
        relabeled_eval = [(key, _relabel(block)) for key, block in eval_blocks]
        pipeline_b = fit_feature_pipeline(LATHE, relabeled_blocks)
        features_b = transform_feature_rows(relabeled_eval, pipeline_b)
        self.assertEqual(pipeline_a, pipeline_b)
        self.assertEqual(features_a, features_b)

    def test_evaluation_sensor_changes_do_not_change_frozen_training_pipeline(self):
        train_blocks = _blocks((0, 14, 0, 0.0), (1, 14, 100, 0.0))
        eval_blocks = _blocks((2, 14, 200, 0.0))
        pipeline = fit_feature_pipeline(LATHE, train_blocks)
        before = transform_feature_rows(eval_blocks, pipeline)
        altered_blocks = [(key, [dict(row) for row in block]) for key, block in eval_blocks]
        for row in altered_blocks[0][1]:
            row["temperature"] = float(row["temperature"]) + 25.0
        after = transform_feature_rows(altered_blocks, pipeline)
        self.assertNotEqual(before, after)
        self.assertEqual(pipeline, fit_feature_pipeline(LATHE, train_blocks))

    def test_zero_scale_guard_keeps_all_features_finite(self):
        train_blocks = _blocks(
            (0, 12, 0, 0.0),
            (1, 12, 100, 0.0),
        )
        constant_blocks = []
        for key, block in train_blocks:
            constant_rows = []
            for row in block:
                item = dict(row)
                for sensor in SENSOR_COLUMNS:
                    item[sensor] = 1.0
                constant_rows.append(item)
            constant_blocks.append((key, constant_rows))
        pipeline = fit_feature_pipeline(LATHE, constant_blocks)
        for feature in FEATURE_NAMES:
            self.assertEqual(pipeline.scales[feature], EPSILON_SCALE)
        transformed = transform_feature_rows(constant_blocks, pipeline)
        for row in transformed:
            for feature in FEATURE_NAMES:
                self.assertTrue(math.isfinite(row[feature]))
                self.assertEqual(row[feature], 0.0)


if __name__ == "__main__":
    unittest.main()
