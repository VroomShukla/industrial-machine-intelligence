"""Phase 4 sensor-only feature construction for machine-learning detectors.

The feature set is fixed before fitting: the five current sensor values plus
five causal local robust deviations. No label, event, fault, machine-id,
session-id, or time field is used as a model feature. Scaling and rolling
fallback values use training rows only; local deviations use only earlier
samples in the same session.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import stats
from .baselines import (
    EPSILON_SCALE,
    MAD_SCALE,
    ROLLING_MIN_HISTORY,
    ROLLING_WINDOW_SAMPLES,
    SensorParameters,
    fit_machine_model,
    flatten_blocks,
    score_rolling_sensor_scores,
)
from .schema import SENSOR_COLUMNS

LOCAL_FEATURE_NAMES: tuple[str, ...] = tuple(f"local_{sensor}" for sensor in SENSOR_COLUMNS)
FEATURE_NAMES: tuple[str, ...] = tuple(SENSOR_COLUMNS) + LOCAL_FEATURE_NAMES
FEATURE_BLOCKS: dict[str, str] = {
    **{sensor: "level" for sensor in SENSOR_COLUMNS},
    **{f"local_{sensor}": "local" for sensor in SENSOR_COLUMNS},
}
SCALE_TYPE = "training_median_scaled_mad"


@dataclass(frozen=True)
class FeaturePipeline:
    """Frozen training-only parameters for sensor-only Phase 4 features."""

    machine_id: str
    fallback_robust: dict[str, SensorParameters]
    locations: dict[str, float]
    scales: dict[str, float]
    window_samples: int = ROLLING_WINDOW_SAMPLES
    min_history_samples: int = ROLLING_MIN_HISTORY
    scale_type: str = SCALE_TYPE


def _validate_blocks(blocks: list[tuple[str, list[dict[str, object]]]]) -> None:
    if not blocks:
        raise ValueError("At least one session block is required.")
    for key, block in blocks:
        if not block:
            raise ValueError(f"Session block {key!r} is empty.")


def build_base_feature_rows(
    blocks: list[tuple[str, list[dict[str, object]]]],
    fallback: dict[str, SensorParameters],
    window: int = ROLLING_WINDOW_SAMPLES,
    min_history: int = ROLLING_MIN_HISTORY,
) -> list[dict[str, float]]:
    """Build the five level values and five local robust deviations per row.

    Local deviations reuse the unchanged Phase 3 causal rolling computation
    before Phase 3 takes the maximum over sensors. History resets at each
    session block and never crosses a session boundary.
    """
    _validate_blocks(blocks)
    rows = flatten_blocks(blocks)
    if not rows:
        raise ValueError("At least one row is required.")
    local_scores = score_rolling_sensor_scores(
        blocks,
        fallback,
        window=window,
        min_history=min_history,
    )
    if len(local_scores) != len(rows):
        raise ValueError("Rolling feature count does not match the row count.")
    result: list[dict[str, float]] = []
    for row, local in zip(rows, local_scores):
        features: dict[str, float] = {
            sensor: float(row[sensor]) for sensor in SENSOR_COLUMNS
        }
        for sensor in SENSOR_COLUMNS:
            features[f"local_{sensor}"] = float(local[sensor])
        result.append(features)
    return result


def fit_feature_pipeline(
    machine_id: str,
    training_blocks: list[tuple[str, list[dict[str, object]]]],
) -> FeaturePipeline:
    """Fit fallback and feature scaling from training sensor rows only.

    ``fit_machine_model`` reads sensor values only. The robust fallback is the
    same one used by Phase 3's rolling method. Each of the ten base features
    is then centred and scaled by its training median and 1.4826 x MAD.
    """
    _validate_blocks(training_blocks)
    training_rows = flatten_blocks(training_blocks)
    model = fit_machine_model(machine_id, training_rows)
    fallback = dict(model.robust)
    base_rows = build_base_feature_rows(training_blocks, fallback)
    locations: dict[str, float] = {}
    scales: dict[str, float] = {}
    for feature in FEATURE_NAMES:
        values = [row[feature] for row in base_rows]
        location = stats.median(values)
        raw_mad = stats.median([abs(value - location) for value in values])
        scale = MAD_SCALE * raw_mad
        if scale <= 0:
            scale = EPSILON_SCALE
        locations[feature] = float(location)
        scales[feature] = float(scale)
    return FeaturePipeline(
        machine_id=machine_id,
        fallback_robust=fallback,
        locations=locations,
        scales=scales,
        window_samples=ROLLING_WINDOW_SAMPLES,
        min_history_samples=ROLLING_MIN_HISTORY,
        scale_type=SCALE_TYPE,
    )


def transform_feature_rows(
    blocks: list[tuple[str, list[dict[str, object]]]],
    pipeline: FeaturePipeline,
) -> list[dict[str, float]]:
    """Apply a frozen feature pipeline to session blocks."""
    base_rows = build_base_feature_rows(
        blocks,
        pipeline.fallback_robust,
        window=pipeline.window_samples,
        min_history=pipeline.min_history_samples,
    )
    scaled: list[dict[str, float]] = []
    for row in base_rows:
        scaled.append({
            feature: (row[feature] - pipeline.locations[feature]) / pipeline.scales[feature]
            for feature in FEATURE_NAMES
        })
    return scaled


def pipeline_to_dict(pipeline: FeaturePipeline) -> dict[str, object]:
    """Return a JSON-friendly description of a frozen feature pipeline."""
    return {
        "machine_id": pipeline.machine_id,
        "scale_type": pipeline.scale_type,
        "window_samples": pipeline.window_samples,
        "min_history_samples": pipeline.min_history_samples,
        "fallback_robust": {
            sensor: {
                "location": float(pipeline.fallback_robust[sensor].location),
                "scale": float(pipeline.fallback_robust[sensor].scale),
                "raw_mad": (
                    None if pipeline.fallback_robust[sensor].raw_mad is None
                    else float(pipeline.fallback_robust[sensor].raw_mad)
                ),
                "scale_type": pipeline.fallback_robust[sensor].scale_type,
            }
            for sensor in SENSOR_COLUMNS
        },
        "features": {
            feature: {
                "block": FEATURE_BLOCKS[feature],
                "location": float(pipeline.locations[feature]),
                "scale": float(pipeline.scales[feature]),
                "scale_type": pipeline.scale_type,
            }
            for feature in FEATURE_NAMES
        },
    }
