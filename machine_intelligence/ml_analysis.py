"""Phase 4 runner: fit ML models, compare with the unchanged Phase 3 reference, and write outputs."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from .baselines import (
    EPISODE_MERGE_GAP_SECONDS,
    METHOD_LABELS as PHASE3_METHOD_LABELS,
    METHODS as PHASE3_METHODS,
    PRIMARY_TRAIN_ALARM_RATE,
    ROLLING_MIN_HISTORY,
    ROLLING_WINDOW_SAMPLES,
    SENSITIVITY_TRAIN_ALARM_RATES,
    TRAIN_SESSION_FRACTION,
    artifact_events,
    build_baseline_summary,
    calibrate_threshold,
    collect_eval_events,
    evaluate_predictions,
    flatten_blocks,
    split_sessions_into_blocks,
    split_train_eval_blocks,
)
from .behavior import AnalysisInput, load_processed
from .ml_charts import write_ml_figures
from .ml_features import (
    FEATURE_BLOCKS,
    FEATURE_NAMES,
    LOCAL_FEATURE_NAMES,
    SCALE_TYPE,
    fit_feature_pipeline,
    pipeline_to_dict,
    transform_feature_rows,
)
from .ml_models import (
    IFOREST_MAX_SAMPLES,
    IFOREST_N_ESTIMATORS,
    IFOREST_RANDOM_STATE,
    KNN_NEIGHBORS,
    ML_METHOD_DESCRIPTIONS,
    ML_METHOD_LABELS,
    ML_METHODS,
    PCA_MAX_COMPONENTS_CAP,
    PCA_VARIANCE_THRESHOLD,
    dependency_versions,
    fit_ml_model,
    model_summary,
    require_ml_dependencies,
    score_evaluation,
    score_training,
    single_threaded,
)
from .schema import ACTIVE_DEFINITION, SENSOR_COLUMNS

ML_VERSION = "0.1.0"
ML_PHASE = 4
DATA_STATUS = "simulated"
ALL_METHODS: tuple[str, ...] = tuple(PHASE3_METHODS) + tuple(ML_METHODS)
ALL_METHOD_LABELS: dict[str, str] = {
    **PHASE3_METHOD_LABELS,
    **ML_METHOD_LABELS,
}

COMPARISON_RULE = (
    "On one machine, at the same training alarm budget, an ML method is a strict "
    "improvement over a Phase 3 method only when: at least one of precision, F1, or "
    "event recall is higher; none of precision, F1, or event recall is lower; row FPR "
    "is not higher; and the false-positive episode count is not higher. All other "
    "outcomes are trade-offs."
)

SCALING_FIELDS: tuple[str, ...] = (
    "machine_id", "feature", "block", "location", "scale", "scale_type",
)
PCA_COMPONENT_FIELDS: tuple[str, ...] = (
    "machine_id", "component", "retained", "explained_variance_ratio",
    "cumulative_explained_variance_ratio", *FEATURE_NAMES,
)
THRESHOLD_FIELDS: tuple[str, ...] = (
    "machine_id", "method", "source_phase", "train_alarm_rate", "score_quantile",
    "threshold", "training_rows", "training_flagged_rows", "training_flagged_percentage",
)
METRIC_FIELDS: tuple[str, ...] = (
    "machine_id", "method", "source_phase", "threshold", "train_alarm_rate",
    "training_flagged_rows", "training_flagged_percentage", "eval_row_count",
    "eval_active_row_count", "eval_non_active_row_count", "eval_normal_row_count",
    "eval_regime_change_row_count", "eval_session_count", "eval_event_count",
    "flagged_record_count", "flagged_percentage", "true_positive", "false_positive",
    "false_negative", "true_negative", "precision", "recall", "f1_score",
    "false_positive_rate", "normal_false_positives", "normal_false_positive_rate",
    "regime_change_false_positives", "regime_change_false_positive_rate",
    "detected_events", "missed_events", "event_recall",
    "median_flagged_event_sample_percentage_detected", "latency_min_seconds",
    "latency_median_seconds", "latency_max_seconds", "false_positive_episodes",
    "false_positive_episode_rate_per_1000_non_active_rows",
    "sessions_with_false_positive", "session_false_positive_rate",
)
PER_EVENT_FIELDS: tuple[str, ...] = (
    "source_phase", "method", "machine_id", "event_id", "fault_type", "session_id",
    "session_key", "start_timestamp", "end_timestamp", "sample_count",
    "overlap_sample_count", "detected", "flagged_event_samples",
    "flagged_event_sample_percentage", "first_flagged_timestamp",
    "first_flagged_source_line", "detection_latency_seconds",
)
SENSITIVITY_FIELDS: tuple[str, ...] = (
    "machine_id", "method", "source_phase", "train_alarm_rate", "threshold",
    "training_flagged_rows", "training_flagged_percentage", "flagged_record_count",
    "true_positive", "false_positive", "false_negative", "true_negative",
    "precision", "recall", "f1_score", "false_positive_rate", "detected_events",
    "event_recall", "false_positive_episodes",
)
DIAGNOSTIC_FIELDS: tuple[str, ...] = (
    "machine_id", "method", "source_phase", "train_alarm_rate", "threshold",
    "training_rows", "flagged_training_rows", "flagged_training_percentage",
    "active_event_rows_total", "active_event_rows_flagged",
    "active_event_flagged_percentage_of_flagged_rows",
    "active_event_flagged_percentage_of_category_rows",
    "normal_rows_total", "normal_rows_flagged",
    "normal_flagged_percentage_of_flagged_rows",
    "normal_flagged_percentage_of_category_rows",
    "normal_regime_change_rows_total", "normal_regime_change_rows_flagged",
    "normal_regime_change_flagged_percentage_of_flagged_rows",
    "normal_regime_change_flagged_percentage_of_category_rows",
)
EPISODE_FIELDS: tuple[str, ...] = (
    "method", "machine_id", "session_id", "session_key", "start_timestamp",
    "end_timestamp", "start_source_line", "end_source_line", "row_count",
    "duration_seconds",
)
EVAL_FLAG_BASE_FIELDS: tuple[str, ...] = (
    "machine_id", "session_id", "session_key", "split", "source_line", "timestamp",
    "condition_label", "is_active", "active_event_count", "active_event_ids",
    "active_fault_types", *SENSOR_COLUMNS,
)
EVAL_FLAG_FIELDS: tuple[str, ...] = (
    EVAL_FLAG_BASE_FIELDS
    + tuple(f"feature_{feature}" for feature in FEATURE_NAMES)
    + tuple(
        field
        for method in ML_METHODS
        for field in (
            f"score_{method}",
            f"flagged_{method}",
            f"explanation_{method}",
            f"explanation_value_{method}",
        )
    )
)


class MLError(Exception):
    """Raised when Phase 4 inputs or comparison structures are not usable."""


@dataclass
class MLRunResult:
    summary: dict[str, object]
    outputs: dict[str, object]


def _pct(part: float, whole: float) -> float | None:
    return (100.0 * part / whole) if whole else None


def _is_active(row: dict[str, object]) -> bool:
    count = int(row.get("active_event_count", 0))  # type: ignore[arg-type]
    is_active = bool(row.get("is_active", count > 0))
    if is_active != (count > 0):
        raise MLError("Row has is_active inconsistent with active_event_count.")
    return count > 0


def training_flag_diagnostic_ml(
    machine_id: str,
    method: str,
    rows: list[dict[str, object]],
    flags: list[bool],
    threshold: float,
    train_alarm_rate: float = PRIMARY_TRAIN_ALARM_RATE,
) -> dict[str, object]:
    """Describe the label mix of flagged training rows after thresholds are fixed.

    This is the same post-fitting diagnostic contract as Phase 3. Labels are read
    only to describe already-flagged rows. They do not change fitting, scoring,
    thresholds, or flags.
    """
    if method not in ML_METHODS:
        raise MLError(f"Unknown ML method: {method}.")
    if len(rows) != len(flags):
        raise MLError("rows and flags must have equal length.")
    totals = {"active_event": 0, "normal": 0, "normal_regime_change": 0}
    flagged = {"active_event": 0, "normal": 0, "normal_regime_change": 0}
    for row, flag in zip(rows, flags):
        if _is_active(row):
            category = "active_event"
        else:
            label = str(row.get("condition_label"))
            if label not in ("normal", "normal_regime_change"):
                raise MLError(
                    "Non-active training row has label "
                    f"{label!r}; expected normal or normal_regime_change."
                )
            category = label
        totals[category] += 1
        if flag:
            flagged[category] += 1
    total_flagged = sum(flagged.values())
    result: dict[str, object] = {
        "machine_id": machine_id,
        "method": method,
        "source_phase": ML_PHASE,
        "train_alarm_rate": train_alarm_rate,
        "threshold": threshold,
        "training_rows": len(rows),
        "flagged_training_rows": total_flagged,
        "flagged_training_percentage": _pct(total_flagged, len(rows)),
    }
    for category in ("active_event", "normal", "normal_regime_change"):
        result[f"{category}_rows_total"] = totals[category]
        result[f"{category}_rows_flagged"] = flagged[category]
        result[f"{category}_flagged_percentage_of_flagged_rows"] = _pct(
            flagged[category], total_flagged
        )
        result[f"{category}_flagged_percentage_of_category_rows"] = _pct(
            flagged[category], totals[category]
        )
    return result


def _metric_comparison_row(
    machine_id: str,
    method: str,
    source_phase: int,
    metric: dict[str, object],
) -> dict[str, object]:
    """Flatten one metric block with the same field meanings as Phase 3."""
    events = metric["events"]  # type: ignore[assignment]
    episodes = metric["false_positive_episodes"]  # type: ignore[assignment]
    confusion = metric["confusion"]  # type: ignore[assignment]
    latency = events["latency_seconds"]  # type: ignore[index]
    return {
        "machine_id": machine_id,
        "method": method,
        "source_phase": source_phase,
        "threshold": metric["threshold"],
        "train_alarm_rate": metric["train_alarm_rate"],
        "training_flagged_rows": metric["training_flagged_rows"],
        "training_flagged_percentage": metric["training_flagged_percentage"],
        "eval_row_count": metric["eval_row_count"],
        "eval_active_row_count": metric["eval_active_row_count"],
        "eval_non_active_row_count": metric["eval_non_active_row_count"],
        "eval_normal_row_count": metric["eval_normal_row_count"],
        "eval_regime_change_row_count": metric["eval_regime_change_row_count"],
        "eval_session_count": metric["eval_session_count"],
        "eval_event_count": events["eval_event_count"],  # type: ignore[index]
        "flagged_record_count": metric["flagged_record_count"],
        "flagged_percentage": metric["flagged_percentage"],
        "true_positive": confusion["true_positive"],  # type: ignore[index]
        "false_positive": confusion["false_positive"],  # type: ignore[index]
        "false_negative": confusion["false_negative"],  # type: ignore[index]
        "true_negative": confusion["true_negative"],  # type: ignore[index]
        "precision": metric["precision"],
        "recall": metric["recall"],
        "f1_score": metric["f1_score"],
        "false_positive_rate": metric["false_positive_rate"],
        "normal_false_positives": metric["normal_false_positives"],
        "normal_false_positive_rate": metric["normal_false_positive_rate"],
        "regime_change_false_positives": metric["regime_change_false_positives"],
        "regime_change_false_positive_rate": metric["regime_change_false_positive_rate"],
        "detected_events": events["detected_event_count"],  # type: ignore[index]
        "missed_events": events["missed_event_count"],  # type: ignore[index]
        "event_recall": events["event_recall"],  # type: ignore[index]
        "median_flagged_event_sample_percentage_detected": events[
            "median_flagged_event_sample_percentage_detected"
        ],  # type: ignore[index]
        "latency_min_seconds": latency["min"],  # type: ignore[index]
        "latency_median_seconds": latency["median"],  # type: ignore[index]
        "latency_max_seconds": latency["max"],  # type: ignore[index]
        "false_positive_episodes": episodes["count"],  # type: ignore[index]
        "false_positive_episode_rate_per_1000_non_active_rows": episodes[
            "rate_per_1000_non_active_rows"
        ],  # type: ignore[index]
        "sessions_with_false_positive": episodes["sessions_with_false_positive"],  # type: ignore[index]
        "session_false_positive_rate": episodes["session_false_positive_rate"],  # type: ignore[index]
    }


def _threshold_comparison_row(
    machine_id: str,
    method: str,
    source_phase: int,
    info: dict[str, object],
) -> dict[str, object]:
    return {
        "machine_id": machine_id,
        "method": method,
        "source_phase": source_phase,
        "train_alarm_rate": info["train_alarm_rate"],
        "score_quantile": info["score_quantile"],
        "threshold": info["threshold"],
        "training_rows": info["training_rows"],
        "training_flagged_rows": info["training_flagged_rows"],
        "training_flagged_percentage": info["training_flagged_percentage"],
    }


def _ml_sensitivity_row(
    machine_id: str,
    method: str,
    rate_info: dict[str, object],
    metric: dict[str, object],
    episodes: list[dict[str, object]],
) -> dict[str, object]:
    return {
        "machine_id": machine_id,
        "method": method,
        "source_phase": ML_PHASE,
        "train_alarm_rate": rate_info["train_alarm_rate"],
        "threshold": rate_info["threshold"],
        "training_flagged_rows": rate_info["training_flagged_rows"],
        "training_flagged_percentage": rate_info["training_flagged_percentage"],
        "flagged_record_count": metric["flagged_record_count"],
        "true_positive": metric["confusion"]["true_positive"],  # type: ignore[index]
        "false_positive": metric["confusion"]["false_positive"],  # type: ignore[index]
        "false_negative": metric["confusion"]["false_negative"],  # type: ignore[index]
        "true_negative": metric["confusion"]["true_negative"],  # type: ignore[index]
        "precision": metric["precision"],
        "recall": metric["recall"],
        "f1_score": metric["f1_score"],
        "false_positive_rate": metric["false_positive_rate"],
        "detected_events": metric["events"]["detected_event_count"],  # type: ignore[index]
        "event_recall": metric["events"]["event_recall"],  # type: ignore[index]
        "false_positive_episodes": len(episodes),
    }


def _split_machine_info(
    machine_id: str,
    machine_type: str,
    blocks: list[tuple[str, list[dict[str, object]]]],
    train_blocks: list[tuple[str, list[dict[str, object]]]],
    eval_blocks: list[tuple[str, list[dict[str, object]]]],
    train_rows: list[dict[str, object]],
    eval_rows: list[dict[str, object]],
    phase3_split: dict[str, object],
) -> dict[str, object]:
    info: dict[str, object] = {
        "machine_type": machine_type,
        "session_count": len(blocks),
        "train_session_count": len(train_blocks),
        "eval_session_count": len(eval_blocks),
        "train_session_ids": [int(block[1][0]["session_id"]) for block in train_blocks],
        "eval_session_ids": [int(block[1][0]["session_id"]) for block in eval_blocks],
        "train_row_count": len(train_rows),
        "eval_row_count": len(eval_rows),
        "train_active_rows": sum(1 for row in train_rows if _is_active(row)),
        "eval_active_rows": sum(1 for row in eval_rows if _is_active(row)),
        "train_event_count": len(artifact_events(train_rows)),
        "eval_event_count": len(artifact_events(eval_rows)),
        "train_normal_rows": sum(1 for row in train_rows if row.get("condition_label") == "normal"),
        "train_regime_change_rows": sum(
            1 for row in train_rows if row.get("condition_label") == "normal_regime_change"
        ),
        "eval_normal_rows": sum(1 for row in eval_rows if row.get("condition_label") == "normal"),
        "eval_regime_change_rows": sum(
            1 for row in eval_rows if row.get("condition_label") == "normal_regime_change"
        ),
    }
    for key, value in info.items():
        if key == "machine_type":
            continue
        if phase3_split.get(key) != value:
            raise MLError(
                f"Phase 4 split does not match Phase 3 for {machine_id} field {key}: "
                f"{value!r} != {phase3_split.get(key)!r}."
            )
    info["matches_phase3"] = True
    return info


def _strict_improvement_checks(
    comparison_metrics: list[dict[str, object]],
    machine_order: list[str],
) -> list[dict[str, object]]:
    primary = {
        (str(row["machine_id"]), str(row["method"])): row
        for row in comparison_metrics
        if abs(float(row["train_alarm_rate"]) - PRIMARY_TRAIN_ALARM_RATE) < 1e-12
    }
    metric_keys = ("precision", "f1_score", "event_recall")
    checks: list[dict[str, object]] = []
    for machine_id in machine_order:
        for ml_method in ML_METHODS:
            ml_row = primary.get((machine_id, ml_method))
            if ml_row is None:
                continue
            for phase3_method in PHASE3_METHODS:
                phase3_row = primary.get((machine_id, phase3_method))
                if phase3_row is None:
                    continue
                values_defined = all(
                    ml_row[key] is not None and phase3_row[key] is not None
                    for key in metric_keys
                )
                strict = False
                if values_defined:
                    better_any = any(
                        float(ml_row[key]) > float(phase3_row[key]) + 1e-12  # type: ignore[arg-type]
                        for key in metric_keys
                    )
                    none_lower = all(
                        float(ml_row[key]) >= float(phase3_row[key]) - 1e-12  # type: ignore[arg-type]
                        for key in metric_keys
                    )
                    fpr_ok = (
                        float(ml_row["false_positive_rate"])  # type: ignore[arg-type]
                        <= float(phase3_row["false_positive_rate"]) + 1e-12  # type: ignore[arg-type]
                    )
                    episodes_ok = (
                        int(ml_row["false_positive_episodes"])  # type: ignore[arg-type]
                        <= int(phase3_row["false_positive_episodes"])  # type: ignore[arg-type]
                    )
                    strict = bool(better_any and none_lower and fpr_ok and episodes_ok)
                checks.append({
                    "machine_id": machine_id,
                    "ml_method": ml_method,
                    "phase3_method": phase3_method,
                    "strict_improvement": strict,
                    "ml": {
                        key: ml_row[key]
                        for key in (*metric_keys, "false_positive_rate", "false_positive_episodes")
                    },
                    "phase3": {
                        key: phase3_row[key]
                        for key in (*metric_keys, "false_positive_rate", "false_positive_episodes")
                    },
                })
    return checks


def _build_ml_summary(
    data: AnalysisInput,
    include_evaluation_flags: bool,
) -> dict[str, object]:
    require_ml_dependencies()
    if not data.machines:
        raise MLError("Processed data contains no machines.")
    baseline_summary = build_baseline_summary(data, include_evaluation_flags=False)
    machine_order = list(data.machines)

    feature_models_out: dict[str, object] = {}
    models_out: dict[str, dict[str, object]] = {}
    thresholds_out: dict[str, dict[str, object]] = {}
    metrics_out: dict[str, dict[str, object]] = {}
    split_out: dict[str, object] = {}
    diagnostic_all: list[dict[str, object]] = []
    per_event_ml: list[dict[str, object]] = []
    episodes_ml: list[dict[str, object]] = []
    sensitivity_ml: list[dict[str, object]] = []
    evaluation_flag_rows: list[dict[str, object]] = []
    comparison_metrics: list[dict[str, object]] = []
    comparison_thresholds: list[dict[str, object]] = []
    comparison_sensitivity: list[dict[str, object]] = []
    comparison_per_event: list[dict[str, object]] = []
    ml_method_rank = {method: index for index, method in enumerate(ML_METHODS)}

    for machine_id, samples in data.machines.items():
        machine_type = data.machine_types.get(machine_id, "")
        blocks = split_sessions_into_blocks(samples)
        train_blocks, eval_blocks = split_train_eval_blocks(blocks)
        train_rows = flatten_blocks(train_blocks)
        eval_rows = flatten_blocks(eval_blocks)
        phase3_split = baseline_summary["split"]["machines"][machine_id]  # type: ignore[index]
        split_info = _split_machine_info(
            machine_id, machine_type, blocks, train_blocks, eval_blocks,
            train_rows, eval_rows, phase3_split,
        )
        split_out[machine_id] = split_info
        train_event_ids = artifact_events(train_rows)
        eval_event_ids = artifact_events(eval_rows)
        shared_events = train_event_ids & eval_event_ids
        if shared_events:
            raise MLError(
                f"Events cross the training/evaluation session split for {machine_id}: "
                f"{sorted(shared_events)}."
            )
        eval_events = collect_eval_events(eval_rows)

        pipeline = fit_feature_pipeline(machine_id, train_blocks)
        feature_models_out[machine_id] = pipeline_to_dict(pipeline)
        train_features = transform_feature_rows(train_blocks, pipeline)
        eval_features = transform_feature_rows(eval_blocks, pipeline)
        if len(train_features) != len(train_rows) or len(eval_features) != len(eval_rows):
            raise MLError(f"Feature row count does not match sample count for {machine_id}.")

        thresholds_machine: dict[str, object] = {}
        metrics_machine: dict[str, object] = {}
        models_machine: dict[str, object] = {}
        eval_method_results: dict[str, dict[str, object]] = {}

        for method in ML_METHODS:
            model = fit_ml_model(method, machine_id, train_features)
            models_machine[method] = model_summary(model)
            train_score_result = score_training(model, train_features)
            train_scores = train_score_result.scores
            threshold_info = calibrate_threshold(train_scores, PRIMARY_TRAIN_ALARM_RATE)
            threshold_info = {**threshold_info, "training_rows": len(train_rows)}
            thresholds_machine[method] = threshold_info
            threshold = float(threshold_info["threshold"])
            eval_score_result = score_evaluation(model, eval_features)
            eval_flags = [score > threshold for score in eval_score_result.scores]
            metric, per_event, episodes, _unused_sensor_counts = evaluate_predictions(
                machine_id,
                method,
                eval_rows,
                eval_flags,
                [[] for _ in eval_rows],
                eval_events,
            )
            metric["threshold"] = threshold
            metric["train_alarm_rate"] = PRIMARY_TRAIN_ALARM_RATE
            metric["training_flagged_rows"] = threshold_info["training_flagged_rows"]
            metric["training_flagged_percentage"] = threshold_info["training_flagged_percentage"]
            metrics_machine[method] = metric
            per_event_ml.extend(per_event)
            comparison_per_event.extend(
                {"source_phase": ML_PHASE, **row} for row in per_event
            )
            episodes_ml.extend(episodes)
            eval_method_results[method] = {
                "scores": eval_score_result.scores,
                "flags": eval_flags,
                "explanation_feature": eval_score_result.explanation_feature,
                "explanation_value": eval_score_result.explanation_value,
            }
            comparison_metrics.append(
                _metric_comparison_row(machine_id, method, ML_PHASE, metric)
            )
            comparison_thresholds.append(
                _threshold_comparison_row(machine_id, method, ML_PHASE, threshold_info)
            )

            for rate in SENSITIVITY_TRAIN_ALARM_RATES:
                rate_info = calibrate_threshold(train_scores, rate)
                rate_threshold = float(rate_info["threshold"])
                rate_flags = [score > rate_threshold for score in eval_score_result.scores]
                rate_metric, _rate_events, rate_episodes, _rate_sensors = evaluate_predictions(
                    machine_id,
                    method,
                    eval_rows,
                    rate_flags,
                    [[] for _ in eval_rows],
                    eval_events,
                )
                rate_row = _ml_sensitivity_row(
                    machine_id, method, rate_info, rate_metric, rate_episodes
                )
                sensitivity_ml.append(rate_row)
                comparison_sensitivity.append(rate_row)

            train_flags = [score > threshold for score in train_scores]
            diagnostic = training_flag_diagnostic_ml(
                machine_id, method, train_rows, train_flags, threshold, PRIMARY_TRAIN_ALARM_RATE,
            )
            if diagnostic["flagged_training_rows"] != threshold_info["training_flagged_rows"]:
                raise MLError(
                    f"Training diagnostic flagged count mismatch for {machine_id}/{method}."
                )
            diagnostic_all.append(diagnostic)

        thresholds_out[machine_id] = thresholds_machine
        metrics_out[machine_id] = metrics_machine
        models_out[machine_id] = models_machine

        if include_evaluation_flags:
            for index, row in enumerate(eval_rows):
                flag_row: dict[str, object] = {
                    "machine_id": machine_id,
                    "session_id": row["session_id"],
                    "session_key": row["session_key"],
                    "split": "eval",
                    "source_line": row["source_line"],
                    "timestamp": row["timestamp"],
                    "condition_label": row["condition_label"],
                    "is_active": _is_active(row),
                    "active_event_count": row["active_event_count"],
                    "active_event_ids": list(row["active_event_ids"]),  # type: ignore[arg-type]
                    "active_fault_types": list(row["active_fault_types"]),  # type: ignore[arg-type]
                }
                for sensor in SENSOR_COLUMNS:
                    flag_row[sensor] = row[sensor]
                for feature in FEATURE_NAMES:
                    flag_row[f"feature_{feature}"] = eval_features[index][feature]
                for method in ML_METHODS:
                    result = eval_method_results[method]
                    explanation_feature = result["explanation_feature"][index]  # type: ignore[index]
                    explanation_value = result["explanation_value"][index]  # type: ignore[index]
                    flag_row[f"score_{method}"] = result["scores"][index]  # type: ignore[index]
                    flag_row[f"flagged_{method}"] = bool(result["flags"][index])  # type: ignore[index]
                    flag_row[f"explanation_{method}"] = "" if explanation_feature is None else explanation_feature
                    flag_row[f"explanation_value_{method}"] = explanation_value
                evaluation_flag_rows.append(flag_row)

    # Add the unchanged Phase 3 reference rows.
    for machine_id in machine_order:
        for method in PHASE3_METHODS:
            metric = baseline_summary["metrics"][machine_id][method]  # type: ignore[index]
            comparison_metrics.append(
                _metric_comparison_row(machine_id, method, 3, metric)
            )
            threshold_info = baseline_summary["thresholds"][machine_id][method]  # type: ignore[index]
            comparison_thresholds.append(
                _threshold_comparison_row(machine_id, method, 3, threshold_info)
            )
    for row in baseline_summary["threshold_sensitivity"]:  # type: ignore[union-attr]
        comparison_sensitivity.append({"source_phase": 3, **row})
    for row in baseline_summary["per_event_detection"]:  # type: ignore[union-attr]
        comparison_per_event.append({"source_phase": 3, **row})

    machine_rank = {machine_id: index for index, machine_id in enumerate(machine_order)}
    all_method_rank = {method: index for index, method in enumerate(ALL_METHODS)}
    comparison_metrics.sort(key=lambda row: (
        machine_rank[str(row["machine_id"])], all_method_rank[str(row["method"])]
    ))
    comparison_thresholds.sort(key=lambda row: (
        machine_rank[str(row["machine_id"])], all_method_rank[str(row["method"])]
    ))
    comparison_sensitivity.sort(key=lambda row: (
        machine_rank[str(row["machine_id"])],
        all_method_rank[str(row["method"])],
        float(row["train_alarm_rate"]),
    ))
    comparison_per_event.sort(key=lambda row: (
        machine_rank[str(row["machine_id"])],
        all_method_rank[str(row["method"])],
        str(row["event_id"]),
    ))
    per_event_ml.sort(key=lambda row: (
        machine_rank[str(row["machine_id"])],
        ml_method_rank[str(row["method"])],
        str(row["event_id"]),
    ))
    sensitivity_ml.sort(key=lambda row: (
        machine_rank[str(row["machine_id"])],
        ml_method_rank[str(row["method"])],
        float(row["train_alarm_rate"]),
    ))
    diagnostic_all.sort(key=lambda row: (
        machine_rank[str(row["machine_id"])], ml_method_rank[str(row["method"])]
    ))
    episodes_ml.sort(key=lambda row: (
        machine_rank[str(row["machine_id"])],
        ml_method_rank[str(row["method"])],
        int(row["session_id"]),  # type: ignore[arg-type]
        str(row["start_timestamp"]),
    ))

    total_rows = sum(len(samples) for samples in data.machines.values())
    total_eval_rows = sum(int(info["eval_row_count"]) for info in split_out.values())  # type: ignore[index]
    total_train_rows = sum(int(info["train_row_count"]) for info in split_out.values())  # type: ignore[index]
    improvement_checks = _strict_improvement_checks(comparison_metrics, machine_order)

    feature_design_features: list[dict[str, object]] = []
    for feature in FEATURE_NAMES:
        block = FEATURE_BLOCKS[feature]
        if block == "level":
            description = (
                f"Current {feature} reading, scaled per machine with training median "
                "and 1.4826 x MAD."
            )
        else:
            sensor = feature.removeprefix("local_")
            description = (
                f"Causal robust deviation for {sensor}: prior up to 30 samples in the "
                "same session, minimum 10 prior samples, training robust fallback; "
                "history resets at every session boundary."
            )
        feature_design_features.append({
            "name": feature,
            "block": block,
            "description": description,
        })

    summary: dict[str, object] = {
        "analysis": {
            "name": "Machine Learning Anomaly Detection",
            "phase": ML_PHASE,
            "analysis_version": ML_VERSION,
            "data_status": DATA_STATUS,
            "active_definition": ACTIVE_DEFINITION,
            "source": {
                "raw_sha256": data.raw_sha256,
                "processed_manifest_sha256": data.manifest_sha256,
                "processed_dir": data.processed_dir.as_posix(),
                "raw_row_count": data.manifest.get("row_count"),
            },
            "methods": [
                {
                    "name": method,
                    "label": ML_METHOD_LABELS[method],
                    "description": ML_METHOD_DESCRIPTIONS[method],
                }
                for method in ML_METHODS
            ],
            "phase3_reference_methods": [
                {
                    "name": method,
                    "label": PHASE3_METHOD_LABELS[method],
                }
                for method in PHASE3_METHODS
            ],
            "definitions": {
                "feature_design": (
                    "Fixed 10 features per machine: five current sensor levels and five "
                    "causal local robust deviations. No feature subset is selected and no "
                    "label field is used as a feature."
                ),
                "local_feature": (
                    "Exact Phase 3 causal rolling robust sensor deviation before the maximum "
                    "over sensors: prior up to 30 samples of the same sensor in the same "
                    "session, minimum 10 prior samples, training robust median/scale fallback, "
                    "history reset at every session boundary."
                ),
                "feature_scaling": (
                    "Per-machine training median and 1.4826 x MAD for each of the 10 features; "
                    "a zero scale uses 1e-9; training rows only."
                ),
                "training_evaluation_split": (
                    "Chronological session split per machine: first floor(0.5 * session_count) "
                    "sessions are training; the remaining sessions are evaluation. Sessions are "
                    "never split. Phase 4 checks exact equality with the Phase 3 split."
                ),
                "threshold_selection": (
                    "Per-machine, per-method threshold = linear-interpolated quantile of training "
                    "scores at 1 - train_alarm_rate. Primary train_alarm_rate = 0.05; sensitivity "
                    "rates are 0.01, 0.02, 0.05, and 0.10. Only training scores enter calibration; "
                    "training labels are never read by feature construction, fitting, or thresholds."
                ),
                "flagged_row": "score > threshold (strictly greater).",
                "isolation_forest_score": (
                    "anomaly_score = -score_samples(X); higher values mean greater abnormality."
                ),
                "pca_reconstruction": (
                    "Smallest number of components explaining at least 90% of training variance, "
                    "capped below full rank (9 of 10 when all 10 components are available); "
                    "score is the sum of squared reconstruction residuals."
                ),
                "knn_distance": (
                    "Mean exact Euclidean distance to the 10 nearest training rows in scaled "
                    "feature space; training scores exclude the row itself (leave-one-out); "
                    "evaluation scores use the 10 nearest training rows."
                ),
                "row_metrics": (
                    "Same definitions as Phase 3: precision, recall, F1, false-positive rate, "
                    "confusion counts, and separate normal vs normal_regime_change false positives."
                ),
                "event_detection": (
                    "Same definition as Phase 3: an evaluation event is detected when at least "
                    "one flagged row lies inside its contiguous event span. Overlap rows count "
                    "for both active events. Latency = first flagged event sample minus event start."
                ),
                "false_positive_episode": (
                    "Same definition as Phase 3: flagged non-active rows in one evaluation session "
                    "merge into one episode when consecutive rows are at most 10 seconds apart; "
                    "episodes never cross sessions."
                ),
                "normal_regime_change": (
                    "Inactive rows (active_event_count = 0) treated as evaluation negatives, never "
                    "as active events; false-positive rates are reported separately from normal rows."
                ),
                "training_flag_diagnostic": (
                    "Post-fitting diagnostic after models and the primary 5% threshold are fixed; "
                    "labels classify already-flagged training rows into active-event, normal, and "
                    "normal_regime_change categories. It does not change models, scores, thresholds, "
                    "or flags."
                ),
                "comparison_rule": COMPARISON_RULE,
            },
            "caveats": [
                "Simulated data only; not real ShopSabre, WinCNC, or Hardinge telemetry.",
                "Synthetic event labels are annotations, not confirmed physical faults.",
                "Synthetic labels, event IDs, fault flags, and anomaly labels never enter feature "
                "construction, model fitting, or threshold selection. They are used only for "
                "evaluation and the post-fitting training-row diagnostic.",
                "Training sessions contain active-event and normal_regime_change rows; labels do "
                "not filter them out, so unsupervised models may learn some event patterns as normal.",
                "Phase 3 is unchanged and serves as the fixed reference through the same split, "
                "threshold rule, event definition, and metric definitions.",
                "No dashboard, live machine connection, controller change, deployable model, or "
                "Phase 5 work is included.",
            ],
        },
        "dependencies": {
            **dependency_versions(),
            "requirements_file": "requirements-phase4.txt",
        },
        "dataset": {
            "row_count": total_rows,
            "session_count": len(split_out) and sum(int(info["session_count"]) for info in split_out.values()),  # type: ignore[index]
            "machine_count": len(data.machines),
            "machine_ids": machine_order,
            "training_row_count": total_train_rows,
            "evaluation_row_count": total_eval_rows,
            "train_session_fraction": TRAIN_SESSION_FRACTION,
            "primary_train_alarm_rate": PRIMARY_TRAIN_ALARM_RATE,
            "sensitivity_train_alarm_rates": list(SENSITIVITY_TRAIN_ALARM_RATES),
            "rolling_window_samples": ROLLING_WINDOW_SAMPLES,
            "rolling_min_history_samples": ROLLING_MIN_HISTORY,
            "episode_merge_gap_seconds": EPISODE_MERGE_GAP_SECONDS,
            "feature_count": len(FEATURE_NAMES),
        },
        "feature_design": {
            "feature_names": list(FEATURE_NAMES),
            "level_features": list(SENSOR_COLUMNS),
            "local_features": list(LOCAL_FEATURE_NAMES),
            "scale_type": SCALE_TYPE,
            "window_samples": ROLLING_WINDOW_SAMPLES,
            "min_history_samples": ROLLING_MIN_HISTORY,
            "features": feature_design_features,
        },
        "split": {
            "rule": (
                "Chronological first-floor-half sessions per machine; identical to Phase 3; "
                "no session is divided and no event crosses the split."
            ),
            "matches_phase3": True,
            "machines": split_out,
        },
        "reference": {
            "phase3_calculation": (
                "Unchanged machine_intelligence.baselines.build_baseline_summary called in "
                "memory for comparison; Phase 4 never writes under data/baselines/."
            ),
            "split_matches_phase3": True,
        },
        "feature_models": feature_models_out,
        "models": models_out,
        "thresholds": thresholds_out,
        "metrics": metrics_out,
        "training_flag_diagnostic": diagnostic_all,
        "per_event_detection": per_event_ml,
        "false_positive_episodes": episodes_ml,
        "threshold_sensitivity": sensitivity_ml,
        "comparison_thresholds": comparison_thresholds,
        "comparison_metrics": comparison_metrics,
        "comparison_per_event_detection": comparison_per_event,
        "comparison_threshold_sensitivity": comparison_sensitivity,
        "improvement_rule": COMPARISON_RULE,
        "improvement_checks": improvement_checks,
        "model_settings": {
            "pca_variance_threshold": PCA_VARIANCE_THRESHOLD,
            "pca_max_components_cap": PCA_MAX_COMPONENTS_CAP,
            "isolation_forest_n_estimators": IFOREST_N_ESTIMATORS,
            "isolation_forest_max_samples": IFOREST_MAX_SAMPLES,
            "isolation_forest_random_state": IFOREST_RANDOM_STATE,
            "knn_neighbors": KNN_NEIGHBORS,
        },
    }
    if include_evaluation_flags:
        summary["evaluation_flags"] = evaluation_flag_rows
    return summary


def build_ml_summary(
    data: AnalysisInput,
    include_evaluation_flags: bool = False,
) -> dict[str, object]:
    """Compute Phase 4 ML results inside a single-threaded numeric context."""
    with single_threaded():
        return _build_ml_summary(data, include_evaluation_flags)


def _csv_value(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6f}"
    if isinstance(value, (list, tuple)):
        return "|".join(str(item) for item in value)
    return str(value)


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(fields)
        for row in rows:
            writer.writerow([_csv_value(row.get(field)) for field in fields])


def _scaling_rows(summary: dict[str, object]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    feature_models: dict[str, dict[str, object]] = summary["feature_models"]  # type: ignore[assignment]
    for machine_id, info in feature_models.items():
        features = info["features"]  # type: ignore[index]
        for feature in FEATURE_NAMES:
            entry = features[feature]  # type: ignore[index]
            rows.append({
                "machine_id": machine_id,
                "feature": feature,
                "block": entry["block"],
                "location": entry["location"],
                "scale": entry["scale"],
                "scale_type": entry["scale_type"],
            })
    return rows


def _pca_component_rows(summary: dict[str, object]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    models: dict[str, dict[str, dict[str, object]]] = summary["models"]  # type: ignore[assignment]
    for machine_id, machine_models in models.items():
        pca = machine_models["pca_reconstruction"]
        components = pca["components"]  # type: ignore[index]
        for component in components:  # type: ignore[union-attr]
            row: dict[str, object] = {
                "machine_id": machine_id,
                "component": component["component"],
                "retained": component["retained"],
                "explained_variance_ratio": component["explained_variance_ratio"],
                "cumulative_explained_variance_ratio": component[
                    "cumulative_explained_variance_ratio"
                ],
            }
            loadings = component["loadings"]  # type: ignore[index]
            for feature in FEATURE_NAMES:
                row[feature] = loadings[feature]  # type: ignore[index]
            rows.append(row)
    return rows


def write_ml_outputs(
    summary: dict[str, object],
    evaluation_flags: list[dict[str, object]],
    output_dir: str | Path,
    figures_dir: str | Path,
) -> dict[str, object]:
    """Write Phase 4 JSON, CSV, and SVG outputs deterministically."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "phase4_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    csv_paths: dict[str, Path] = {}

    def write(name: str, fields: tuple[str, ...], rows: list[dict[str, object]]) -> None:
        path = output_dir / name
        _write_csv(path, fields, rows)
        csv_paths[name] = path

    write("ml_scaling.csv", SCALING_FIELDS, _scaling_rows(summary))
    write("ml_pca_components.csv", PCA_COMPONENT_FIELDS, _pca_component_rows(summary))
    write(
        "comparison_thresholds.csv",
        THRESHOLD_FIELDS,
        summary["comparison_thresholds"],  # type: ignore[arg-type]
    )
    write(
        "comparison_metrics.csv",
        METRIC_FIELDS,
        summary["comparison_metrics"],  # type: ignore[arg-type]
    )
    write(
        "comparison_per_event_detection.csv",
        PER_EVENT_FIELDS,
        summary["comparison_per_event_detection"],  # type: ignore[arg-type]
    )
    write(
        "comparison_threshold_sensitivity.csv",
        SENSITIVITY_FIELDS,
        summary["comparison_threshold_sensitivity"],  # type: ignore[arg-type]
    )
    write(
        "ml_false_positive_episodes.csv",
        EPISODE_FIELDS,
        summary["false_positive_episodes"],  # type: ignore[arg-type]
    )
    write(
        "ml_training_flag_diagnostic.csv",
        DIAGNOSTIC_FIELDS,
        summary["training_flag_diagnostic"],  # type: ignore[arg-type]
    )
    write("ml_evaluation_flags.csv", EVAL_FLAG_FIELDS, evaluation_flags)
    figures = write_ml_figures(summary, figures_dir)
    return {
        "output_dir": output_dir.as_posix(),
        "summary": summary_path.as_posix(),
        "csv": {name: path.as_posix() for name, path in csv_paths.items()},
        "figures": [path.as_posix() for path in figures],
    }


def run_ml(
    processed_dir: str | Path,
    output_dir: str | Path,
    figures_dir: str | Path,
) -> MLRunResult:
    """Load verified processed outputs, fit/evaluate Phase 4 ML methods, and write outputs."""
    require_ml_dependencies()
    data = load_processed(processed_dir)
    computed = build_ml_summary(data, include_evaluation_flags=True)
    evaluation_flags = computed.pop("evaluation_flags")
    outputs = write_ml_outputs(
        computed,
        evaluation_flags,  # type: ignore[arg-type]
        output_dir,
        figures_dir,
    )
    return MLRunResult(summary=computed, outputs=outputs)
