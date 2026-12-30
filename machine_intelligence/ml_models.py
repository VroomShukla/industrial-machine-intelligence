"""Phase 4 unsupervised ML anomaly-scoring methods.

Methods use the fixed 10-feature matrix from ``ml_features``. All scores are
oriented so that higher values mean greater abnormality. NumPy and
scikit-learn are optional dependencies loaded lazily so Phases 1-3 remain
standard-library only.
"""

from __future__ import annotations

import copy
import importlib
import platform
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from importlib import metadata

from .ml_features import FEATURE_NAMES

ML_METHODS: tuple[str, ...] = ("pca_reconstruction", "isolation_forest", "knn_distance")
ML_METHOD_LABELS: dict[str, str] = {
    "pca_reconstruction": "PCA reconstruction error",
    "isolation_forest": "Isolation Forest",
    "knn_distance": "kNN distance",
}
ML_METHOD_DESCRIPTIONS: dict[str, str] = {
    "pca_reconstruction": (
        "Per-machine PCA fit on training feature rows only. The score is the sum of "
        "squared reconstruction residuals across the 10 scaled features. The number "
        "of retained components is the smallest number that explains at least 90% of "
        "training variance, capped below full rank. Higher scores mean larger joint "
        "reconstruction error."
    ),
    "isolation_forest": (
        "Per-machine Isolation Forest fit on training feature rows only. The anomaly "
        "score is -score_samples(X), so higher values always mean greater abnormality. "
        "Fixed settings: 300 trees, at most 256 training rows per tree, all features, "
        "no bootstrap, random_state=42, n_jobs=1. The score threshold is calibrated "
        "separately from training scores only; contamination is not used to flag rows."
    ),
    "knn_distance": (
        "Per-machine exact Euclidean k-nearest-neighbour distance in scaled feature "
        "space. The score is the mean distance to the 10 nearest training rows. "
        "Training scores use leave-one-out neighbours (the row's own index is excluded); "
        "evaluation scores use the 10 nearest training rows. Higher scores mean greater "
        "distance from training examples."
    ),
}

PCA_VARIANCE_THRESHOLD = 0.90
PCA_MAX_COMPONENTS_CAP = 9
IFOREST_N_ESTIMATORS = 300
IFOREST_MAX_SAMPLES = 256
IFOREST_RANDOM_STATE = 42
KNN_NEIGHBORS = 10

_DEPENDENCY_DISTRIBUTIONS: tuple[str, ...] = (
    "numpy",
    "scikit-learn",
    "scipy",
    "joblib",
    "threadpoolctl",
    "cloudpickle",
    "narwhals",
)


class MLDependencyError(Exception):
    """Raised when the optional Phase 4 Python packages are unavailable."""


class MLModelError(ValueError):
    """Raised when ML input data or model settings are invalid."""


@dataclass(frozen=True)
class ScoreResult:
    """Scores and descriptive per-row explanation fields for one row set."""

    method: str
    scores: list[float]
    explanation_type: str
    explanation_feature: list[str | None]
    explanation_value: list[float | None]


@dataclass
class FittedMLModel:
    """A fitted ML model with JSON-friendly metadata and runtime state."""

    method: str
    machine_id: str
    training_rows: int
    feature_names: tuple[str, ...]
    metadata: dict[str, object]
    state: dict[str, object]


def _dependency_message() -> str:
    return (
        "Phase 4 needs optional packages NumPy and scikit-learn. "
        "Install them with: python -m pip install -r requirements-phase4.txt"
    )


@lru_cache(maxsize=1)
def _load_ml_dependencies() -> dict[str, object]:
    try:
        np = importlib.import_module("numpy")
        decomposition = importlib.import_module("sklearn.decomposition")
        ensemble = importlib.import_module("sklearn.ensemble")
        neighbors = importlib.import_module("sklearn.neighbors")
        threadpoolctl = importlib.import_module("threadpoolctl")
    except ImportError as exc:
        raise MLDependencyError(_dependency_message()) from exc
    return {
        "np": np,
        "PCA": decomposition.PCA,
        "IsolationForest": ensemble.IsolationForest,
        "NearestNeighbors": neighbors.NearestNeighbors,
        "threadpoolctl": threadpoolctl,
    }


def require_ml_dependencies() -> dict[str, object]:
    """Return lazily imported ML modules, or raise a clear optional-dependency error."""
    return _load_ml_dependencies()


def ml_dependencies_available() -> bool:
    """Return True when the optional ML packages can be imported."""
    try:
        require_ml_dependencies()
    except MLDependencyError:
        return False
    return True


def clear_dependency_cache() -> None:
    """Clear the lazy import cache (used by dependency-error tests)."""
    _load_ml_dependencies.cache_clear()


def dependency_versions() -> dict[str, str | None]:
    """Return Python and installed package versions for the reproducibility record."""
    require_ml_dependencies()
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for name in _DEPENDENCY_DISTRIBUTIONS:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


@contextmanager
def single_threaded():
    """Limit numeric thread pools to one thread for stable, repeatable results."""
    deps = require_ml_dependencies()
    with deps["threadpoolctl"].threadpool_limits(limits=1):
        yield


def feature_matrix(
    feature_rows: list[dict[str, float]],
    feature_names: tuple[str, ...] = FEATURE_NAMES,
) -> object:
    """Convert feature rows to a finite float64 NumPy matrix."""
    deps = require_ml_dependencies()
    np = deps["np"]
    if not feature_rows:
        raise MLModelError("No feature rows are available.")
    try:
        data = [[float(row[name]) for name in feature_names] for row in feature_rows]
    except (KeyError, TypeError, ValueError) as exc:
        raise MLModelError("Every feature row must contain finite numeric values for all features.") from exc
    matrix = np.asarray(data, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != len(feature_names):
        raise MLModelError("Feature matrix has an unexpected shape.")
    if not bool(np.all(np.isfinite(matrix))):
        raise MLModelError("Feature values must all be finite.")
    return matrix


def _fit_pca(machine_id: str, matrix: object) -> FittedMLModel:
    deps = require_ml_dependencies()
    np = deps["np"]
    PCA = deps["PCA"]
    n_samples, n_features = matrix.shape
    available = min(n_samples, n_features)
    if available < 1:
        raise MLModelError("PCA needs at least one training row and one feature.")
    estimator = PCA(n_components=available, svd_solver="full")
    estimator.fit(matrix)
    components = np.array(estimator.components_, dtype=np.float64, copy=True)
    # Fix the arbitrary component sign so saved loadings are deterministic.
    for index in range(components.shape[0]):
        row = components[index]
        pivot = int(np.argmax(np.abs(row)))
        if row[pivot] < 0:
            components[index] = -row
    ratios = [float(value) for value in estimator.explained_variance_ratio_]
    cumulative: list[float] = []
    running = 0.0
    for ratio in ratios:
        running += ratio
        cumulative.append(running)
    needed = next(
        (index + 1 for index, value in enumerate(cumulative) if value >= PCA_VARIANCE_THRESHOLD - 1e-12),
        available,
    )
    max_keep = min(PCA_MAX_COMPONENTS_CAP, available - 1) if available > 1 else 1
    max_keep = max(1, max_keep)
    retained = max(1, min(needed, max_keep))
    component_rows: list[dict[str, object]] = []
    for index, (ratio, total) in enumerate(zip(ratios, cumulative)):
        component_rows.append({
            "component": index + 1,
            "explained_variance_ratio": ratio,
            "cumulative_explained_variance_ratio": total,
            "retained": index < retained,
            "loadings": {
                feature: float(components[index, column])
                for column, feature in enumerate(FEATURE_NAMES)
            },
        })
    fitted_metadata: dict[str, object] = {
        "n_components_available": available,
        "n_components_retained": retained,
        "variance_threshold": PCA_VARIANCE_THRESHOLD,
        "total_variance_retained": cumulative[retained - 1],
        "svd_solver": "full",
        "score_definition": (
            "sum of squared reconstruction residuals across the 10 scaled features; "
            "higher = more anomalous"
        ),
        "components": component_rows,
    }
    state: dict[str, object] = {
        "np": np,
        "mean": np.asarray(estimator.mean_, dtype=np.float64),
        "components": components,
        "n_retained": retained,
    }
    return FittedMLModel(
        method="pca_reconstruction",
        machine_id=machine_id,
        training_rows=n_samples,
        feature_names=FEATURE_NAMES,
        metadata=fitted_metadata,
        state=state,
    )


def _score_pca(model: FittedMLModel, matrix: object) -> ScoreResult:
    np = model.state["np"]
    mean = model.state["mean"]
    components = model.state["components"]
    retained = int(model.state["n_retained"])
    basis = components[:retained]
    centered = matrix - mean
    reconstructed = (centered @ basis.T) @ basis
    residual = centered - reconstructed
    squared = residual ** 2
    score_array = squared.sum(axis=1)
    top_indices = np.argmax(squared, axis=1)
    scores: list[float] = []
    top_features: list[str | None] = []
    top_values: list[float | None] = []
    for index in range(matrix.shape[0]):
        total = float(score_array[index])
        top = int(top_indices[index])
        scores.append(total)
        top_features.append(model.feature_names[top])
        top_values.append(float(squared[index, top] / total) if total > 0 else 0.0)
    return ScoreResult(
        method="pca_reconstruction",
        scores=scores,
        explanation_type="reconstruction_residual_share",
        explanation_feature=top_features,
        explanation_value=top_values,
    )


def _fit_isolation_forest(machine_id: str, matrix: object) -> FittedMLModel:
    deps = require_ml_dependencies()
    np = deps["np"]
    IsolationForest = deps["IsolationForest"]
    n_samples = int(matrix.shape[0])
    max_samples = min(IFOREST_MAX_SAMPLES, n_samples)
    estimator = IsolationForest(
        n_estimators=IFOREST_N_ESTIMATORS,
        max_samples=max_samples,
        max_features=1.0,
        bootstrap=False,
        random_state=IFOREST_RANDOM_STATE,
        n_jobs=1,
        contamination="auto",
    )
    estimator.fit(matrix)
    fitted_metadata: dict[str, object] = {
        "n_estimators": IFOREST_N_ESTIMATORS,
        "max_samples": max_samples,
        "max_features": 1.0,
        "bootstrap": False,
        "random_state": IFOREST_RANDOM_STATE,
        "n_jobs": 1,
        "contamination": "auto",
        "score_definition": "anomaly_score = -score_samples(X); higher = more anomalous",
    }
    return FittedMLModel(
        method="isolation_forest",
        machine_id=machine_id,
        training_rows=n_samples,
        feature_names=FEATURE_NAMES,
        metadata=fitted_metadata,
        state={"np": np, "estimator": estimator},
    )


def _score_isolation_forest(model: FittedMLModel, matrix: object) -> ScoreResult:
    estimator = model.state["estimator"]
    raw_scores = estimator.score_samples(matrix)
    scores = [float(-value) for value in raw_scores]
    return ScoreResult(
        method="isolation_forest",
        scores=scores,
        explanation_type="none",
        explanation_feature=[None] * len(scores),
        explanation_value=[None] * len(scores),
    )


def _fit_knn(machine_id: str, matrix: object) -> FittedMLModel:
    np = require_ml_dependencies()["np"]
    n_samples = int(matrix.shape[0])
    if n_samples < 2:
        raise MLModelError("kNN needs at least two training rows for leave-one-out scoring.")
    fitted_metadata: dict[str, object] = {
        "k_requested": KNN_NEIGHBORS,
        "k_training": min(KNN_NEIGHBORS, n_samples - 1),
        "k_evaluation": min(KNN_NEIGHBORS, n_samples),
        "algorithm": "exact brute-force Euclidean search",
        "metric": "euclidean",
        "weights": "uniform",
        "training_score_rule": "leave-one-out; the row's own index is excluded",
        "score_definition": (
            "mean Euclidean distance to k nearest training rows in scaled feature space; "
            "higher = more anomalous"
        ),
    }
    return FittedMLModel(
        method="knn_distance",
        machine_id=machine_id,
        training_rows=n_samples,
        feature_names=FEATURE_NAMES,
        metadata=fitted_metadata,
        state={"np": np, "X_train": np.array(matrix, dtype=np.float64, copy=True)},
    )


def _knn_neighbors(
    np: object,
    attribute: str,
    X_reference: object,
    X_query: object,
    n_neighbors: int,
) -> tuple[object, object]:
    deps = require_ml_dependencies()
    estimator = deps["NearestNeighbors"](
        n_neighbors=n_neighbors,
        algorithm="brute",
        metric="euclidean",
        n_jobs=1,
    )
    estimator.fit(X_reference)
    distances, indices = estimator.kneighbors(X_query)
    return (
        np.asarray(distances, dtype=np.float64),
        np.asarray(indices, dtype=np.int64),
    )


def _top_gap(
    np: object,
    feature_names: tuple[str, ...],
    gaps: object,
) -> tuple[str, float]:
    top = int(np.argmax(gaps))
    return feature_names[top], float(gaps[top])


def _score_knn_training(model: FittedMLModel, matrix: object) -> ScoreResult:
    np = model.state["np"]
    X_train = model.state["X_train"]
    n_samples = int(X_train.shape[0])
    k = min(KNN_NEIGHBORS, n_samples - 1)
    if k < 1:
        raise MLModelError("kNN needs at least two training rows.")
    distances, indices = _knn_neighbors(np, "training", X_train, X_train, k + 1)
    score_values: list[float] = []
    explanation_features: list[str | None] = []
    explanation_values: list[float | None] = []
    for row_index in range(n_samples):
        neighbor_distances: list[float] = []
        neighbor_indices: list[int] = []
        for column in range(indices.shape[1]):
            candidate = int(indices[row_index, column])
            if candidate == row_index:
                continue
            neighbor_distances.append(float(distances[row_index, column]))
            neighbor_indices.append(candidate)
            if len(neighbor_indices) == k:
                break
        if len(neighbor_indices) < k:
            # Rare tie fallback: compute exact distances and exclude this row by index.
            all_distances = np.sqrt(np.sum((X_train - X_train[row_index]) ** 2, axis=1))
            order = [int(j) for j in np.argsort(all_distances, kind="stable") if int(j) != row_index][:k]
            neighbor_indices = order
            neighbor_distances = [float(all_distances[j]) for j in order]
        score_values.append(float(np.mean(neighbor_distances)))
        gaps = np.mean(np.abs(X_train[neighbor_indices] - X_train[row_index]), axis=0)
        feature, value = _top_gap(np, model.feature_names, gaps)
        explanation_features.append(feature)
        explanation_values.append(value)
    return ScoreResult(
        method="knn_distance",
        scores=score_values,
        explanation_type="nearest_neighbor_feature_gap",
        explanation_feature=explanation_features,
        explanation_value=explanation_values,
    )


def _score_knn_evaluation(model: FittedMLModel, matrix: object) -> ScoreResult:
    np = model.state["np"]
    X_train = model.state["X_train"]
    n_train = int(X_train.shape[0])
    k = min(KNN_NEIGHBORS, n_train)
    if k < 1:
        raise MLModelError("kNN needs at least one training row for evaluation.")
    distances, indices = _knn_neighbors(np, "evaluation", X_train, matrix, k)
    score_values: list[float] = []
    explanation_features: list[str | None] = []
    explanation_values: list[float | None] = []
    for row_index in range(matrix.shape[0]):
        score_values.append(float(np.mean(distances[row_index])))
        neighbor_rows = X_train[indices[row_index]]
        gaps = np.mean(np.abs(neighbor_rows - matrix[row_index]), axis=0)
        feature, value = _top_gap(np, model.feature_names, gaps)
        explanation_features.append(feature)
        explanation_values.append(value)
    return ScoreResult(
        method="knn_distance",
        scores=score_values,
        explanation_type="nearest_neighbor_feature_gap",
        explanation_feature=explanation_features,
        explanation_value=explanation_values,
    )


def fit_ml_model(
    method: str,
    machine_id: str,
    feature_rows: list[dict[str, float]],
) -> FittedMLModel:
    """Fit one Phase 4 ML model using feature rows only."""
    if method not in ML_METHODS:
        raise MLModelError(f"Unknown ML method: {method}.")
    if not machine_id:
        raise MLModelError("machine_id is required.")
    matrix = feature_matrix(feature_rows, FEATURE_NAMES)
    if method == "pca_reconstruction":
        return _fit_pca(machine_id, matrix)
    if method == "isolation_forest":
        return _fit_isolation_forest(machine_id, matrix)
    return _fit_knn(machine_id, matrix)


def score_training(model: FittedMLModel, feature_rows: list[dict[str, float]]) -> ScoreResult:
    """Score the fitted training rows; kNN uses leave-one-out neighbours."""
    if model.method not in ML_METHODS:
        raise MLModelError(f"Unknown ML method: {model.method}.")
    matrix = feature_matrix(feature_rows, model.feature_names)
    if int(matrix.shape[0]) != model.training_rows:
        raise MLModelError("Training scoring needs the same number of rows used for fitting.")
    if model.method == "pca_reconstruction":
        return _score_pca(model, matrix)
    if model.method == "isolation_forest":
        return _score_isolation_forest(model, matrix)
    return _score_knn_training(model, matrix)


def score_evaluation(model: FittedMLModel, feature_rows: list[dict[str, float]]) -> ScoreResult:
    """Score new rows with a fitted model; labels are never read."""
    if model.method not in ML_METHODS:
        raise MLModelError(f"Unknown ML method: {model.method}.")
    matrix = feature_matrix(feature_rows, model.feature_names)
    if model.method == "pca_reconstruction":
        return _score_pca(model, matrix)
    if model.method == "isolation_forest":
        return _score_isolation_forest(model, matrix)
    return _score_knn_evaluation(model, matrix)


def model_summary(model: FittedMLModel) -> dict[str, object]:
    """Return JSON-friendly fitted-model metadata without runtime objects."""
    payload: dict[str, object] = {
        "machine_id": model.machine_id,
        "method": model.method,
        "training_rows": model.training_rows,
        "feature_names": list(model.feature_names),
    }
    payload.update(copy.deepcopy(model.metadata))
    return payload
