"""Clustering task runner for discovering hotel booking segments.

Unsupervised discovery of booking-level segments using behavioral, stay,
party, channel, and pricing features. Labels are never used for tuning
``docs/leakage_audit.md``.

Scale
-----
Agglomerative, spectral, density-based and consensus methods are quadratic
in the number of rows, so the analysis runs on a ``ANALYSIS_SAMPLE`` rows
and ``SEED=42``); the sampling fraction is reported in every run's parameters.
Consensus clustering and silhouette/ARI estimates use a further ``CONSENSUS_SAMPLE`` rows.

Stages
------
1. **Baseline** — KMeans / GaussianMixture / Agglomerative / HDBSCAN / DBSCAN
   over a PCA embedding, evaluated with silhouette ↑, Calinski-Harabasz ↑ and
   Davies-Bouldin ↓, plus bootstrap ARI stability.
2. **Optimized** — Optuna tuning of KMeans and GaussianMixture on the composite
   quality objective.
3. **Consensus** — co-association matrix over bootstrap KMeans runs, average
   linkage on the agreement distance, PAC and ARI agreement reported.
4. **Segments** — business profile table for the promoted partition.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline

from hotel_booking.data.load import load_dataset
from hotel_booking.data.validate import validate_schema
from hotel_booking.experiment.config import (
    ExperimentStage,
    model_family_from_name,
    set_global_seed,
)
from hotel_booking.experiment.tracker import ExperimentTracker
from hotel_booking.preprocessing.leakage import (
    build_preprocessor,
    leakage_columns_for_task,
)
from hotel_booking.tuning.tuner import OptunaTuner, TuningResult

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

LEAKAGE_COLS = leakage_columns_for_task("clustering")

# Outcome labels and post-booking status fields never enter clustering.
EXCLUDED_FEATURES = set(LEAKAGE_COLS)

SEED = 42
PRIMARY_METRIC = "silhouette"
ANALYSIS_SAMPLE = 8000
CONSENSUS_SAMPLE = 3000
SILHOUETTE_SAMPLE = 4000
PCA_COMPONENTS = 10
N_BOOTSTRAP = 5
N_CONSENSUS_RUNS = 10


# ---------------------------------------------------------------------------
# Data loading, sampling & embeddings
# ---------------------------------------------------------------------------

def get_feature_columns(frame: pd.DataFrame) -> list[str]:
    """Return feature columns excluding outcome/status leakage fields."""
    return [col for col in frame.columns if col not in EXCLUDED_FEATURES]


def _coerce_feature_dtypes(X: pd.DataFrame) -> pd.DataFrame:
    """Convert pandas nullable dtypes into plain numpy ones.

    ``load_dataset`` returns ``Int64``/``string`` extension dtypes whose
    ``pd.NA`` sentinel breaks scikit-learn's imputer on object columns.
    """
    coerced = pd.DataFrame(index=X.index)
    for column in X.columns:
        series = X[column]
        if is_numeric_dtype(series):
            coerced[column] = pd.to_numeric(series, errors="coerce").astype("float64")
        else:
            coerced[column] = series.astype("object").where(series.notna(), np.nan)
    return coerced


def load_and_prepare_data(
    data_path: str | Path,
    n_rows: int = ANALYSIS_SAMPLE,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Load H2, validate it and draw the deterministic analysis subsample.

    Returns:
        sample: coerced subsample matrix (n_rows or fewer)
        frame: full original frame
        feature_cols: feature column names
    """
    frame = load_dataset(data_path)
    issues = validate_schema(frame)
    if issues:
        raise ValueError(f"Schema validation failed: {issues}")

    feature_cols = get_feature_columns(frame)
    sample = _coerce_feature_dtypes(frame[feature_cols])
    if n_rows is not None and len(sample) > n_rows:
        sample = sample.sample(n=n_rows, random_state=seed).reset_index(drop=True)
    return sample, frame, feature_cols


def split_feature_types(
    X: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[list[str], list[str]]:
    """Split *feature_cols* into numeric and categorical column names."""
    numeric_cols = [c for c in feature_cols if is_numeric_dtype(X[c])]
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]
    return numeric_cols, categorical_cols


def make_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    scaler: str = "robust",
) -> Pipeline:
    """Mixed-type preprocessing: impute, scale numerics, one-hot categoricals."""
    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(numeric_cols, categorical_cols, numeric_scaler=scaler),
            )
        ]
    )


def embed(
    X: pd.DataFrame,
    feature_cols: list[str],
    n_components: int = PCA_COMPONENTS,
    seed: int = SEED,
) -> tuple[np.ndarray, dict[str, float], Any]:
    """Return a PCA embedding of the mixed-type feature matrix.

    Preprocessing is fit once on the unsupervised analysis sample (no labels are
    involved, so there is nothing to leak) and PCA keeps ``n_components``
    components; the explained-variance profile is returned for reporting.
    """
    numeric_cols, categorical_cols = split_feature_types(X, feature_cols)
    preprocessor = make_preprocessor(numeric_cols, categorical_cols)
    matrix = preprocessor.fit_transform(X)
    matrix = np.asarray(matrix, dtype="float64")

    n_components = int(min(n_components, matrix.shape[0] - 1, matrix.shape[1]))
    pca = PCA(n_components=n_components, random_state=seed)
    embedding = pca.fit_transform(matrix)
    explained = {
        "pca_components": float(n_components),
        "pca_explained_variance": float(pca.explained_variance_ratio_.sum()),
    }
    return np.asarray(embedding, dtype="float64"), explained, preprocessor


# ---------------------------------------------------------------------------
# Metrics & stability
# ---------------------------------------------------------------------------

def clustering_metrics(
    embedding: np.ndarray,
    labels: np.ndarray,
    silhouette_sample: int = SILHOUETTE_SAMPLE,
    seed: int = SEED,
) -> dict[str, float]:
    """Return internal validity metrics for one partition (no labels involved)."""
    labels = np.asarray(labels)
    finite = labels >= 0  # density methods can mark noise as -1
    labelled = np.unique(labels[finite])
    out: dict[str, float] = {
        "n_clusters": float(labelled.size),
        "noise_share": float(1.0 - finite.mean()),
    }
    if labelled.size < 2 or finite.sum() < 10:
        out.update(
            {
                "silhouette": float("nan"),
                "calinski_harabasz": float("nan"),
                "davies_bouldin": float("nan"),
            }
        )
        return out

    points = embedding[finite]
    assigned = labels[finite]
    rng = np.random.default_rng(seed)
    if points.shape[0] > silhouette_sample:
        idx = rng.choice(points.shape[0], silhouette_sample, replace=False)
        sil_points, sil_labels = points[idx], assigned[idx]
    else:
        sil_points, sil_labels = points, assigned
    out["silhouette"] = float(silhouette_score(sil_points, sil_labels))
    out["calinski_harabasz"] = float(calinski_harabasz_score(points, assigned))
    out["davies_bouldin"] = float(davies_bouldin_score(points, assigned))
    return out


def bootstrap_stability(
    fit_predict: Callable[[np.ndarray, np.ndarray], np.ndarray],
    embedding: np.ndarray,
    base_labels: np.ndarray,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> tuple[float, float]:
    """Refit on bootstrap resamples and score label agreement on the full sample."""
    rng = np.random.default_rng(seed)
    scores: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, embedding.shape[0], embedding.shape[0])
        bootstrap_labels = fit_predict(embedding[idx], base_labels)
        # Match bootstrap clusters back to the base partition via nearest centroid.
        centroids = {
            label: embedding[idx][bootstrap_labels == label].mean(axis=0)
            for label in np.unique(bootstrap_labels)
            if label >= 0
        }
        if not centroids:
            continue
        keys = list(centroids)
        centroid_matrix = np.vstack([centroids[key] for key in keys])
        distances = ((embedding[:, None, :] - centroid_matrix[None, :, :]) ** 2).sum(axis=2)
        projected = np.asarray(keys)[distances.argmin(axis=1)]
        scores.append(float(adjusted_rand_score(base_labels, projected)))
    if not scores:
        return float("nan"), float("nan")
    return float(np.mean(scores)), float(np.std(scores))


def composite_scores(metrics_frame: pd.DataFrame) -> pd.Series:
    """Rank-normalise the three internal metrics into a single composite score.

    Composite = 0.4·silhouette↑ + 0.4·CH↑ + 0.2·DB↓ (min-max normalised per
    column, NaN treated as the worst value).
    """

    def _norm(series: pd.Series, higher_is_better: bool) -> pd.Series:
        values = series.astype("float64").replace([np.inf, -np.inf], np.nan)
        if values.notna().sum() == 0:
            return pd.Series(0.0, index=series.index)
        fill = values.min() if higher_is_better else values.max()
        values = values.fillna(fill)
        span = values.max() - values.min()
        if span < 1e-12:
            return pd.Series(0.5, index=series.index)
        scaled = (values - values.min()) / span
        return scaled if higher_is_better else 1.0 - scaled

    return (
        0.4 * _norm(metrics_frame["silhouette"], True)
        + 0.4 * _norm(metrics_frame["calinski_harabasz"], True)
        + 0.2 * _norm(metrics_frame["davies_bouldin"], False)
    )


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def _clean_params(params: dict[str, Any]) -> dict[str, Any]:
    """Drop values MLflow cannot store (``None``, NaN) from a parameter dict."""
    cleaned: dict[str, Any] = {}
    for key, value in params.items():
        if value is None:
            continue
        if isinstance(value, float) and not np.isfinite(value):
            continue
        cleaned[key] = value
    return cleaned


def _loggable_metrics(metrics: dict[str, float]) -> dict[str, float]:
    """Keep only finite metrics; MLflow rejects non-numeric values."""
    return {
        key: float(value)
        for key, value in metrics.items()
        if isinstance(value, (int, float, np.floating)) and np.isfinite(value)
    }


def log_run(
    *,
    stage: str,
    model_name: str,
    model_family: str | None,
    params: dict[str, Any],
    metrics: dict[str, float],
    artifact: Any | None,
    artifact_name: str,
    mlflow_uri: str,
    artifact_root: str,
) -> str | None:
    """Log one clustering run through the shared ``ExperimentTracker``."""
    tracker = ExperimentTracker(
        task="clustering",
        stage=stage,
        model_name=model_name,
        model_family=model_family_from_name(model_name),
        uri=mlflow_uri,
        artifact_root=artifact_root,
    )
    with tracker:
        tracker.log_params(_clean_params(params))
        tracker.log_metrics(_loggable_metrics(metrics))
        if artifact is not None:
            tracker.log_model_artifact(artifact, artifact_name)
    return tracker.run_id


# ---------------------------------------------------------------------------
# Baseline
# ---------------------------------------------------------------------------

def baseline_candidates() -> list[tuple[str, dict[str, Any], Callable[..., Any]]]:
    """Return ``(name, params, factory)`` triples for the baseline sweep."""
    return [
        ("KMeans_k3", {"n_clusters": 3}, KMeans),
        ("KMeans_k5", {"n_clusters": 5}, KMeans),
        ("KMeans_k8", {"n_clusters": 8}, KMeans),
        ("GaussianMixture_k3", {"n_components": 3}, GaussianMixture),
        ("GaussianMixture_k5", {"n_components": 5}, GaussianMixture),
        ("Agglomerative_ward_k3", {"n_clusters": 3, "linkage": "ward"}, AgglomerativeClustering),
        ("Agglomerative_ward_k5", {"n_clusters": 5, "linkage": "ward"}, AgglomerativeClustering),
        ("HDBSCAN", {"min_cluster_size": 150}, _hdbscan_factory()),
        ("DBSCAN", {"eps": 1.2, "min_samples": 25}, DBSCAN),
    ]


def _hdbscan_factory() -> Callable[..., Any]:
    """Prefer scikit-learn's HDBSCAN, fall back to the standalone package."""
    try:
        from sklearn.cluster import HDBSCAN

        return HDBSCAN
    except ImportError:  # pragma: no cover - older sklearn
        import hdbscan

        return hdbscan.HDBSCAN


def _fit_predict(
    factory: Callable[..., Any],
    params: dict[str, Any],
    embedding: np.ndarray,
    seed: int = SEED,
) -> np.ndarray:
    """Instantiate *factory* with *params* and return its cluster labels."""
    kwargs = dict(params)
    if factory in (AgglomerativeClustering,):
        wrapper = factory(**kwargs)
        return np.asarray(wrapper.fit_predict(embedding))
    if factory is DBSCAN:
        return np.asarray(factory(**kwargs).fit_predict(embedding))
    if factory is KMeans:
        return np.asarray(
            factory(random_state=seed, n_init=10, **kwargs).fit_predict(embedding)
        )
    if factory is GaussianMixture:
        return np.asarray(factory(random_state=seed, **kwargs).fit_predict(embedding))
    # HDBSCAN / hdbscan.HDBSCAN
    return np.asarray(factory(**kwargs).fit_predict(embedding))


def run_baseline(
    embedding: np.ndarray,
    mlflow_uri: str,
    artifact_root: str,
    candidates: list[tuple[str, dict[str, Any], Callable[..., Any]]] | None = None,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> dict[str, dict[str, Any]]:
    """Evaluate every baseline clustering candidate and log each run."""
    candidates = candidates if candidates is not None else baseline_candidates()
    results: dict[str, dict[str, Any]] = {}

    for name, params, factory in candidates:
        print(f"[baseline] {name}")
        started = time.time()
        try:
            labels = _fit_predict(factory, params, embedding, seed)
        except Exception as exc:  # degenerate configs must not kill the sweep
            print(f"  skipped: {exc!r}")
            continue
        metrics = clustering_metrics(embedding, labels, seed=seed)
        if metrics["n_clusters"] < 2:
            print("  skipped: fewer than two clusters")
            continue
        ari_mean, ari_std = bootstrap_stability(
            lambda sample, _base, _f=factory, _p=params: _fit_predict(
                _f, _p, sample, seed
            ),
            embedding,
            labels,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        metrics["ari_stability"] = ari_mean
        metrics["ari_stability_std"] = ari_std
        metrics["train_time_sec"] = float(time.time() - started)

        run_id = log_run(
            stage=ExperimentStage.BASELINE.value,
            model_name=name,
            model_family=model_family_from_name(name),
            params={"model": name, **params, "sample_rows": float(embedding.shape[0])},
            metrics=metrics,
            artifact=None,
            artifact_name=f"clustering_{name}.joblib",
            mlflow_uri=mlflow_uri,
            artifact_root=artifact_root,
        )
        results[name] = {
            "run_id": run_id,
            "model_family": model_family_from_name(name),
            "params": _clean_params({"model": name, **params}),
            "metrics": metrics,
            "labels": labels,
        }
        print(
            f"  k={metrics['n_clusters']:.0f} silhouette {metrics['silhouette']:.4f} "
            f"| ARI stability {ari_mean:.3f}"
        )

    return results


# ---------------------------------------------------------------------------
# Optuna optimization
# ---------------------------------------------------------------------------

def run_optimization(
    embedding: np.ndarray,
    mlflow_uri: str,
    artifact_root: str,
    n_trials: int = 20,
    timeout_sec: int = 900,
    seed: int = SEED,
) -> dict[str, dict[str, Any]]:
    """Tune KMeans and GaussianMixture on silhouette (unsupervised only)."""
    studies: dict[str, Callable[[Any], Any]] = {
        "KMeans": lambda trial: KMeans(
            n_clusters=trial.suggest_int("n_clusters", 2, 12),
            random_state=seed,
            n_init=10,
        ),
        "GaussianMixture": lambda trial: GaussianMixture(
            n_components=trial.suggest_int("n_components", 2, 10),
            covariance_type=trial.suggest_categorical(
                "covariance_type", ["full", "diag"]
            ),
            random_state=seed,
        ),
    }

    results: dict[str, dict[str, Any]] = {}
    for model_name, estimator_fn in studies.items():
        print(f"[tune] {model_name} ({n_trials} trials)")

        def objective(trial: Any, _X: Any = None, _y: Any = None) -> float:
            estimator = estimator_fn(trial)
            labels = np.asarray(estimator.fit_predict(embedding))
            if np.unique(labels).size < 2:
                raise ValueError("degenerate partition")
            metrics = clustering_metrics(embedding, labels, seed=seed)
            if not np.isfinite(metrics["silhouette"]):
                raise ValueError("undefined silhouette")
            trial.set_user_attr("silhouette", metrics["silhouette"])
            return float(metrics["silhouette"])

        tracker = ExperimentTracker(
            task="clustering",
            stage=ExperimentStage.OPTIMIZED.value,
            model_name=model_name,
            model_family=model_family_from_name(model_name),
            uri=mlflow_uri,
            artifact_root=artifact_root,
        )
        tuner = OptunaTuner(
            task="clustering",
            model_family=model_family_from_name(model_name),
            model_name=model_name,
            estimator_fn=estimator_fn,
            direction="maximize",
            n_trials=n_trials,
            timeout_sec=timeout_sec,
            seed=seed,
            tracker=tracker,
            primary_metric=PRIMARY_METRIC,
            objective_fn=objective,
        )

        with tracker:
            tuning: TuningResult = tuner.run(embedding, None)
            if not tuning.best_params:
                print(f"  no completed trial for {model_name}; skipping promotion")
                continue

            if model_name == "KMeans":
                fitted = KMeans(random_state=seed, n_init=10, **tuning.best_params)
            else:
                fitted = GaussianMixture(random_state=seed, **tuning.best_params)
            labels = np.asarray(fitted.fit_predict(embedding))

            metrics = clustering_metrics(embedding, labels, seed=seed)
            ari_mean, ari_std = bootstrap_stability(
                lambda sample, _base, _n=model_name, _p=tuning.best_params: _fit_predict(
                    KMeans if _n == "KMeans" else GaussianMixture, _p, sample, seed
                ),
                embedding,
                labels,
                seed=seed,
            )
            metrics["ari_stability"] = ari_mean
            metrics["ari_stability_std"] = ari_std

            params = _clean_params(
                {
                    "model": model_name,
                    **tuning.best_params,
                    "sample_rows": float(embedding.shape[0]),
                }
            )
            tracker.log_params(params)
            tracker.log_metrics(
                _loggable_metrics({**metrics, "n_trials": float(tuning.n_completed_trials)})
            )

        results[model_name] = {
            "run_id": tracker.run_id,
            "model_family": model_family_from_name(model_name),
            "params": params,
            "best_params": dict(tuning.best_params),
            "metrics": metrics,
            "labels": labels,
            "n_trials": tuning.n_completed_trials,
        }
        print(
            f"  best silhouette {tuning.best_score:.4f} | k="
            f"{metrics['n_clusters']:.0f} | ARI stability {ari_mean:.3f}"
        )

    return results


# ---------------------------------------------------------------------------
# Consensus ensemble
# ---------------------------------------------------------------------------

def run_consensus_ensemble(
    embedding: np.ndarray,
    tuned_models: dict[str, dict[str, Any]],
    mlflow_uri: str,
    artifact_root: str,
    n_runs: int = N_CONSENSUS_RUNS,
    sample_rows: int = CONSENSUS_SAMPLE,
    seed: int = SEED,
) -> dict[str, dict[str, Any]]:
    """Co-association consensus over bootstrap KMeans runs + hierarchical cut."""
    if not tuned_models:
        print("[ensemble] no tuned model available; skipping consensus")
        return {}

    best_name = max(
        tuned_models,
        key=lambda name: tuned_models[name]["metrics"].get("silhouette", -np.inf),
    )
    best = tuned_models[best_name]
    k = int(best["metrics"]["n_clusters"])
    if k < 2:
        print("[ensemble] tuned partition has fewer than two clusters; skipping")
        return {}

    rng = np.random.default_rng(seed)
    if embedding.shape[0] > sample_rows:
        idx = rng.choice(embedding.shape[0], sample_rows, replace=False)
        points = embedding[idx]
    else:
        idx = np.arange(embedding.shape[0])
        points = embedding

    print(f"[ensemble] ConsensusKMeans (k={k}, {n_runs} bootstrap runs)")
    started = time.time()
    coassociation = np.zeros((points.shape[0], points.shape[0]), dtype="float64")
    for _ in range(n_runs):
        boot = rng.integers(0, points.shape[0], points.shape[0])
        labels = KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(points[boot])
        membership = np.zeros((points.shape[0], k))
        membership[np.arange(points.shape[0]), labels] = 1.0
        coassociation += membership @ membership.T
    coassociation /= n_runs

    distance = 1.0 - coassociation
    consensus_labels = np.asarray(
        AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage="average")
            .fit_predict(distance)
    )

    # PAC: share of pairs whose agreement lies in the ambiguous band.
    upper = np.triu_indices(points.shape[0], k=1)
    agreement = coassociation[upper]
    pac = float(((agreement > 0.1) & (agreement < 0.9)).mean())

    expanded = _expand_labels(consensus_labels, idx, embedding)
    metrics = clustering_metrics(embedding, expanded, seed=seed)
    metrics["pac"] = pac
    metrics["consensus_runs"] = float(n_runs)
    metrics["ari_vs_tuned"] = float(
        adjusted_rand_score(best["labels"][idx], consensus_labels)
    )
    metrics["train_time_sec"] = float(time.time() - started)

    run_id = log_run(
        stage=ExperimentStage.ENSEMBLE.value,
        model_name="ConsensusKMeans",
        model_family=model_family_from_name("ConsensusKMeans"),
        params={
            "model": "ConsensusKMeans",
            "n_clusters": k,
            "n_runs": n_runs,
            "linkage": "average",
            "base_model": best_name,
            "sample_rows": float(points.shape[0]),
        },
        metrics=metrics,
        artifact=None,
        artifact_name="clustering_consensus.joblib",
        mlflow_uri=mlflow_uri,
        artifact_root=artifact_root,
    )
    print(
        f"  silhouette {metrics['silhouette']:.4f} | PAC {pac:.3f} | "
        f"ARI vs tuned {metrics['ari_vs_tuned']:.3f}"
    )
    return {
        "ConsensusKMeans": {
            "run_id": run_id,
            "model_family": model_family_from_name("ConsensusKMeans"),
            "params": _clean_params({"model": "ConsensusKMeans", "n_clusters": k}),
            "metrics": metrics,
            "labels": _expand_labels(consensus_labels, idx, embedding),
        }
    }


def _expand_labels(
    subset_labels: np.ndarray,
    subset_idx: np.ndarray,
    embedding: np.ndarray,
) -> np.ndarray:
    """Propagate subsample labels to every row by nearest subset centroid."""
    if subset_idx.size == embedding.shape[0]:
        return np.asarray(subset_labels)
    centroid_keys = np.unique(subset_labels)
    centroids = np.vstack(
        [embedding[subset_idx][subset_labels == key].mean(axis=0) for key in centroid_keys]
    )
    distances = ((embedding[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    return np.asarray(centroid_keys)[distances.argmin(axis=1)]


# ---------------------------------------------------------------------------
# Segment profiles
# ---------------------------------------------------------------------------

def segment_profiles(
    frame: pd.DataFrame,
    labels: np.ndarray,
    feature_cols: list[str],
    top_n: int = 5,
) -> pd.DataFrame:
    """Describe each cluster with size, booking mix and outcome-free means."""
    labelled = frame[feature_cols].copy()
    labelled["cluster"] = np.asarray(labels)
    numeric_cols = [
        col for col in feature_cols if is_numeric_dtype(labelled[col])
    ]
    summary_columns = [
        col
        for col in (
            "LeadTime",
            "ADR",
            "StaysInWeekNights",
            "StaysInWeekendNights",
            "Adults",
            "PreviousCancellations",
            "TotalOfSpecialRequests",
        )
        if col in numeric_cols
    ]

    rows: list[dict[str, Any]] = []
    for cluster, group in labelled.groupby("cluster"):
        record: dict[str, Any] = {
            "cluster": int(cluster),
            "bookings": int(len(group)),
            "share": float(len(group) / len(labelled)),
        }
        for column in summary_columns:
            record[f"mean_{column}"] = float(group[column].mean())
        for column in ("MarketSegment", "DistributionChannel", "DepositType"):
            if column in group:
                record[f"top_{column}"] = str(group[column].mode().iloc[0])
        rows.append(record)

    profiles = pd.DataFrame(rows).sort_values("bookings", ascending=False)
    profiles = profiles.head(top_n) if top_n else profiles
    return profiles.reset_index(drop=True)


def write_segment_report(
    profiles: pd.DataFrame,
    metrics: dict[str, float],
    model_name: str,
    report_dir: str | Path,
) -> Path:
    """Write the tracked business-segment report for the promoted partition."""
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    target = report_dir / "clustering_segments.md"

    lines = [
        "# Booking Segments — Clustering Summary",
        "",
        f"Promoted partition: **{model_name}** "
        f"({metrics.get('n_clusters', float('nan')):.0f} clusters).",
        "",
        "| Metric | Value |",
        "| --- | --- |",
    ]
    for key in (
        "silhouette",
        "calinski_harabasz",
        "davies_bouldin",
        "ari_stability",
        "n_clusters",
        "noise_share",
    ):
        if key in metrics and np.isfinite(metrics[key]):
            lines.append(f"| {key} | {metrics[key]:.4f} |")
    lines += ["", "## Segment profiles", ""]
    if profiles.empty:
        lines.append("_No profiles available._")
    else:
        columns = list(profiles.columns)
        lines.append("| " + " | ".join(columns) + " |")
        lines.append("| " + " | ".join("---" for _ in columns) + " |")
        for _, row in profiles.iterrows():
            cells = []
            for column in columns:
                value = row[column]
                cells.append(f"{value:.4f}" if isinstance(value, float) else str(value))
            lines.append("| " + " | ".join(cells) + " |")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def write_summary_csv(task: str, df: pd.DataFrame, report_dir: str | Path) -> Path:
    """Write the tracked promoted-run summary table for PR review."""
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    target = report_dir / f"{task}_summary.csv"
    if df.empty:
        target.write_text("", encoding="utf-8")
        return target

    rows: list[dict[str, Any]] = []
    for _, row in df.sort_values("rank").iterrows():
        metrics = row.get("_metrics") or {}
        record: dict[str, Any] = {
            "rank": row.get("rank"),
            "stage": row.get("stage"),
            "model_family": row.get("model_family"),
            "model_name": row.get("model_name"),
            "primary_value": row.get("_primary_value"),
            "delta_vs_best_baseline": row.get("delta_vs_best_baseline"),
            "run_id": row.get("run_id"),
            "timestamp": row.get("timestamp"),
            "git_commit": row.get("git_commit"),
            "branch": row.get("branch"),
        }
        for key, value in sorted(metrics.items()):
            record[key] = value
        record["params"] = row.get("params")
        rows.append(record)

    pd.DataFrame(rows).to_csv(target, index=False)
    return target


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def run_clustering_pipeline(
    data_path: str = "data/raw/H2.csv",
    mlflow_uri: str = "sqlite:///artifacts/metrics.db",
    artifact_root: str = "artifacts",
    output_dir: str = "outputs",
    report_dir: str = "docs/reports",
    n_trials: int = 20,
    timeout_sec: int = 900,
    seed: int = SEED,
    n_rows: int = ANALYSIS_SAMPLE,
    pca_components: int = PCA_COMPONENTS,
    baseline_candidates_override: list[
        tuple[str, dict[str, Any], Callable[..., Any]]
    ] | None = None,
    run_consensus: bool = True,
) -> dict[str, Any]:
    """Run the complete clustering pipeline and write the tracked reports."""

    from hotel_booking.reporting.leaderboard import generate_leaderboard

    set_global_seed(seed)

    print("=" * 70)
    print("CLUSTERING PIPELINE — booking segments")
    print("=" * 70)

    X, frame, feature_cols = load_and_prepare_data(data_path, n_rows=n_rows, seed=seed)
    print(f"[data] analysis rows={len(X)} (of {len(frame)}) features={len(feature_cols)}")

    embedding, explained, _ = embed(X, feature_cols, pca_components, seed)
    print(
        f"[embed] PCA components={explained['pca_components']:.0f} "
        f"explained variance={explained['pca_explained_variance']:.3f}"
    )

    baseline_results = run_baseline(
        embedding,
        mlflow_uri,
        artifact_root,
        candidates=baseline_candidates_override,
        seed=seed,
    )
    tuned_results = run_optimization(
        embedding,
        mlflow_uri,
        artifact_root,
        n_trials=n_trials,
        timeout_sec=timeout_sec,
        seed=seed,
    )
    consensus_results: dict[str, dict[str, Any]] = {}
    if run_consensus:
        consensus_results = run_consensus_ensemble(
            embedding, tuned_results, mlflow_uri, artifact_root, seed=seed
        )

    promoted, csv_path, md_path = generate_leaderboard(
        task="clustering",
        primary_metric=PRIMARY_METRIC,
        higher_is_better=True,
        raw_output_dir=output_dir,
        report_dir=report_dir,
    )
    summary_path = write_summary_csv("clustering", promoted, report_dir)

    # Promote the best partition by the composite score and describe it.
    candidates = {**baseline_results, **tuned_results, **consensus_results}
    metrics_frame = pd.DataFrame(
        {name: info["metrics"] for name, info in candidates.items()}
    ).T
    metrics_frame["composite"] = composite_scores(metrics_frame)
    best_name = str(metrics_frame["composite"].idxmax())
    best = candidates[best_name]
    profiles = segment_profiles(frame, best["labels"], feature_cols)
    segments_path = write_segment_report(
        profiles, best["metrics"], best_name, report_dir
    )
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    profiles.to_csv(Path(output_dir) / "clustering_segment_profiles.csv", index=False)
    metrics_frame.to_csv(Path(output_dir) / "clustering_composite_scores.csv")

    print(f"[report] {csv_path}")
    print(f"[report] {md_path}")
    print(f"[report] {summary_path}")
    print(f"[report] {segments_path} (promoted: {best_name})")
    print("CLUSTERING PIPELINE COMPLETE")

    return {
        "baseline": baseline_results,
        "optimized": tuned_results,
        "ensemble": consensus_results,
        "leaderboard": promoted,
        "profiles": profiles,
        "explained": explained,
        "promoted_model": best_name,
        "paths": {
            "raw_csv": str(csv_path),
            "leaderboard": str(md_path),
            "summary_csv": str(summary_path),
            "segments": str(segments_path),
        },
    }