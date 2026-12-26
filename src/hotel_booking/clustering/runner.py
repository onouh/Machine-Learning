"""Clustering task runner for discovering hotel booking segments.

Model selection (ML operation choice: clustering)
------------------------------------------------
This pipeline discovers natural segments (groups) in hotel booking data using
unsupervised learning. No target label is needed — the pipeline finds structure
 purely from feature similarity.
- Model families: KMeans, GaussianMixture, AgglomerativeClustering, HDBSCAN,
   DBSCAN.
- Selection metric: one composite score = 0.4·silhouette + 0.4·Calinski-Harabasz
  − 0.2·Davies-Bouldin (min-max normalised), shared by the leaderboard rank and
  promotion (``docs/reports/leaderboard.py`` owns the rule).
- Optuna tuning searches KMeans n_clusters (2–12) and GaussianMixture n_components
  (2–10) + covariance type, maximizing silhouette within each family.
- Consensus clustering: bootstrap KMeans runs → co-association matrix → hierarchical
  average-linkage cut → PAC (agreement fraction) and ARI vs. tuned partition.
- Segments: business-profile table (size, ADR mix, top MarketSegment etc.) is
  written for PR review.

Scale: analysis runs on a ``ANALYSIS_SAMPLE`` subset (default 8000 rows) with
``SEED=42``; the sampling fraction is reported in every run's parameters.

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

import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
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
from hotel_booking.experiment.tracing import trace_stage
from hotel_booking.experiment.tracker import (
    ExperimentTracker,
    clean_params,
    loggable_metrics,
)
from hotel_booking.preprocessing.leakage import (
    CLUSTERING_NON_STATIONARY_COLUMNS,
    arrival_dates_from_features,
    assert_disjoint_splits,
    booking_dates_from_features,
    build_preprocessor,
    deduplicate_train_data,
    group_holdout_indices,
    leakage_columns_for_task,
    near_duplicate_groups,
)
from hotel_booking.reporting.leaderboard import (
    composite_scores,
    generate_leaderboard,
    write_summary_csv,
)
from hotel_booking.tuning.tuner import OptunaTuner, TuningResult
from hotel_booking.utils.mlflow_utils import DEFAULT_ARTIFACT_DIR, DEFAULT_TRACKING_URI
from hotel_booking.utils.paths import (
    default_data_path,
    default_output_dir,
    default_report_dir,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

LEAKAGE_COLS = leakage_columns_for_task("clustering")

# Outcome labels and post-booking status fields never enter clustering.
EXCLUDED_FEATURES = set(LEAKAGE_COLS)

SEED = 42
# Ranking/promotion score (all stages) and the Optuna objective (within family).
PRIMARY_METRIC = "composite"
TUNING_METRIC = "silhouette"
ANALYSIS_SAMPLE = 8000
CONSENSUS_SAMPLE = 3000
SILHOUETTE_SAMPLE = 4000
PCA_COMPONENTS = 10
N_BOOTSTRAP = 5
N_CONSENSUS_RUNS = 10
# Share of the analysis sample held out to test cluster generalisation.
CLUSTER_TEST_SIZE = 0.25
# A partition earns full balance credit once every cluster holds >= this share.
MIN_CLUSTER_SHARE_FOR_FULL_CREDIT = 0.10
# Coverage gates (audit C5). A partition that leaves more than 20% of rows
# unassigned, or that isolates a cluster smaller than 5%, is not a usable
# segmentation and cannot win on geometry alone.
MAX_NOISE_SHARE = 0.20
MIN_CLUSTER_SHARE = 0.05

# Split provenance attached to every logged run so the tracked reports state the
# protocol their numbers came from (audit M5).
SPLIT_PROTOCOL: dict[str, Any] = {}


def record_split_protocol(
    n_rows: int,
    n_train: int,
    n_holdout: int,
    train_frame: pd.DataFrame | None = None,
    holdout_frame: pd.DataFrame | None = None,
) -> None:
    """Record how the analysis sample was split (booking_date chronological)."""
    SPLIT_PROTOCOL.clear()
    has_booking = (
        train_frame is not None and booking_dates_from_features(train_frame) is not None
    )
    SPLIT_PROTOCOL.update(
        {
            "split_policy": (
                "booking_date_chronological_holdout"
                if has_booking
                else "chronological_holdout"
            ),
            "cv_policy": "bootstrap_ari_stability",
            "grouping": "near_duplicate_booking_key",
            "dropped_non_stationary": sorted(CLUSTERING_NON_STATIONARY_COLUMNS),
            "data_rows": int(n_rows),
            "train_rows": int(n_train),
            "holdout_rows": int(n_holdout),
        }
    )
    for key, frame in (("train_window", train_frame), ("holdout_window", holdout_frame)):
        if frame is None:
            continue
        values = booking_dates_from_features(frame)
        if values is None:
            values = arrival_dates_from_features(frame)
        if values is not None and len(values):
            SPLIT_PROTOCOL[key] = f"{values.min():%Y-%m-%d}..{values.max():%Y-%m-%d}"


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


@trace_stage
def load_and_prepare_data(
    data_path: str | Path,
    n_rows: int = ANALYSIS_SAMPLE,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Load H2, validate it and draw the deterministic analysis subsample.

    Returns:
        sample: coerced subsample matrix (n_rows or fewer), original row index kept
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
        # Keep the original index: segment profiling joins the cluster labels
        # back onto exactly the sampled rows of the full frame.
        sample = sample.sample(n=n_rows, random_state=seed)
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
    scaler: str = "quantile",
    *,
    clip_quantile: float | None = 0.001,
    min_frequency: float | None = 0.01,
    block_balance: bool = True,
) -> Pipeline:
    """Mixed-type preprocessing for distance-based clustering.

    Defaults are chosen so no single block hijacks the distance metric:

    * numerics are clipped to training quantiles and mapped to a normal shape
      (``QuantileTransformer``), so ``LeadTime``'s long tail cannot dominate;
    * rare one-hot levels are folded into an infrequent bucket
      (``min_frequency``), so hundreds of country dummies cannot outvote the
      booking-behaviour columns;
    * numeric and categorical blocks are rescaled to equal total variance
      (``block_balance``).

    All three statistics are learned in ``fit``, so the preprocessor is fit on
    the clustering training split only.
    """
    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(
                    numeric_cols,
                    categorical_cols,
                    numeric_scaler=scaler,
                    clip_quantile=clip_quantile,
                    min_frequency=min_frequency,
                    block_balance=block_balance,
                ),
            )
        ]
    )


@trace_stage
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
    if labelled.size >= 1 and finite.any():
        assigned_all = labels[finite]
        shares = np.array(
            [float(np.mean(assigned_all == label)) for label in labelled], dtype="float64"
        )
        out["min_cluster_share"] = float(shares.min())
        out["max_cluster_share"] = float(shares.max())
    else:
        out["min_cluster_share"] = float("nan")
        out["max_cluster_share"] = float("nan")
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


def prepare_embeddings(
    X: pd.DataFrame,
    feature_cols: list[str],
    n_components: int = PCA_COMPONENTS,
    test_size: float = CLUSTER_TEST_SIZE,
    seed: int = SEED,
    duplicate_handling: str = "group_folds",
) -> dict[str, Any]:
    """Split chronologically first, then drop non-stationary columns and fit preprocessor+PCA.

    The holdout is never used to fit the imputer, scaler, encoder or PCA, and
    ``ArrivalDateYear`` is dropped only after reconstructing ``booking_date`` for
    the chronological split so clusters capture booking behavior rather than
    calendar year.
    """
    groups = near_duplicate_groups(X)
    dates = booking_dates_from_features(X)
    if dates is None:
        dates = arrival_dates_from_features(X)
    train_idx, test_idx = group_holdout_indices(
        groups, test_size=test_size, seed=seed, dates=dates
    )
    assert_disjoint_splits(
        groups[train_idx],
        groups[test_idx],
        label_a="clustering train",
        label_b="clustering holdout",
    )

    X_train = X.iloc[train_idx].copy()
    X_test = X.iloc[test_idx].copy()
    train_grp = groups[train_idx]
    dedup_telemetry: dict[str, Any] | None = None
    if duplicate_handling in ("deduplicate_train", "deduplicate_and_group"):
        X_train, _, train_grp, dedup_telemetry = deduplicate_train_data(
            X_train, None, train_grp, duplicate_handling=duplicate_handling
        )
        print(
            f"[dedup] mode={dedup_telemetry['mode']} "
            f"raw={dedup_telemetry['raw_row_count']} "
            f"dedup={dedup_telemetry['deduplicated_row_count']} "
            f"removed={dedup_telemetry['exact_duplicates_removed']} "
            f"conflicts={dedup_telemetry['conflicting_label_duplicates']}"
        )

    model_feature_cols = [
        col for col in feature_cols if col not in CLUSTERING_NON_STATIONARY_COLUMNS
    ]
    if not model_feature_cols:
        model_feature_cols = list(feature_cols)

    X_train_model = X_train[model_feature_cols]
    X_test_model = X_test[model_feature_cols]
    numeric_cols, categorical_cols = split_feature_types(X_train_model, model_feature_cols)
    preprocessor = make_preprocessor(numeric_cols, categorical_cols)
    max_comp = max(1, min(n_components, len(X_train_model) - 1, len(model_feature_cols)))
    # Fit preprocessor first to determine exact encoded feature width safely.
    train_matrix = np.asarray(preprocessor.fit_transform(X_train_model), dtype="float64")
    eff_components = int(
        min(n_components, max(1, train_matrix.shape[0] - 1), train_matrix.shape[1])
    )
    embedding_pipeline = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(numeric_cols, categorical_cols)),
            ("pca", PCA(n_components=eff_components, random_state=seed)),
        ]
    )
    embedding_train = np.asarray(
        embedding_pipeline.fit_transform(X_train_model), dtype="float64"
    )
    embedding_test = np.asarray(
        embedding_pipeline.transform(X_test_model), dtype="float64"
    )
    fitted_preprocessor = embedding_pipeline.named_steps["preprocessor"]
    fitted_pca = embedding_pipeline.named_steps["pca"]
    explained = {
        "pca_components": float(eff_components),
        "pca_explained_variance": float(fitted_pca.explained_variance_ratio_.sum()),
    }
    _ = max_comp  # reserved sanity check
    return {
        "train": embedding_train,
        "test": embedding_test,
        "train_idx": train_idx,
        "test_idx": test_idx,
        "explained": explained,
        "embedding_pipeline": embedding_pipeline,
        "preprocessor": fitted_preprocessor,
        "pca": fitted_pca,
        "model_feature_cols": model_feature_cols,
        "X_train": X_train,
        "X_test": X_test,
        "n_features": int(train_matrix.shape[1]),
        "dedup_telemetry": dedup_telemetry,
    }


def assign_to_clusters(
    labels_train: np.ndarray,
    embedding_train: np.ndarray,
    embedding_test: np.ndarray,
) -> np.ndarray:
    """Assign held-out rows to existing clusters by nearest train centroid.

    One rule for every family (KMeans, GaussianMixture, Agglomerative, HDBSCAN,
    DBSCAN): centroids come from the train partition only, so the test labels
    measure how well the fitted structure extends to unseen bookings.
    """
    labels_train = np.asarray(labels_train)
    keys = np.unique(labels_train[labels_train >= 0])
    if keys.size == 0:
        return np.full(embedding_test.shape[0], -1, dtype=int)
    centroids = np.vstack(
        [embedding_train[labels_train == key].mean(axis=0) for key in keys]
    )
    distances = ((embedding_test[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    return np.asarray(keys)[distances.argmin(axis=1)]


@trace_stage
def feature_dominance_audit(
    X_train: pd.DataFrame,
    labels: np.ndarray,
    preprocessor: Any,
    feature_cols: list[str],
    *,
    sample_rows: int = 4000,
    seed: int = SEED,
) -> pd.DataFrame:
    """Quantify how much each original feature drives the cluster partition.

    Three signals per feature, all computed on the **training** rows only:

    * ``mutual_info`` — mutual information between the encoded columns of that
      feature and the cluster label (summed over one-hot dummies).
    * ``binary_ari`` — adjusted Rand index between a binary dummy and the
      cluster label. Values near 1 mean the partition *is* that single flag,
      i.e. a trivial binary split rather than multi-feature structure.
    * ``single_feature_reproduction_ari`` — ARI between the full partition and a
      k-means fit on that one feature alone. Near 1 means the feature alone
      reproduces the clustering.

    The returned frame is sorted by ``mutual_info`` (descending).
    """
    labels = np.asarray(labels)
    n_rows = len(X_train)
    rng = np.random.default_rng(seed)
    if n_rows > sample_rows:
        index = np.sort(rng.choice(n_rows, sample_rows, replace=False))
    else:
        index = np.arange(n_rows)

    frame = X_train.iloc[index]
    sampled_labels = labels[index]
    columns = (
        preprocessor.named_steps["preprocessor"]
        if isinstance(preprocessor, Pipeline)
        else preprocessor
    )
    matrix = np.asarray(columns.transform(frame), dtype="float64")
    encoded_names = [str(name) for name in columns.get_feature_names_out()]

    binary_mask = np.array(
        [np.unique(matrix[:, j]).size <= 2 for j in range(matrix.shape[1])]
    )
    mi = np.asarray(
        mutual_info_classif(
            matrix, sampled_labels, discrete_features=binary_mask, random_state=seed
        ),
        dtype="float64",
    )

    # Map every encoded column back to its source column.
    def source_of(encoded: str) -> str:
        body = encoded.split("__", 1)[1] if "__" in encoded else encoded
        return body.split("_", 1)[0]

    k = int(np.unique(sampled_labels[sampled_labels >= 0]).size)
    single_feature_ari: dict[str, float] = {}
    for feature in feature_cols:
        if feature not in frame.columns or k < 2:
            continue
        raw = frame[feature].to_numpy(dtype="float64") if is_numeric_dtype(frame[feature]) else None
        if raw is None:
            continue
        if np.unique(raw[~np.isnan(raw)]).size < 2:
            continue
        candidate = np.nan_to_num(raw, nan=float(np.nanmedian(raw))).reshape(-1, 1)
        try:
            reproduced = KMeans(n_clusters=k, random_state=seed, n_init=5).fit_predict(candidate)
            single_feature_ari[feature] = float(adjusted_rand_score(sampled_labels, reproduced))
        except Exception as exc:
            # A single feature that cannot be clustered must not stop the
            # dominance analysis: record nothing for it and carry on.
            print(f"  single-feature ARI failed for {feature}: {exc}")
            continue

    records: list[dict[str, Any]] = []
    for position, encoded in enumerate(encoded_names):
        if position >= matrix.shape[1]:
            break
        original = source_of(encoded)
        value = float(mi[position]) if position < mi.size else 0.0
        binary_ari = float("nan")
        if binary_mask[position]:
            try:
                binary_ari = float(adjusted_rand_score(sampled_labels, matrix[:, position] > 0))
            except Exception:
                binary_ari = float("nan")
        records.append(
            {
                "feature": original,
                "encoded_column": encoded,
                "is_binary": bool(binary_mask[position]),
                "mutual_info": value,
                "binary_ari": binary_ari,
            }
        )

    detail = pd.DataFrame(records)
    grouped = (
        detail.groupby("feature", as_index=False)
        .agg(
            mutual_info=("mutual_info", "sum"),
            binary_ari=("binary_ari", "max"),
            n_encoded_columns=("encoded_column", "size"),
        )
        .sort_values("mutual_info", ascending=False)
        .reset_index(drop=True)
    )
    grouped["single_feature_reproduction_ari"] = grouped["feature"].map(
        lambda name: single_feature_ari.get(name, float("nan"))
    )
    total = float(grouped["mutual_info"].sum())
    grouped["mutual_info_share"] = (
        grouped["mutual_info"] / total if total > 0 else 0.0
    )
    return grouped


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


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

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
        tracker.log_params(clean_params({**SPLIT_PROTOCOL, **params}))
        tracker.log_metrics(loggable_metrics(metrics))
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


@trace_stage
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

        # Geometry is reported, not re-labelled as a second "train" score: the
        # previous version copied the same dict under a second name, which made an
        # in-sample number look like an independent measurement (audit M8).
        # Generalisation is carried by the bootstrap ARI stability above and by
        # the nearest-centroid holdout check, both of which are separate samples.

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
            "params": clean_params({"model": name, **params}),
            "metrics": metrics,
            "labels": labels,
        }
        print(
            f"  k={metrics['n_clusters']:.0f} silhouette {metrics['silhouette']:.4f} "
            f"| ARI stability {ari_mean:.3f}"
            f" | noise {metrics.get('noise_share', 0.0):.3f}"
            f" | min share {metrics.get('min_cluster_share', float('nan')):.3f}"
        )

    return results


# ---------------------------------------------------------------------------
# Optuna optimization
# ---------------------------------------------------------------------------

@trace_stage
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
            # Fit on 80% of the rows and score on the held-out 20% (audit C5).
            # The previous objective called ``fit_predict`` on the whole embedding
            # and returned the silhouette of those same labels on those same rows,
            # so every trial was rewarded for fitting its own evaluation set.
            estimator = estimator_fn(trial)
            split_rng = np.random.default_rng(seed)
            order = split_rng.permutation(len(embedding))
            cut = int(0.8 * len(embedding))
            fit_rows, score_rows = order[:cut], order[cut:]
            estimator.fit(embedding[fit_rows])
            labels = np.asarray(estimator.predict(embedding[score_rows]))
            if np.unique(labels).size < 2:
                raise ValueError("degenerate partition")
            metrics = clustering_metrics(
                embedding[score_rows], labels, seed=seed
            )
            if not np.isfinite(metrics["silhouette"]):
                raise ValueError("undefined silhouette")
            # Coverage gates: a partition that discards most rows, or leaves a
            # sliver cluster, is not a usable segmentation however good its
            # geometry looks on the rows it kept.
            if metrics.get("noise_share", 0.0) > MAX_NOISE_SHARE:
                raise ValueError("noise share exceeds the coverage gate")
            if metrics.get("min_cluster_share", 1.0) < MIN_CLUSTER_SHARE:
                raise ValueError("min cluster share below the coverage gate")
            trial.set_user_attr("heldout_silhouette", metrics["silhouette"])
            trial.set_user_attr("heldout_noise_share", metrics["noise_share"])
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
            primary_metric=TUNING_METRIC,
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

            params = clean_params(
                {
                    "model": model_name,
                    **tuning.best_params,
                    "sample_rows": float(embedding.shape[0]),
                }
            )
            tracker.log_params({**SPLIT_PROTOCOL, **params})
            tracker.log_metrics(
                loggable_metrics({**metrics, "n_trials": float(tuning.n_completed_trials)})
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
            f"  best held-out silhouette {tuning.best_score:.4f} | k="
            f"{metrics['n_clusters']:.0f} | ARI stability {ari_mean:.3f}"
            f" | noise {metrics.get('noise_share', 0.0):.3f}"
        )

    return results


# ---------------------------------------------------------------------------
# Consensus ensemble
# ---------------------------------------------------------------------------

@trace_stage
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
            "params": clean_params({"model": "ConsensusKMeans", "n_clusters": k}),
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

@trace_stage
def _cluster_stability_table(
    train_metrics: dict[str, float],
    test_metrics: dict[str, float],
    labels_train: np.ndarray,
    labels_test: np.ndarray,
) -> pd.DataFrame:
    """Train-vs-holdout metric table plus per-cluster size shares and drift."""
    rows: list[dict[str, Any]] = []
    for metric in (
        "n_clusters",
        "silhouette",
        "calinski_harabasz",
        "davies_bouldin",
        "min_cluster_share",
        "max_cluster_share",
        "noise_share",
    ):
        train_value = train_metrics.get(metric, float("nan"))
        test_value = test_metrics.get(metric, float("nan"))
        rows.append(
            {
                "metric": metric,
                "train": train_value,
                "holdout": test_value,
                "delta": test_value - train_value
                if np.isfinite(train_value) and np.isfinite(test_value)
                else float("nan"),
            }
        )

    train_labels = np.asarray(labels_train)
    test_labels = np.asarray(labels_test)
    clusters = sorted(
        set(np.unique(train_labels[train_labels >= 0]).tolist())
        | set(np.unique(test_labels[test_labels >= 0]).tolist())
    )
    train_shares = []
    test_shares = []
    for cluster in clusters:
        train_share = float(np.mean(train_labels == cluster))
        test_share = float(np.mean(test_labels == cluster))
        train_shares.append(train_share)
        test_shares.append(test_share)
        rows.append(
            {
                "metric": f"cluster_{cluster}_share",
                "train": train_share,
                "holdout": test_share,
                "delta": test_share - train_share,
            }
        )
    if train_shares and test_shares:
        # Total variation distance between the two size distributions.
        tvd = 0.5 * float(np.abs(np.asarray(train_shares) - np.asarray(test_shares)).sum())
        rows.append(
            {"metric": "size_distribution_tvd", "train": 0.0, "holdout": tvd, "delta": tvd}
        )
    return pd.DataFrame(rows)


def write_dominance_report(
    dominance: pd.DataFrame,
    model_name: str,
    report_dir: str | Path,
) -> Path:
    """Write the per-feature dominance audit for the promoted partition."""
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    target = report_dir / "clustering_feature_dominance.md"
    lines = [
        "# Clustering Feature-Dominance Audit",
        "",
        f"Promoted partition: **{model_name}**. All statistics are computed on "
        "the clustering **training** split; no supervised label is used.",
        "",
        "A feature is flagged as dominant when it alone carries a large share of "
        "the total mutual information with the cluster label, or when its binary "
        "split reproduces the partition (ARI → 1).",
        "",
        "| Feature | Mutual info | MI share | Binary ARI | Single-feature ARI | Encoded columns |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for _, row in dominance.head(15).iterrows():
        lines.append(
            f"| {row['feature']} | {row['mutual_info']:.4f} | "
            f"{row['mutual_info_share']:.3f} | "
            f"{row['binary_ari']:.3f} | "
            f"{row['single_feature_reproduction_ari']:.3f} | "
            f"{int(row['n_encoded_columns'])} |"
        )
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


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
        for column in ("MarketSegment", "DistributionChannel", "CustomerType"):
            if column in group and group[column].dropna().size > 0:
                modes = group[column].mode(dropna=True)
                if len(modes) > 0:
                    record[f"top_{column}"] = str(modes.iloc[0])
        rows.append(record)

    profiles = pd.DataFrame(rows).sort_values("bookings", ascending=False)
    profiles = profiles.head(top_n) if top_n else profiles
    return profiles.reset_index(drop=True)


def write_segment_report(
    profiles: pd.DataFrame,
    metrics: dict[str, float],
    model_name: str,
    report_dir: str | Path,
    *,
    test_metrics: dict[str, float] | None = None,
    holdout_sizes: dict[str, int] | None = None,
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
        "| Metric | Train | Holdout |",
        "| --- | ---: | ---: |",
    ]
    for key in (
        "silhouette",
        "calinski_harabasz",
        "davies_bouldin",
        "ari_stability",
        "n_clusters",
        "noise_share",
    ):
        tr_val = metrics.get(key, float("nan"))
        te_val = (test_metrics or {}).get(key, float("nan"))
        if np.isfinite(tr_val) or np.isfinite(te_val):
            tr_str = f"{tr_val:.4f}" if np.isfinite(tr_val) else "—"
            te_str = f"{te_val:.4f}" if np.isfinite(te_val) else "—"
            lines.append(f"| {key} | {tr_str} | {te_str} |")
    if holdout_sizes:
        lines += ["", "## Holdout cluster sizes", ""]
        for label, count in sorted(holdout_sizes.items(), key=lambda item: str(item[0])):
            lines.append(f"- Cluster `{label}`: {int(count):,} bookings")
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


def write_clustering_diagnostics(
    model_name: str,
    embedding_train: np.ndarray,
    labels_train: np.ndarray,
    embedding_test: np.ndarray,
    labels_test: np.ndarray,
    train_metrics: dict[str, float],
    test_metrics: dict[str, float],
    metrics_frame: pd.DataFrame,
    profiles: pd.DataFrame,
    stability: pd.DataFrame,
    report_dir: str | Path,
    figure_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Write clustering_holdout_metrics.json and diagnostic PNG plots."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report_path = Path(report_dir)
    report_path.mkdir(parents=True, exist_ok=True)
    fig_path = Path(figure_dir) if figure_dir is not None else report_path / "figures"
    fig_path.mkdir(parents=True, exist_ok=True)

    train_vals, train_cnts = np.unique(labels_train, return_counts=True)
    test_vals, test_cnts = np.unique(labels_test, return_counts=True)
    train_sizes = {str(int(k)): int(v) for k, v in zip(train_vals, train_cnts)}
    holdout_sizes = {str(int(k)): int(v) for k, v in zip(test_vals, test_cnts)}
    tvd_rows = stability[stability["metric"] == "size_distribution_tvd"]
    size_tvd = float(tvd_rows["delta"].iloc[0]) if not tvd_rows.empty else float("nan")

    def _clean(d: dict[str, Any]) -> dict[str, float | None]:
        out: dict[str, float | None] = {}
        for k, v in d.items():
            try:
                fv = float(v)
                out[k] = fv if np.isfinite(fv) else None
            except (TypeError, ValueError):
                out[k] = None
        return out

    payload: dict[str, Any] = {
        "task": "clustering",
        "selected_model": model_name,
        "split_protocol": dict(SPLIT_PROTOCOL),
        "train_metrics": _clean(train_metrics),
        "holdout_metrics": _clean(test_metrics),
        "train_cluster_sizes": train_sizes,
        "holdout_cluster_sizes": holdout_sizes,
        "size_distribution_tvd": size_tvd if np.isfinite(size_tvd) else None,
        "segment_profiles": profiles.to_dict(orient="records"),
    }
    metrics_json = report_path / "clustering_holdout_metrics.json"
    metrics_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    paths: dict[str, Path] = {"metrics_json": metrics_json}

    # Plot 1: 2D PCA scatter of train & holdout assignments
    if embedding_train.shape[1] >= 2:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True)
        sc0 = axes[0].scatter(
            embedding_train[:, 0],
            embedding_train[:, 1],
            c=labels_train,
            s=8,
            alpha=0.5,
            cmap="tab10",
        )
        tr_sil = train_metrics.get("silhouette", float("nan"))
        axes[0].set_title(f"Train Clusters ({model_name}, sil={tr_sil:.3f})")
        axes[0].set_xlabel("PC1")
        axes[0].set_ylabel("PC2")
        axes[0].grid(alpha=0.25)
        axes[1].scatter(
            embedding_test[:, 0],
            embedding_test[:, 1],
            c=labels_test,
            s=10,
            alpha=0.6,
            cmap="tab10",
        )
        axes[1].set_title(
            f"Holdout Nearest-Centroid (sil={test_metrics.get('silhouette', float('nan')):.3f})"
        )
        axes[1].set_xlabel("PC1")
        axes[1].grid(alpha=0.25)
        fig.colorbar(sc0, ax=axes.ravel().tolist(), shrink=0.85, label="Cluster")
        fig.tight_layout()
        pca_png = fig_path / "clustering_pca_scatter.png"
        fig.savefig(pca_png, dpi=150)
        plt.close(fig)
        paths["pca_scatter_png"] = pca_png

    # Plot 2: Train vs holdout cluster shares
    all_keys = sorted(set(train_sizes) | set(holdout_sizes), key=lambda k: int(k))
    tr_total = max(1, sum(train_sizes.values()))
    te_total = max(1, sum(holdout_sizes.values()))
    tr_shares = [train_sizes.get(k, 0) / tr_total for k in all_keys]
    te_shares = [holdout_sizes.get(k, 0) / te_total for k in all_keys]
    x = np.arange(len(all_keys))
    width = 0.36
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.bar(x - width / 2, tr_shares, width, label="Train")
    ax.bar(x + width / 2, te_shares, width, label="Holdout")
    ax.set_xticks(x, labels=[f"C{k}" for k in all_keys])
    ax.set_ylabel("Share of Bookings")
    ax.set_title(f"Cluster Size Distribution — {model_name}")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    size_png = fig_path / "clustering_size_distribution.png"
    fig.savefig(size_png, dpi=150)
    plt.close(fig)
    paths["size_distribution_png"] = size_png

    # Plot 3: Model comparison (silhouette + Davies-Bouldin)
    if not metrics_frame.empty and "silhouette" in metrics_frame.columns:
        comp = metrics_frame.dropna(subset=["silhouette"]).copy()
        if not comp.empty:
            fig, axes = plt.subplots(1, 2, figsize=(11, max(4.0, 0.35 * len(comp))))
            comp_sil = comp.sort_values("silhouette", ascending=True)
            axes[0].barh(comp_sil.index.astype(str), comp_sil["silhouette"])
            axes[0].set_title("Silhouette Score (higher is better)")
            axes[0].grid(axis="x", alpha=0.3)
            if "davies_bouldin" in comp.columns:
                comp_db = comp.dropna(subset=["davies_bouldin"]).sort_values(
                    "davies_bouldin", ascending=False
                )
                axes[1].barh(comp_db.index.astype(str), comp_db["davies_bouldin"])
                axes[1].set_title("Davies-Bouldin Index (lower is better)")
                axes[1].grid(axis="x", alpha=0.3)
            fig.tight_layout()
            cmp_png = fig_path / "clustering_model_comparison.png"
            fig.savefig(cmp_png, dpi=150)
            plt.close(fig)
            paths["model_comparison_png"] = cmp_png

    return paths


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def run_clustering_pipeline(
    data_path: str | Path = str(default_data_path()),
    mlflow_uri: str = DEFAULT_TRACKING_URI,
    artifact_root: str = str(DEFAULT_ARTIFACT_DIR),
    output_dir: str = str(default_output_dir()),
    report_dir: str = str(default_report_dir()),
    figure_dir: str | Path | None = None,
    n_trials: int = 20,
    timeout_sec: int = 900,
    seed: int = SEED,
    n_rows: int = ANALYSIS_SAMPLE,
    pca_components: int = PCA_COMPONENTS,
    baseline_candidates_override: list[
        tuple[str, dict[str, Any], Callable[..., Any]]
    ] | None = None,
    run_consensus: bool = True,
    duplicate_handling: str = "group_folds",
) -> dict[str, Any]:
    """Run the complete clustering pipeline and write the tracked reports.

    Stages: sample -> chronological split & train-only dedup -> PCA embedding
    (ArrivalDateYear dropped post-split) -> baseline -> tuned -> consensus ->
    holdout check -> diagnostics. No labels are used at any stage.
    """
    set_global_seed(seed)
    print("=" * 70)
    print("CLUSTERING PIPELINE — booking segments")
    X, frame, feature_cols = load_and_prepare_data(data_path, n_rows=n_rows, seed=seed)
    print(f"[data] analysis rows={len(X)} (of {len(frame)}) features={len(feature_cols)}")
    prepared = prepare_embeddings(
        X,
        feature_cols,
        pca_components,
        seed=seed,
        duplicate_handling=duplicate_handling,
    )
    embedding = prepared["train"]
    embedding_test = prepared["test"]
    model_feature_cols = prepared["model_feature_cols"]
    record_split_protocol(
        len(X),
        int(embedding.shape[0]),
        int(embedding_test.shape[0]),
        prepared.get("X_train"),
        prepared.get("X_test"),
    )
    explained = prepared["explained"]
    print(
        f"[embed] model_features={len(model_feature_cols)} "
        f"PCA components={explained['pca_components']:.0f} "
        f"explained variance={explained['pca_explained_variance']:.3f} | "
        f"train={embedding.shape[0]} holdout={embedding_test.shape[0]}"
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
        raw_output_dir=output_dir,
        report_dir=report_dir,
    )
    summary_path = write_summary_csv("clustering", promoted, report_dir)

    candidates = {**baseline_results, **tuned_results, **consensus_results}
    promotable = promoted[promoted["model_name"].isin(candidates)]
    if promotable.empty:
        raise RuntimeError("No promoted clustering run matched an evaluated candidate")
    best_name = str(promotable.iloc[0]["model_name"])
    best = candidates[best_name]

    metrics_frame = pd.DataFrame(
        {name: info["metrics"] for name, info in candidates.items()}
    ).T
    metrics_frame["composite"] = composite_scores(metrics_frame)

    profiles = segment_profiles(prepared["X_train"], best["labels"], model_feature_cols)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    Path(report_dir).mkdir(parents=True, exist_ok=True)
    profiles_out_path = Path(output_dir) / "clustering_segment_profiles.csv"
    profiles.to_csv(profiles_out_path, index=False)
    shutil.copy2(profiles_out_path, Path(report_dir) / "clustering_segment_profiles.csv")
    metrics_frame.to_csv(Path(output_dir) / "clustering_composite_scores.csv")

    labels_test = assign_to_clusters(best["labels"], embedding, embedding_test)
    train_metrics = clustering_metrics(embedding, best["labels"], seed=seed)
    test_metrics = clustering_metrics(embedding_test, labels_test, seed=seed)
    stability = _cluster_stability_table(
        train_metrics, test_metrics, best["labels"], labels_test
    )
    stability_path = Path(output_dir) / "clustering_cluster_stability.csv"
    stability.to_csv(stability_path, index=False)
    shutil.copy2(stability_path, Path(report_dir) / "clustering_cluster_stability.csv")

    test_vals, test_cnts = np.unique(labels_test, return_counts=True)
    holdout_sizes = {str(int(k)): int(v) for k, v in zip(test_vals, test_cnts)}
    segments_path = write_segment_report(
        profiles,
        best["metrics"],
        best_name,
        report_dir,
        test_metrics=test_metrics,
        holdout_sizes=holdout_sizes,
    )
    diag_paths = write_clustering_diagnostics(
        best_name,
        embedding,
        best["labels"],
        embedding_test,
        labels_test,
        train_metrics,
        test_metrics,
        metrics_frame,
        profiles,
        stability,
        report_dir,
        figure_dir=figure_dir,
    )
    print(
        f"[stability] train silhouette {train_metrics['silhouette']:.4f} | "
        f"holdout silhouette {test_metrics['silhouette']:.4f}"
    )

    dominance = feature_dominance_audit(
        prepared["X_train"],
        best["labels"],
        prepared["preprocessor"],
        model_feature_cols,
        seed=seed,
    )
    dominance_path = Path(output_dir) / "clustering_feature_dominance.csv"
    dominance.to_csv(dominance_path, index=False)
    max_binary_ari = float(dominance["binary_ari"].max())
    if not np.isnan(max_binary_ari) and max_binary_ari >= 0.9:
        raise RuntimeError(
            f"Feature-dominance gate failed: max binary ARI {max_binary_ari:.3f} indicates "
            f"a binary split that disguises classification. Feature: "
            f"{dominance.loc[dominance['binary_ari'].idxmax(), 'feature']}."
        )
    dominance_md = write_dominance_report(dominance, best_name, report_dir)
    print(
        f"[dominance] top feature: {dominance.iloc[0]['feature']} "
        f"(share {dominance.iloc[0]['mutual_info_share']:.3f})"
    )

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
        "cluster_stability": stability,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "feature_dominance": dominance,
        "paths": {
            "raw_csv": str(csv_path),
            "leaderboard": str(md_path),
            "summary_csv": str(summary_path),
            "segments": str(segments_path),
            "cluster_stability": str(stability_path),
            "feature_dominance": str(dominance_path),
            "dominance_report": str(dominance_md),
            **{k: str(v) for k, v in diag_paths.items()},
        },
    }
