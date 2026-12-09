"""Clustering track: unsupervised booking segments under the leakage-free contract.

Run from the repository root:

    python experiments/clustering/run_clustering.py

No labels are used at any point: ``IsCanceled``, ``ReservationStatus``,
``ReservationStatusDate`` and ``ADR`` (the regression target) are excluded from
the feature matrix. ``ADR`` and ``IsCanceled`` are joined back only *after*
clustering for post-hoc profiling and are marked as such.

Selection uses training-split internal metrics plus a stability constraint:
a partition must cover the data (noise <= 20%, smallest cluster >= 5% of
assigned rows) and reproduce itself across seeds/bootstrap resamples
(ARI >= 0.55) before silhouette ranks it.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline

import contract as C

SEED = C.SEED
RESULTS = HERE / "results"
ARTIFACTS = HERE / "artifacts"
COMMAND = "python experiments/clustering/run_clustering.py"

ANALYSIS_ROWS = 6000
PCA_COMPONENTS = 10
SILHOUETTE_SAMPLE = 4000
N_BOOTSTRAP = 3
N_SEEDS = 3
MIN_ARI = 0.55
MAX_NOISE = 0.20
MIN_SHARE = 0.05


# ---------------------------------------------------------------------------
# Candidate definitions
# ---------------------------------------------------------------------------

def candidates() -> list[tuple[str, str, dict]]:
    """(display name, family, params) for every benchmarked partition."""
    out: list[tuple[str, str, dict]] = []
    for k in (3, 4, 5, 6, 8):
        out.append((f"KMeans_k{k}", "kmeans", {"n_clusters": k}))
    for k in (3, 4, 5, 6):
        out.append((f"GMM_k{k}_full", "gmm", {"n_components": k, "covariance_type": "full"}))
        out.append((f"GMM_k{k}_diag", "gmm", {"n_components": k, "covariance_type": "diag"}))
    for k in (3, 4, 5, 6):
        out.append((f"Agglomerative_ward_k{k}", "agg", {"n_clusters": k}))
    for eps in (0.5, 0.8, 1.2, 1.6):
        out.append((f"DBSCAN_eps{eps}", "dbscan", {"eps": eps, "min_samples": 25}))
    for size in (100, 200, 400):
        out.append((f"HDBSCAN_mcs{size}", "hdbscan", {"min_cluster_size": size}))
    return out


def fit_labels(family: str, params: dict, points: np.ndarray, seed: int = SEED) -> np.ndarray:
    if family == "kmeans":
        return KMeans(random_state=seed, n_init=10, **params).fit_predict(points)
    if family == "gmm":
        return GaussianMixture(random_state=seed, **params).fit_predict(points)
    if family == "agg":
        return AgglomerativeClustering(**params).fit_predict(points)
    if family == "dbscan":
        return DBSCAN(**params).fit_predict(points)
    if family == "hdbscan":
        return HDBSCAN(**params).fit_predict(points)
    raise ValueError(family)


def project(points: np.ndarray, labels: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Assign *target* rows to the nearest centroid of *labels*."""
    keys = np.unique(labels[labels >= 0])
    if keys.size == 0:
        return np.full(len(target), -1)
    centroids = np.vstack([points[labels == key].mean(axis=0) for key in keys])
    distances = ((target[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    return keys[distances.argmin(axis=1)]


def stability(family: str, params: dict, points: np.ndarray, base_labels: np.ndarray) -> tuple[float, float]:
    """Mean/std ARI across seed changes and bootstrap refits (centroid-projected)."""
    scores: list[float] = []
    for offset in range(1, N_SEEDS + 1):
        labels = fit_labels(family, params, points, seed=SEED + offset)
        scores.append(adjusted_rand_score(base_labels, labels))
    rng = np.random.default_rng(SEED)
    for _ in range(N_BOOTSTRAP):
        index = rng.integers(0, len(points), len(points))
        labels = fit_labels(family, params, points[index], seed=SEED)
        projected = project(points[index], labels, points)
        scores.append(adjusted_rand_score(base_labels, projected))
    return float(np.mean(scores)), float(np.std(scores))


def is_eligible(metrics: dict) -> bool:
    return (
        metrics["n_clusters"] >= 2
        and np.isfinite(metrics["silhouette"])
        and metrics["noise_share"] <= MAX_NOISE
        and metrics["min_cluster_share"] >= MIN_SHARE
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    data = C.prepare("clustering")
    X_full, dates_full = data["X"], data["dates"]
    feature_cols = data["feature_cols"]
    groups_full = C.group_ids(X_full)

    # Sample whole duplicate groups (in a seeded random order) until the row
    # budget is reached, so one booking cannot appear twice with different
    # sampling outcomes and the sample size is a row count, not a group count.
    unique_groups = np.unique(groups_full)
    sizes_by_group = pd.Series(groups_full).value_counts()
    chosen: list[int] = []
    total = 0
    for group in rng.permutation(unique_groups):
        chosen.append(int(group))
        total += int(sizes_by_group.loc[group])
        if total >= ANALYSIS_ROWS:
            break
    keep_groups = set(chosen)
    sample_mask = np.array([g in keep_groups for g in groups_full])
    X = X_full.loc[sample_mask].reset_index(drop=True)
    dates = dates_full.loc[sample_mask].reset_index(drop=True)

    print(f"[data] full rows={len(X_full)} sampled rows={len(X)} features={len(feature_cols)}")
    print(f"[features] {feature_cols}")

    groups = C.group_ids(X)
    train_idx, test_idx = C.chronological_split(dates, groups)
    X_train, X_test = X.iloc[train_idx].reset_index(drop=True), X.iloc[test_idx].reset_index(drop=True)
    print(
        f"[split] train={len(X_train)} ({dates.iloc[train_idx].min().date()} -> "
        f"{dates.iloc[train_idx].max().date()}) holdout={len(X_test)} "
        f"({dates.iloc[test_idx].min().date()} -> {dates.iloc[test_idx].max().date()})"
    )

    numeric, categorical = C.split_feature_types(X_train, feature_cols)
    preprocessor = Pipeline(
        steps=[
            (
                "columns",
                C.build_preprocessor(
                    numeric, categorical, min_frequency=0.01, numeric_scaler="quantile"
                ),
            ),
            ("balance", C.BlockVarianceBalancer(n_numeric=len(numeric))),
        ]
    )
    train_matrix = np.asarray(preprocessor.fit_transform(X_train), dtype="float64")
    test_matrix = np.asarray(preprocessor.transform(X_test), dtype="float64")
    n_components = int(min(PCA_COMPONENTS, train_matrix.shape[0] - 1, train_matrix.shape[1]))
    pca = PCA(n_components=n_components, random_state=SEED)
    embedding = np.asarray(pca.fit_transform(train_matrix), dtype="float64")
    embedding_test = np.asarray(pca.transform(test_matrix), dtype="float64")
    explained = float(pca.explained_variance_ratio_.sum())
    print(f"[embed] one-hot width={train_matrix.shape[1]} PCA={n_components} explained={explained:.3f}")

    # ---- Stage 1: fit every candidate on the training split ----
    rows = []
    labels_by_name: dict[str, np.ndarray] = {}
    for name, family, params in candidates():
        started = time.time()
        try:
            labels = fit_labels(family, params, embedding)
        except Exception as exc:
            print(f"[skip] {name}: {exc!r}")
            continue
        metrics = C.clustering_metrics(embedding, labels)
        elapsed = time.time() - started
        labels_by_name[name] = labels
        rows.append(
            {
                "candidate": name,
                "family": family,
                **params,
                **metrics,
                "eligible": is_eligible(metrics),
                "fit_sec": elapsed,
            }
        )
    stage1 = pd.DataFrame(rows)
    print(f"[stage1] {len(stage1)} candidates, {int(stage1['eligible'].sum())} eligible")

    # ---- Stage 2: stability for the best eligible candidates ----
    if stage1["eligible"].any():
        shortlist = stage1[stage1["eligible"]].sort_values("silhouette", ascending=False).head(8)
    else:
        shortlist = stage1.sort_values("silhouette", ascending=False).head(8)
    definitions = {name: (family, params) for name, family, params in candidates()}
    stability_rows = []
    for _, row in shortlist.iterrows():
        name = str(row["candidate"])
        family, params = definitions[name]
        mean, std = stability(family, params, embedding, labels_by_name[name])
        stability_rows.append({"candidate": name, "ari_stability": mean, "ari_stability_std": std})
        print(f"[stability] {name:<28} ARI {mean:.3f} +/- {std:.3f}")
    stability_frame = pd.DataFrame(stability_rows)

    stage1 = stage1.merge(stability_frame, on="candidate", how="left")
    stage1["stable"] = stage1["ari_stability"].fillna(0.0) >= MIN_ARI
    stage1["selectable"] = stage1["eligible"] & stage1["stable"]
    stage1.to_csv(RESULTS / "candidate_metrics.csv", index=False)
    stability_frame.to_csv(RESULTS / "stability.csv", index=False)

    pool = stage1[stage1["selectable"]]
    if pool.empty:
        pool = stage1[stage1["eligible"]]
        print("[select] no candidate met the stability bar; ranking by silhouette among eligible")
    ranked = pool.sort_values(["silhouette", "ari_stability"], ascending=False)
    if ranked.empty:
        raise RuntimeError("no eligible clustering candidate")
    best_name = str(ranked.iloc[0]["candidate"])
    best_row = ranked.iloc[0]
    print(f"[select] {best_name} silhouette={best_row['silhouette']:.3f} stability={best_row['ari_stability']}")

    family, params = definitions[best_name]
    base_labels = labels_by_name[best_name]

    # ---- Stage 3: refit on the full training split, assign the holdout ----
    final_labels = fit_labels(family, params, embedding)
    holdout_labels = project(embedding, final_labels, embedding_test)

    train_metrics = C.clustering_metrics(embedding, final_labels)
    holdout_metrics = C.clustering_metrics(embedding_test, holdout_labels)

    # ---- Profiling ----
    profile = pd.DataFrame({"cluster": final_labels, "row": np.arange(len(final_labels))})
    frame_train = data["frame"].loc[sample_mask].iloc[train_idx].reset_index(drop=True)
    profile["ADR_post_hoc"] = frame_train["ADR"].to_numpy(dtype="float64")
    profile["cancel_post_hoc"] = frame_train["IsCanceled"].to_numpy(dtype="float64")
    profile["LeadTime"] = X_train["LeadTime"].to_numpy(dtype="float64")
    profile["StaysInWeekNights"] = X_train["StaysInWeekNights"].to_numpy(dtype="float64")
    profile["StaysInWeekendNights"] = X_train["StaysInWeekendNights"].to_numpy(dtype="float64")
    profile["TotalOfSpecialRequests"] = X_train["TotalOfSpecialRequests"].to_numpy(dtype="float64")
    profile["Adults"] = X_train["Adults"].to_numpy(dtype="float64")
    profile["PreviousCancellations"] = X_train["PreviousCancellations"].to_numpy(dtype="float64")
    profile["MarketSegment"] = X_train["MarketSegment"].to_numpy()
    profile["DepositType"] = X_train["DepositType"].to_numpy()
    profile["CustomerType"] = X_train["CustomerType"].to_numpy()

    rows = []
    for cluster, group in profile.groupby("cluster"):
        rows.append(
            {
                "cluster": int(cluster),
                "bookings": int(len(group)),
                "share": float(len(group) / len(profile)),
                "mean_lead_time": float(group["LeadTime"].mean()),
                "mean_week_nights": float(group["StaysInWeekNights"].mean()),
                "mean_weekend_nights": float(group["StaysInWeekendNights"].mean()),
                "mean_special_requests": float(group["TotalOfSpecialRequests"].mean()),
                "mean_adults": float(group["Adults"].mean()),
                "mean_prev_cancellations": float(group["PreviousCancellations"].mean()),
                "top_market_segment": str(group["MarketSegment"].mode().iloc[0]),
                "top_deposit_type": str(group["DepositType"].mode().iloc[0]),
                "top_customer_type": str(group["CustomerType"].mode().iloc[0]),
                "post_hoc_mean_adr": float(group["ADR_post_hoc"].mean()),
                "post_hoc_cancel_rate": float(group["cancel_post_hoc"].mean()),
            }
        )
    profiles = pd.DataFrame(rows).sort_values("bookings", ascending=False).reset_index(drop=True)
    profiles.to_csv(RESULTS / "cluster_profiles.csv", index=False)

    assignments = pd.DataFrame(
        {
            "split": ["train"] * len(final_labels) + ["holdout"] * len(holdout_labels),
            "sample_row": list(np.flatnonzero(sample_mask)[train_idx]) + list(np.flatnonzero(sample_mask)[test_idx]),
            "cluster": list(final_labels) + list(holdout_labels),
        }
    )
    assignments.to_csv(RESULTS / "cluster_assignments.csv", index=False)

    # ---- Feature dominance audit (no labels involved) ----
    dominance = []
    for position, column in enumerate(feature_cols):
        values = X_train[column]
        if pd.api.types.is_numeric_dtype(values):
            filled = values.astype("Float64").to_numpy(dtype="float64", na_value=np.nan)
            if np.nanstd(filled) == 0 or np.isnan(np.nanstd(filled)):
                dominance.append({"feature": column, "type": "numeric", "spread": 0.0})
                continue
            per_cluster = [filled[final_labels == c].mean() for c in np.unique(final_labels)]
            dominance.append(
                {
                    "feature": column,
                    "type": "numeric",
                    "spread": float(np.nanmax(per_cluster) - np.nanmin(per_cluster)),
                    "overall_mean": float(np.nanmean(filled)),
                }
            )
        else:
            shares = []
            for cluster in np.unique(final_labels):
                subset = values[final_labels == cluster].dropna()
                if subset.empty:
                    continue
                shares.append(float(subset.value_counts(normalize=True).iloc[0]))
            dominance.append(
                {
                    "feature": column,
                    "type": "categorical",
                    "spread": float(np.max(shares) - np.min(shares)) if shares else 0.0,
                }
            )
    dominance_frame = pd.DataFrame(dominance).sort_values("spread", ascending=False)
    dominance_frame.to_csv(RESULTS / "feature_dominance.csv", index=False)

    joblib.dump(
        {
            "preprocessor": preprocessor,
            "pca": pca,
            "family": family,
            "params": params,
            "centroid_labels": np.unique(final_labels[final_labels >= 0]),
            "seed": SEED,
        },
        ARTIFACTS / "cluster_pipeline.joblib",
    )

    payload = {
        "task": "clustering",
        "seed": SEED,
        "n_full_rows": int(len(X_full)),
        "n_sampled_rows": int(len(X)),
        "n_train": int(len(X_train)),
        "n_holdout": int(len(X_test)),
        "features_used": feature_cols,
        "excluded": sorted(C.LEAKAGE["clustering"]),
        "pca_components": n_components,
        "pca_explained_variance": explained,
        "selected": best_name,
        "selected_params": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in params.items()},
        "train_metrics": train_metrics,
        "holdout_metrics": holdout_metrics,
        "candidates": stage1.to_dict(orient="records"),
        "profiles": profiles.to_dict(orient="records"),
        "constraints": {"min_ari": MIN_ARI, "max_noise": MAX_NOISE, "min_share": MIN_SHARE},
    }
    C.save_json(RESULTS / "summary.json", payload)

    def table(frame: pd.DataFrame, columns: list[str]) -> str:
        header = "| " + " | ".join(columns) + " |"
        rule = "| " + " | ".join("---" for _ in columns) + " |"
        body = []
        for _, row in frame.iterrows():
            cells = []
            for column in columns:
                value = row[column]
                if isinstance(value, (float, np.floating)):
                    cells.append(f"{value:.4f}")
                else:
                    cells.append(str(value))
            body.append("| " + " | ".join(cells) + " |")
        return "\n".join([header, rule, *body])

    display = stage1[
        ["candidate", "n_clusters", "silhouette", "davies_bouldin", "calinski_harabasz",
         "noise_share", "min_cluster_share", "ari_stability", "eligible", "selectable"]
    ].sort_values("silhouette", ascending=False)
    display["n_clusters"] = display["n_clusters"].astype(int)
    display.columns = [
        "Candidate", "k", "Silhouette", "Davies-Bouldin", "Calinski-Harabasz",
        "Noise share", "Min cluster share", "ARI stability", "Eligible", "Selectable",
    ]

    lines = [
        "# Clustering track — booking segments",
        "",
        "Strictly unsupervised: no target labels enter the feature matrix. `ADR`, `IsCanceled`,",
        "`ReservationStatus`, `ReservationStatusDate`, `BookingChanges`, `DaysInWaitingList` and",
        "`AssignedRoomType` are excluded. `ADR` and the cancellation rate appear only as",
        "`post_hoc_*` columns in the profile table.",
        "",
        "## Protocol actually used",
        "",
        f"- Sampled {len(X):,} of {len(X_full):,} rows by whole duplicate groups (seed {SEED}).",
        f"- Train {len(X_train):,} ({dates.iloc[train_idx].min().date()} → {dates.iloc[train_idx].max().date()}), "
        f"holdout {len(X_test):,} ({dates.iloc[test_idx].min().date()} → {dates.iloc[test_idx].max().date()}).",
        f"- Preprocessing fit on train only: median/mode imputation, quantile scaling, one-hot with",
        f"  rare levels (<1%) folded, then PCA to {n_components} components "
        f"({explained:.1%} of variance).",
        f"- Selection: eligible = k ≥ 2, noise ≤ {MAX_NOISE:.0%}, smallest cluster ≥ {MIN_SHARE:.0%}; "
        f"then ARI stability ≥ {MIN_ARI} across {N_SEEDS} seeds + {N_BOOTSTRAP} bootstrap refits; "
        f"silhouette ranks the survivors.",
        "",
        "## Candidate benchmark",
        "",
        table(display, list(display.columns)),
        "",
        "## Selected partition",
        "",
        f"**{best_name}** — train silhouette **{train_metrics['silhouette']:.4f}**, "
        f"DB **{train_metrics['davies_bouldin']:.4f}**, CH **{train_metrics['calinski_harabasz']:.1f}**, "
        f"noise {train_metrics['noise_share']:.1%}, stability "
        f"{best_row['ari_stability'] if pd.notna(best_row['ari_stability']) else float('nan'):.3f}.",
        "",
        f"Holdout generalisation (rows assigned to the nearest training centroid): silhouette "
        f"**{holdout_metrics['silhouette']:.4f}**, DB {holdout_metrics['davies_bouldin']:.4f}, "
        f"noise {holdout_metrics['noise_share']:.1%}.",
        "",
        "## Cluster profiles",
        "",
        "`post_hoc_*` columns are outcomes that were **not** used to fit the partition; they are",
        "reported to interpret the segments.",
        "",
        table(
            profiles,
            [
                "cluster", "bookings", "share", "mean_lead_time", "mean_week_nights",
                "mean_special_requests", "mean_prev_cancellations", "top_market_segment",
                "top_deposit_type", "post_hoc_mean_adr", "post_hoc_cancel_rate",
            ],
        ),
        "",
        "## Feature dominance",
        "",
        "How far each raw feature's cluster-level behaviour moves across clusters (numeric: range of",
        "cluster means; categorical: range of modal-level share). A partition driven by one flag",
        "would concentrate at the top of this table.",
        "",
        table(dominance_frame.head(10), ["feature", "type", "spread"]),
        "",
        "## Caveats",
        "",
        "- Clusters are booking profiles, not customer segments: H2 has no customer identifier.",
        "- The analysis sample is 6,000 rows (7.6% of H2) by design; quadratic methods such as",
        "  Agglomerative and HDBSCAN are not practical at 79k rows in this runtime.",
        "- Silhouette is computed on the PCA embedding, so it measures separation in the retained",
        "  subspace, not the full one-hot space.",
        "- DBSCAN/HDBSCAN are reported but rarely eligible: at this density their noise share exceeds",
        "  the 20% coverage bar, which is exactly the failure mode the audit flagged.",
        "",
        f"Reproduce: `{COMMAND}`",
        "",
    ]
    (HERE / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    C.write_run_log(
        HERE / "run_log.txt",
        command=COMMAND,
        seed=SEED,
        versions=C.environment_versions(["sklearn", "joblib"]),
        extra={
            "analysis_rows": ANALYSIS_ROWS,
            "pca_components": n_components,
            "selected": best_name,
        },
    )
    print(f"[done] wrote {RESULTS} and {HERE / 'summary.md'}")


if __name__ == "__main__":
    main()
