"""Reusable Optuna tuning wrapper with nested MLflow logging.

Supports supervised (classification, regression) and unsupervised (clustering)
objectives through a common :class:`OptunaTuner` class and a typed
:class:`TuningResult` return value.

Design highlights:

* Deterministic ``TPESampler(seed=seed)`` and resumable studies via SQLite
  storage (``load_if_exists=True``).
* Every trial is logged as a nested MLflow child run (``is_trial=True``).
* Invalid clustering configs (fewer than 2 clusters, or all-noise/-1 labels)
  are **penalized** rather than crashing the study.
* Out-of-fold / composite-metric injection is supported through
  ``objective_fn(trial, X, y)`` for classification threshold tuning and
  clustering stability optimization.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from hotel_booking.experiment.config import ExperimentStage, TaskType
from hotel_booking.experiment.tracker import ExperimentTracker

# ---------------------------------------------------------------------------
# Tuning result
# ---------------------------------------------------------------------------


@dataclass
class TuningResult:
    """Typed result of a completed :class:`OptunaTuner` study."""

    best_params: dict[str, Any]
    best_score: float
    study_name: str
    n_completed_trials: int = 0
    n_pruned_trials: int = 0
    direction: str = ""
    model_family: str = ""
    model_name: str = ""
    task: str = ""
    stage: str = ""
    params_json: str = ""
    primary_metric: str = ""
    secondary_metrics: dict[str, float] = field(default_factory=dict)
    train_time_sec: float = 0.0
    inference_time_sec: float = 0.0
    is_trial: bool = False

    @property
    def best_trial_info(self) -> dict[str, Any]:
        return {
            "best_params": self.best_params,
            "best_score": self.best_score,
            "n_completed_trials": self.n_completed_trials,
            "n_pruned_trials": self.n_pruned_trials,
            "study_name": self.study_name,
        }


# ---------------------------------------------------------------------------
# OptunaTuner
# ---------------------------------------------------------------------------


class OptunaTuner:
    """Reusable Optuna study runner with nested MLflow logging.

    Parameters
    ----------
    task : TaskType | str
        One of ``classification``, ``regression``, ``clustering``.
    model_family : str
        Coarse family label logged to MLflow (e.g. ``gbdt``, ``linear``,
        ``density``).
    model_name : str
        Concrete estimator name logged to MLflow (e.g. ``XGBClassifier``).
    estimator_fn : Callable[[Any], Any]
        ``trial`` → estimator instance. For clustering this should return a
        fitted clusterer or raise a handled error for degenerate configs.
    direction : str
        ``minimize`` or ``maximize`` — controls the study objective.
    n_trials : int
        Maximum number of trials to run.
    timeout_sec : int | None
        Optional wall-clock timeout.
    seed : int
        Determinism seed (passed to ``TPESampler``).
    tracker : ExperimentTracker
        Parent run tracker opened with ``stage="optimized"``.
    storage_uri : str
        SQLite URI for resumable studies (default ``artifacts/optuna_studies.db``).
    pruner : pruner instance or None
        Default ``MedianPruner`` if None.
    objective_fn : Callable[[Any, Any, Any], float] or None
        Optional custom objective ``(trial, X, y)`` — when provided it is called
        instead of the built-in estimator objective and can implement
        out-of-fold threshold tuning (classification) or composite stability
        metrics (clustering).
    """

    def __init__(
        self,
        task: TaskType | str,
        model_family: str,
        model_name: str,
        estimator_fn: Callable[[Any], Any],
        direction: str = "minimize",
        n_trials: int = 10,
        timeout_sec: int | None = None,
        seed: int = 42,
        tracker: ExperimentTracker | None = None,
        storage_uri: str | None = None,
        pruner: Any = None,
        objective_fn: Callable[[Any, Any, Any], float] | None = None,
        primary_metric: str = "",
        secondary_metrics: dict[str, float] | None = None,
        scoring: str | None = None,
    ) -> None:
        self.task = TaskType(task).value
        self.model_family = model_family
        self.model_name = model_name
        self.estimator_fn = estimator_fn
        self.direction = direction
        self.n_trials = n_trials
        self.timeout_sec = timeout_sec
        self.seed = seed
        self.tracker = tracker
        self.storage_uri = storage_uri or "sqlite:///artifacts/optuna_studies.db"
        self.pruner = pruner
        self.objective_fn = objective_fn
        self.primary_metric = primary_metric
        self.secondary_metrics = secondary_metrics or {}
        # Only used by the built-in supervised objective (no objective_fn).
        self.scoring = scoring

        self._study = None
        self._result: TuningResult | None = None

    # ------------------------------------------------------------------
    # Public run
    # ------------------------------------------------------------------

    def run(
        self,
        X,
        y,
        fit_params: dict[str, Any] | None = None,
    ) -> TuningResult:
        """Execute the Optuna study and return a :class:`TuningResult`.

        *X* and *y* are task-dependent:

        * **classification / regression**: standard feature matrix and target.
        * **clustering**: feature matrix; *y* is ignored (labels must never be
          used for clustering tuning per the leakage audit).
        """
        import optuna

        study_name = f"hotel_booking_{self.task}_{self.model_name}_{int(time.time())}"
        direction = self.direction

        # Default pruner
        if self.pruner is None:
            from optuna.pruners import MedianPruner

            self.pruner = MedianPruner()

        # Ensure SQLite parent directory exists (e.g., when running outside repo root).
        if self.storage_uri and self.storage_uri.startswith("sqlite:///"):
            raw_db = self.storage_uri.removeprefix("sqlite:///").split("?", 1)[0]
            if raw_db and raw_db != ":memory:":
                Path(raw_db).parent.mkdir(parents=True, exist_ok=True)

        study = optuna.create_study(
            study_name=study_name,
            direction=direction,
            sampler=optuna.samplers.TPESampler(seed=self.seed),
            pruner=self.pruner,
            storage=self.storage_uri,
            load_if_exists=True,
        )

        self._study = study

        # Parent MLflow run is already open in ``self.tracker``.
        # Trials are logged as nested child runs.
        fit_params = fit_params or {}

        study.optimize(
            lambda trial: self._objective(trial, X, y, fit_params),
            n_trials=self.n_trials,
            timeout=self.timeout_sec,
            catch=(Exception,),
        )

        completed = int(sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE))
        pruned = int(sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED))

        # Gracefully handle the case where no trials completed successfully
        # (e.g., all clustering trials were degenerate). Return empty best_params
        # and a sentinel best_score rather than crashing.
        try:
            best_params = dict(study.best_params) if study.best_params else {}
            best_score = float(study.best_value) if study.best_value is not None else 0.0
        except ValueError:
            # No best trial found (e.g., all trials failed/degenerate)
            best_params = {}
            best_score = 0.0

        params_json = json.dumps(best_params, default=str)

        self._result = TuningResult(
            best_params=best_params,
            best_score=best_score,
            study_name=study_name,
            n_completed_trials=completed,
            n_pruned_trials=pruned,
            direction=self.direction,
            model_family=self.model_family,
            model_name=self.model_name,
            task=self.task,
            stage=ExperimentStage.OPTIMIZED.value,
            params_json=params_json,
            primary_metric=self.primary_metric,
            secondary_metrics=self.secondary_metrics,
            is_trial=False,
        )

        return self._result

    # ------------------------------------------------------------------
    # Internal objective
    # ------------------------------------------------------------------

    def _objective(self, trial, X, y, fit_params: dict[str, Any]) -> float:
        """Single Optuna trial objective with nested MLflow logging."""
        # Child run for this trial
        child = None
        if self.tracker is not None:
            try:
                child = self.tracker.start_child_run(is_trial=True)
            except Exception:
                pass

        t0 = time.time()
        try:
            # Custom objective injection (classification thresholds, clustering composites)
            if self.objective_fn is not None:
                score = self.objective_fn(trial, X, y)
            else:
                estimator = self.estimator_fn(trial)
                if estimator is None:
                    raise ValueError("Estimator factory returned None")

                if self.task in (TaskType.CLASSIFICATION.value, TaskType.REGRESSION.value):
                    # Fold-safe default: score the candidate on held-out folds.
                    # The previous implementation fitted on the whole training
                    # matrix and scored the same rows, which (a) measured
                    # memorisation and (b) crashed on mixed-type frames, making
                    # every trial return the degenerate sentinel. Callers that
                    # need per-family pipelines inject ``objective_fn``.
                    score = self._supervised_cv_objective(trial, estimator, X, y, fit_params)
                else:
                    # Clustering: fit and compute unsupervised score; handle degenerate configs
                    score = self._clustering_objective(trial, estimator, X)

            duration = time.time() - t0
            if child is not None:
                child.log_params(self._extract_trial_params(trial))
                child.log_metrics(
                    {
                        "score": score,
                        "duration_sec": duration,
                        **{f"{k}_cv_mean": v for k, v in self.secondary_metrics.items()},
                    }
                )
                child.log_dict_artifact(
                    {
                        "trial_number": trial.number,
                        "score": score,
                        "duration_sec": duration,
                        "params": self._extract_trial_params(trial),
                    },
                    f"trial_{trial.number}.json",
                )

            return score

        except Exception as exc:
            import optuna

            if isinstance(exc, optuna.TrialPruned):
                if child is not None:
                    try:
                        child.log_metric("pruned", 1.0)
                        child.log_metric("duration_sec", time.time() - t0)
                    except Exception:
                        pass
                raise
            # Prune / penalize rather than crash the study, but never silently:
            # a mis-specified objective must be visible in the logs.
            import logging

            logging.getLogger(__name__).warning(
                "trial %s failed; scoring it as degenerate",
                getattr(trial, "number", "?"),
                exc_info=True,
            )
            duration = time.time() - t0
            if child is not None:
                try:
                    child.log_metric("failed", 1.0)
                    child.log_metric("duration_sec", duration)
                except Exception:
                    pass
            # Return a worst-case score so the study can continue.
            return self._degenerate_score()

    def _supervised_cv_objective(self, trial, estimator, X, y, fit_params: dict[str, Any]) -> float:
        """Mean CV score for a bare estimator, oriented for Optuna.

        When *X* is a DataFrame with reconstructible booking dates, uses strict
        forward-chaining, group-disjoint CV with checkout-date embargo so tuning
        never shuffles across time. Falls back to non-shuffled K-fold / stratified
        K-fold on synthetic arrays without dates.
        """
        import pandas as pd
        from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score

        from hotel_booking.preprocessing.leakage import (
            ForwardChainingSplit,
            booking_dates_from_features,
            checkout_dates_from_features,
            near_duplicate_groups,
        )

        if y is None:
            raise ValueError(
                "Supervised tuning needs a target; pass objective_fn for custom metrics."
            )
        n_splits = 3
        groups = None
        if isinstance(X, pd.DataFrame):
            book_dates = booking_dates_from_features(X)
            if book_dates is not None:
                chk_dates = checkout_dates_from_features(X)
                groups = near_duplicate_groups(X)
                cv: Any = ForwardChainingSplit(
                    book_dates,
                    n_splits=n_splits,
                    checkout_dates=chk_dates,
                    min_train_checkout_days=0,
                )
            elif self.task == TaskType.CLASSIFICATION.value:
                cv = StratifiedKFold(n_splits=n_splits, shuffle=False)
            else:
                cv = KFold(n_splits=n_splits, shuffle=False)
        elif self.task == TaskType.CLASSIFICATION.value:
            cv = StratifiedKFold(n_splits=n_splits, shuffle=False)
        else:
            cv = KFold(n_splits=n_splits, shuffle=False)
        scores = cross_val_score(
            estimator,
            X,
            y,
            groups=groups,
            cv=cv,
            scoring=self.scoring,
            fit_params=fit_params or None,
        )
        mean = float(np.mean(scores))
        return mean if self.direction == "maximize" else -mean

    def _clustering_objective(self, trial, estimator, X) -> float:
        """Unsupervised clustering score with degenerate-config penalization."""
        y_pred = estimator.fit_predict(X)

        # Degenerate: fewer than 2 clusters
        labels = set(y_pred)
        if len(labels) < 2:
            raise RuntimeError("Degenerate clustering: fewer than 2 clusters")

        # Degenerate: all noise (-1)
        if y_pred.shape[0] > 0 and set(y_pred) == {-1}:
            raise RuntimeError("Degenerate clustering: all points are noise")

        from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

        # Penalize if too many noise points in HDBSCAN-style outputs
        noise_frac = sum(1 for v in y_pred if v == -1) / y_pred.shape[0]
        if noise_frac > 0.5:
            raise RuntimeError("Excessive noise in clustering")

        sil = silhouette_score(X, y_pred)
        _ = calinski_harabasz_score(X, y_pred)  # type: ignore[assignment]
        db = davies_bouldin_score(X, y_pred)

        # For minimization direction, return Davies-Bouldin; for maximization,
        # return silhouette (a common composite choice).
        if self.direction == "minimize":
            return float(db)
        return float(sil)

    def _degenerate_score(self) -> float:
        """Worst-case score for degenerate trials, depending on direction."""
        if self.direction == "minimize":
            return 1e9  # very large (bad) for minimization
        return -1e9  # very negative (bad) for maximization

    @staticmethod
    def _extract_trial_params(trial) -> dict[str, Any]:
        """Extract samplable params from a trial for logging."""
        return {k: trial.user_attrs.get(k) or trial.params.get(k) for k in trial.params}
