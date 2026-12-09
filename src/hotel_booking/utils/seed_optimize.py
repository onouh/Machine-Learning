"""Seed-sensitivity sweep for one model factory.

Pass a factory that accepts a seed, get the cross-validated score for every seed
plus a stability verdict. The training pipelines use ``set_global_seed`` for
reproducibility; this helper is for ad-hoc stability checks::

    from sklearn.linear_model import Ridge

    from hotel_booking.utils.seed_optimize import seed_optimize

    def factory(seed: int) -> Ridge:
        return Ridge(alpha=1.0, random_state=seed)

    result = seed_optimize(factory, X, y, model_name="Ridge")
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.model_selection import cross_val_score

DEFAULT_SEED_RANGE = range(42, 52)


def seed_optimize(
    model_factory: Callable[..., BaseEstimator],
    X: Any,
    y: Any,
    seed_range: Iterable[int] = DEFAULT_SEED_RANGE,
    cv: int = 5,
    scoring: str = "neg_root_mean_squared_error",
    model_name: str = "model",
    experiment_tag: str = "seed_optimize",
) -> dict[str, Any]:
    """Score *model_factory* across seeds and summarise its stability.

    A factory that does not accept the seed falls back to a no-argument call.
    Individual seed failures are recorded in ``seed_results`` instead of
    aborting the sweep. Returned scores are rounded to two decimals, matching
    the historical table kept at
    ``outputs/quarantine/legacy_docs/seed_optimization_benchmark.csv``.
    """
    seed_results: list[dict[str, Any]] = []
    for seed in seed_range:
        try:
            np.random.seed(seed)
            try:
                model = model_factory(seed)
            except TypeError:
                model = model_factory()

            scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
            seed_results.append(
                {
                    "seed": seed,
                    "cv_rmse": round(float(-scores.mean()), 2),
                    "cv_rmse_std": round(float(scores.std()), 2),
                }
            )
        except Exception as exc:  # one bad seed must not stop the sweep
            seed_results.append({"seed": seed, "error": str(exc)[:80]})

    valid = [row for row in seed_results if "error" not in row]
    if not valid:
        return {
            "model_name": model_name,
            "experiment_tag": experiment_tag,
            "seed_results": seed_results,
            "best_seed": None,
            "worst_seed": None,
            "avg_cv_rmse": None,
            "std_cv_rmse": None,
            "stability": "FAILED",
            "error": "All seeds produced errors",
        }

    best = min(valid, key=lambda row: row["cv_rmse"])
    worst = max(valid, key=lambda row: row["cv_rmse"])
    avg_rmse = float(np.mean([row["cv_rmse"] for row in valid]))
    std_rmse = float(np.std([row["cv_rmse"] for row in valid]))

    if std_rmse < 1.0:
        stability = "GOOD"
    elif std_rmse < 3.0:
        stability = "MODERATE"
    else:
        stability = "POOR"

    return {
        "model_name": model_name,
        "experiment_tag": experiment_tag,
        "seed_results": valid,
        "best_seed": best["seed"],
        "worst_seed": worst["seed"],
        "avg_cv_rmse": round(avg_rmse, 2),
        "std_cv_rmse": round(std_rmse, 2),
        "stability": stability,
    }


__all__ = ["DEFAULT_SEED_RANGE", "seed_optimize"]
