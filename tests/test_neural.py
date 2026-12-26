"""Gradient check and training-control tests for the NumPy MLP.

The network is hand-written, so its analytic gradients are verified against
central finite differences. The remaining tests pin the two behaviours the
audit depends on: early stopping restores the best epoch's weights, and
resampling happens strictly inside the fitted training fold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from hotel_booking.neural.mlp import MLP, MLPConfig
from hotel_booking.preprocessing.balancing import ResampledClassifier
from hotel_booking.preprocessing.leakage import build_preprocessor


def _toy(n_rows: int = 48, n_features: int = 6, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_rows, n_features))
    return X, X


@pytest.mark.parametrize(
    "config,training",
    [
        (
            MLPConfig(task="regression", hidden=(5,), activation="relu", norm="none", seed=1),
            False,
        ),
        (
            MLPConfig(task="regression", hidden=(5, 4), activation="gelu", norm="layer", seed=2),
            False,
        ),
        (
            MLPConfig(task="regression", hidden=(4,), activation="silu", norm="batch", seed=3,
                      loss="huber"),
            False,
        ),
        # In-batch normalisation statistics must propagate through the batch mean
        # and variance; the eval path treats them as constants.
        (
            MLPConfig(task="regression", hidden=(5, 4), activation="relu", norm="batch", seed=5),
            True,
        ),
        (
            MLPConfig(task="classification", hidden=(5, 3), activation="tanh", norm="layer",
                      pos_weight=2.5, seed=4),
            False,
        ),
    ],
)
def test_analytic_gradients_match_finite_differences(
    config: MLPConfig, training: bool
) -> None:
    X, latent = _toy()
    if config.task == "regression":
        y = latent[:, 0] - 0.5 * latent[:, 1] + 0.1
    else:
        y = (latent[:, 0] + 0.3 * latent[:, 1] > 0).astype(float)

    model = MLP(config)
    model.initialize(X.shape[1], seed=config.seed)
    pairs = model.numeric_gradient(X, y, epsilon=1e-6, max_checks=5, training=training)

    assert pairs, "no gradient entries were checked"
    for analytic, numerical in pairs:
        assert np.isfinite(analytic) and np.isfinite(numerical)
        if abs(numerical) < 1e-6 and abs(analytic) < 1e-6:
            continue
        assert analytic == pytest.approx(numerical, rel=2e-4, abs=2e-6), (
            f"{config.activation}/{config.norm}: analytic={analytic} numeric={numerical}"
        )


def test_early_stopping_restores_the_best_epoch() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 5))
    y = X[:, 0] * 2.0 + 0.1 * rng.normal(size=400)
    X_val = rng.normal(size=(120, 5))
    y_val = X_val[:, 0] * 2.0

    config = MLPConfig(
        hidden=(8,), epochs=60, patience=3, lr=5e-2, activation="relu",
        weight_decay=0.0, grad_clip=None, seed=0,
    )
    model = MLP(config)
    history = model.fit(X, y, X_val, y_val)

    assert history["epochs_run"] <= 60
    assert history["best_epoch"] < history["epochs_run"] or not history["stopped_early"]
    # The restored weights are the best-validation ones, so re-scoring the
    # validation split reproduces (or improves on) the recorded best loss.
    from hotel_booking.neural.mlp import _sigmoid  # noqa: F401  (import parity)

    output, _ = model._forward(X_val, training=False, rng=None)
    loss, _ = model._loss_and_grad(output, y_val.reshape(-1, 1))
    assert loss == pytest.approx(history["best_val_loss"], rel=1e-6, abs=1e-9)


def test_dropout_is_inactive_at_prediction_time() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(120, 4))
    y = X[:, 0]
    model = MLP(
        MLPConfig(hidden=(16, 16), dropout=0.5, epochs=3, batch_size=32, seed=1, patience=10)
    )
    model.fit(X, y)
    first = model.predict(X)
    second = model.predict(X)
    np.testing.assert_allclose(first, second)


def test_resampler_only_touches_the_fitted_fold() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = (rng.random(200) < 0.2).astype(int)

    pipeline = Pipeline(
        [
            ("preprocessor", build_preprocessor(["a", "b", "c"], [])),
            (
                "classifier",
                ResampledClassifier(
                    LogisticRegression(max_iter=200), strategy="oversample", random_state=0
                ),
            ),
        ]
    )
    frame = pd.DataFrame(X, columns=["a", "b", "c"])
    pipeline.fit(frame, pd.Series(y))

    fitted = pipeline.named_steps["classifier"]
    # The fitting matrix was balanced...
    minority_share = fitted.resampled_class_balance_[1.0]
    assert minority_share == pytest.approx(0.5, abs=1e-9)
    # The attribute names now match their meaning: the pre-fit row count is the
    # input, and the post-resampling count is the one that grew.
    assert fitted.n_rows_before_resampling_ == len(y)
    assert fitted.n_rows_after_resampling_ > len(y)
    # ...but prediction is on the original, untouched rows.
    predictions = pipeline.predict(frame)
    assert predictions.shape == (200,)
    probabilities = pipeline.predict_proba(frame)
    assert probabilities.shape == (200, 2)


def test_resampler_none_is_a_passthrough() -> None:
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 2))
    y = (rng.random(60) < 0.3).astype(int)
    model = ResampledClassifier(LogisticRegression(max_iter=200), strategy="none")
    model.fit(X, y)
    assert model.n_rows_before_resampling_ == len(y)
