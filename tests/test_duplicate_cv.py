"""Group-aware CV: duplicate bookings must never straddle two folds.

The H2 export contains thousands of exact duplicate rows. A shuffled K-fold
split can place a duplicate in both the fitting and the validation part, which
makes the CV score optimistic. These tests pin the fix:

* ``duplicate_groups`` hashes identical rows to one shared group id.
* group-aware splitters keep every id on exactly one side of a split.
* both supervised runners thread the groups into their CV helper.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression, Ridge

from hotel_booking.classification import runner as clf_runner
from hotel_booking.preprocessing.leakage import (
    duplicate_groups,
    get_cv_splitter,
    group_holdout_indices,
)
from hotel_booking.regression import runner as reg_runner


def _duplicated_frame(n_unique: int = 24, repeats: int = 2) -> pd.DataFrame:
    """Return a shuffled frame whose rows repeat *repeats* times each."""
    rng = np.random.default_rng(0)
    unique = pd.DataFrame(
        {
            "lead_time": rng.integers(1, 300, n_unique),
            "adults": rng.integers(1, 4, n_unique),
            "segment": rng.choice(["A", "B", "C"], n_unique),
        }
    )
    frame = pd.concat([unique] * repeats, ignore_index=True)
    return frame.sample(frac=1.0, random_state=0).reset_index(drop=True)


def _target(frame: pd.DataFrame, task: str) -> pd.Series:
    if task == "classification":
        return pd.Series(np.arange(len(frame)) % 2)
    return pd.Series(np.linspace(50.0, 300.0, len(frame)))


def test_duplicate_groups_shares_one_id_per_identical_row() -> None:
    frame = _duplicated_frame(n_unique=24, repeats=2)
    groups = duplicate_groups(frame)

    assert len(groups) == len(frame)
    assert groups.dtype == np.int64
    # Two copies of each of the 24 unique bookings -> 24 distinct groups.
    assert len(np.unique(groups)) == 24
    for _, rows in frame.groupby(list(frame.columns)):
        assert len(set(groups[rows.index])) == 1

    # Positional alignment: row i of the ids belongs to row i of the frame.
    same_rows = np.flatnonzero((frame == frame.iloc[0]).all(axis=1))
    assert len(set(groups[same_rows])) == 1


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_grouped_splits_keep_duplicates_on_one_side(task: str) -> None:
    frame = _duplicated_frame(n_unique=30, repeats=2)
    y = _target(frame, task)
    groups = duplicate_groups(frame)

    splitter = get_cv_splitter(task, n_splits=3, seed=7, group_aware=True)
    covered: list[int] = []
    folds = 0
    for train_idx, val_idx in splitter.split(frame, y, groups):
        folds += 1
        train_groups = set(np.unique(groups[train_idx]))
        val_groups = set(np.unique(groups[val_idx]))
        assert train_groups.isdisjoint(val_groups)
        # No group may be split: every duplicate row of a validation group is
        # on the validation side, never partly in training.
        for group in val_groups:
            rows = np.flatnonzero(groups == group)
            assert np.isin(rows, val_idx).all()
        covered.extend(val_idx.tolist())

    assert folds == 3
    assert sorted(covered) == list(range(len(frame)))


def test_plain_splitter_can_leak_but_grouped_one_cannot() -> None:
    """Sanity check: the two splitters differ on data with duplicates."""
    frame = _duplicated_frame(n_unique=12, repeats=5)
    y = _target(frame, "classification")
    groups = duplicate_groups(frame)

    def leaks(splitter, *, grouped: bool) -> bool:
        splits = splitter.split(frame, y, groups) if grouped else splitter.split(frame, y)
        for train_idx, val_idx in splits:
            if set(groups[train_idx]) & set(groups[val_idx]):
                return True
        return False

    plain = get_cv_splitter("classification", n_splits=3, seed=7)
    grouped = get_cv_splitter("classification", n_splits=3, seed=7, group_aware=True)
    assert leaks(plain, grouped=False) is True
    assert leaks(grouped, grouped=True) is False


@pytest.mark.parametrize(
    "module,task", [(clf_runner, "classification"), (reg_runner, "regression")]
)
def test_holdout_keeps_duplicates_on_one_side(module, task) -> None:
    frame = _duplicated_frame(n_unique=60, repeats=2)
    y = _target(frame, task)
    groups = duplicate_groups(frame)

    X_train, X_test, y_train, y_test = module.split_data(frame, y, test_size=0.2, seed=42)

    train_groups = set(np.unique(groups[frame.index.get_indexer(X_train.index)]))
    test_groups = set(np.unique(groups[frame.index.get_indexer(X_test.index)]))
    assert len(X_train) + len(X_test) == len(frame)
    assert train_groups.isdisjoint(test_groups)
    # One fold of a 5-way group split: roughly 20% of the rows, never empty.
    assert 0.1 <= len(X_test) / len(frame) <= 0.3
    # Determinism: the same seed reproduces the same split.
    again = module.split_data(frame, y, test_size=0.2, seed=42)
    np.testing.assert_array_equal(again[1].index, X_test.index)
    assert len(y_train) == len(X_train) and len(y_test) == len(X_test)

    if task == "classification":
        # Grouped stratification keeps the holdout class balance close to overall.
        assert abs(float(y_test.mean()) - float(y.mean())) < 0.1


def test_group_holdout_indices_returns_whole_groups() -> None:
    frame = _duplicated_frame(n_unique=20, repeats=4)
    groups = duplicate_groups(frame)

    train_idx, test_idx = group_holdout_indices(groups, test_size=0.25, seed=3)

    assert set(np.unique(groups[train_idx])).isdisjoint(np.unique(groups[test_idx]))
    assert sorted(np.concatenate([train_idx, test_idx]).tolist()) == list(range(len(frame)))


@pytest.mark.parametrize("module", [clf_runner, reg_runner])
def test_train_groups_aligns_with_training_rows(module) -> None:
    frame = _duplicated_frame(n_unique=20, repeats=2)
    X_train = frame.iloc[: len(frame) // 2]

    groups = module.train_groups(frame, X_train)

    assert len(groups) == len(X_train)
    np.testing.assert_array_equal(groups, duplicate_groups(frame)[: len(X_train)])


@pytest.mark.parametrize(
    "module,task,model",
    [
        (clf_runner, "classification", LogisticRegression(max_iter=200)),
        (reg_runner, "regression", Ridge()),
    ],
)
def test_cross_validate_forwards_duplicate_groups(module, task, model, monkeypatch) -> None:
    frame = _duplicated_frame(n_unique=30, repeats=2)
    y = _target(frame, task)
    groups = duplicate_groups(frame)
    seen: dict[str, object] = {}
    real_splitter = module.get_cv_splitter

    def spy(task_name, n_splits=5, seed=42, classification_stratify=True, group_aware=False):
        seen["group_aware"] = group_aware
        return real_splitter(
            task_name,
            n_splits=n_splits,
            seed=seed,
            classification_stratify=classification_stratify,
            group_aware=group_aware,
        )

    monkeypatch.setattr(module, "get_cv_splitter", spy)
    numeric_cols, categorical_cols = module.split_feature_types(frame, list(frame.columns))
    pipeline = module.make_pipeline(model, numeric_cols, categorical_cols)

    summary, oof = module.cross_validate_pipeline(
        pipeline, frame, y, n_splits=3, seed=42, groups=groups
    )

    assert seen["group_aware"] is True
    assert not np.isnan(oof).any()
    assert summary


@pytest.mark.parametrize(
    "module,task,model_factory,cv_summary",
    [
        (
            clf_runner,
            "classification",
            lambda: LogisticRegression(max_iter=200),
            {"roc_auc_cv_mean": 0.8, "roc_auc_cv_std": 0.01},
        ),
        (
            reg_runner,
            "regression",
            lambda: Ridge(),
            {"rmse_cv_mean": 10.0, "rmse_cv_std": 0.5},
        ),
    ],
)
def test_run_baseline_threads_groups_into_cv(
    module, task, model_factory, cv_summary, monkeypatch
) -> None:
    frame = _duplicated_frame(n_unique=30, repeats=2)
    y = _target(frame, task)
    X_train, X_test = frame.iloc[:40], frame.iloc[40:]
    y_train, y_test = y.iloc[:40], y.iloc[40:]
    expected_groups = duplicate_groups(frame)[:40]
    captured: dict[str, object] = {}

    def fake_cv(pipeline, X, target, n_splits=5, seed=42, groups=None):
        captured["groups"] = groups
        return dict(cv_summary), np.full(len(X), float(np.mean(target)))

    monkeypatch.setattr(module, "cross_validate_pipeline", fake_cv)
    monkeypatch.setattr(module, "log_run", lambda **kwargs: None)

    results = module.run_baseline(
        X_train,
        X_test,
        y_train,
        y_test,
        list(frame.columns),
        "sqlite:///unused.db",
        "artifacts",
        models={"probe": model_factory},
        n_splits=3,
        seed=42,
        groups=expected_groups,
    )

    assert "probe" in results
    np.testing.assert_array_equal(captured["groups"], expected_groups)
