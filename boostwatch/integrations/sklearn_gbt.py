"""sklearn GradientBoosting integration: `SklearnGBTObserver`.

sklearn's `GradientBoostingClassifier` / `GradientBoostingRegressor` have no
native callback mechanism. This observer fits the model once, normally, and
then reads every fitted stage from `estimators_`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..core.base import BaseObserver
from ..core.log_schema import IterationLog, TreeLog
from ..utils.helpers import compute_max_depth, parse_sklearn_tree

# (fitted attribute, metrics key) for the per-stage values sklearn records.
# oob_scores_ exists only with subsample < 1 and needs scikit-learn >= 1.3.
# oob_improvement_ is left out: it is a per-stage improvement, not a loss, so
# it would mislead on the shared metric axis of the charts.
_STAGE_METRICS = [
    ("train_score_", "train-loss"),
    ("oob_scores_", "oob-loss"),
]


class SklearnGBTObserver(BaseObserver):
    """Record per-iteration tree structure from sklearn gradient boosting.

    For `GradientBoostingClassifier` and `GradientBoostingRegressor`. sklearn
    has no training callbacks, so the observer holds the model and trains it
    in `fit()` with a single, unmodified `model.fit` call, then logs each
    fitted stage. The fitted model is exactly that of a normal `fit` (early
    stopping included), and is available as `observer.model`.

    Each iteration holds one tree for regression and binary classification
    and one per class for multiclass. Metrics are the per-stage losses sklearn
    records (`train_score_`, and the out-of-bag loss when `subsample < 1`;
    see `fit`). Split gains are weighted impurity decreases (see
    `SplitInfo.gain`); leaf values are the raw tree outputs, before
    `learning_rate` is applied.

    Not for `HistGradientBoostingClassifier` / `Regressor`, which have no
    `estimators_`.

    Usually created by `boostwatch.watch(model)`. Fitting again replaces the
    logs.

    Attributes:
        model: The sklearn estimator being observed; fitted after `fit()`.
        logs: Recorded `IterationLog` objects (prefer `get_logs()`).
        feature_names: Names used for `SplitInfo.feature_name`; with `None`
            the names are `None`.

    Examples:
        ```python
        from sklearn.ensemble import GradientBoostingClassifier
        from boostwatch import watch

        model = GradientBoostingClassifier(n_estimators=100)
        observer = watch(model, feature_names=list(X.columns))
        observer.fit(X_train, y_train)
        preds = observer.model.predict(X_test)
        ```
    """

    def __init__(self, model: Any, feature_names: Optional[List[str]] = None) -> None:
        """Wrap `model`; nothing is read from it until `fit()`.

        Args:
            model: An sklearn `GradientBoostingClassifier` or
                `GradientBoostingRegressor`, normally unfitted. Its parameters
                (including `n_estimators`) may still be changed with
                `set_params` before `fit()`.
            feature_names: Column names of the training data, in column
                order. `None` leaves `SplitInfo.feature_name` as `None`.
        """
        super().__init__(feature_names=feature_names)
        self.model = model

    def callbacks(self) -> list:
        """Raise, because sklearn GBT has no training callbacks; use `fit()` instead.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(
            "sklearn GradientBoosting does not support training callbacks. "
            "Use observer.fit(X, y) instead."
        )

    def fit(self, X: Any, y: Any, **kwargs: Any) -> "SklearnGBTObserver":
        """Train `observer.model` with one normal `fit` call, then log every stage.

        Calls `model.fit(X, y, **kwargs)` once, with the model's parameters
        left untouched, so the result is exactly that of a plain `fit`:
        early stopping (`n_iter_no_change`) works, and `n_estimators` is
        whatever the model has at the time of the call. Afterwards the logs
        are rebuilt from the fitted stages in `model.estimators_`, one
        `IterationLog` per stage (`model.n_estimators_` of them).

        If you set `warm_start=True` yourself, sklearn's semantics apply:
        calling `observer.fit` again after raising `n_estimators` continues
        training and adds stages, and the logs then cover all stages of the
        model, the earlier ones included.

        Args:
            X: Training features: a pandas DataFrame, a 2-D numpy array or
                anything else the model's `fit` accepts.
            y: Training targets (1-D array-like).
            **kwargs: Forwarded to `model.fit()`, e.g. `sample_weight`.

        Returns:
            The observer itself, so calls can be chained. Its logs then hold
            one `IterationLog` per fitted stage with `framework="sklearn"`,
            zero-based `iteration`, one tree per class (or one), and the
            per-stage values sklearn records as `metrics`: `"train-loss"`
            (`train_score_`; the in-bag loss when `subsample < 1`) and, when
            `subsample < 1` on scikit-learn 1.3 and later, `"oob-loss"`
            (`oob_scores_`). `model.oob_improvement_` is not logged but
            stays available on the fitted model.

        Examples:
            ```python
            observer = watch(GradientBoostingRegressor(n_estimators=50))
            observer.fit(X, y, sample_weight=w)
            observer.model.predict(X)
            ```
        """
        self.model.fit(X, y, **kwargs)

        n_stages = int(self.model.n_estimators_)
        stage_metrics = {}
        for attr, key in _STAGE_METRICS:
            values = getattr(self.model, attr, None)
            if values is not None and len(values) >= n_stages:
                stage_metrics[key] = values

        self.logs = []
        for i in range(n_stages):
            metrics = {key: float(values[i]) for key, values in stage_metrics.items()}
            self._capture_iteration(i, metrics)
        return self

    def _capture_iteration(self, i: int, metrics: Dict[str, float]) -> None:
        """Log the trees of the i-th fitted stage with the given metrics."""
        # estimators_[i] has shape (n_classes,) for multi-class or (1,) for binary/regression
        estimator_group = self.model.estimators_[i]

        trees: List[TreeLog] = []
        for idx, base_tree in enumerate(estimator_group):
            tree_ = getattr(base_tree, "tree_", None)
            if tree_ is None:
                continue
            splits, leaves = parse_sklearn_tree(tree_, self.feature_names)
            trees.append(TreeLog(
                tree_index=idx,
                num_leaves=len(leaves),
                depth=compute_max_depth(splits),
                splits=splits,
                leaves=leaves,
            ))

        self._log_iteration(IterationLog(
            iteration=i,
            framework="sklearn",
            num_trees=len(trees),
            trees=trees,
            metrics=metrics,
        ))
