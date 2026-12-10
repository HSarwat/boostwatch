"""sklearn GradientBoosting integration: `SklearnGBTObserver`.

sklearn's `GradientBoostingClassifier` / `GradientBoostingRegressor` have no
native callback mechanism. This observer uses `warm_start=True` to train
one boosting round at a time, capturing the new trees after each increment.
"""

from __future__ import annotations

from typing import Any, List, Optional

from ..core.base import BaseObserver
from ..core.log_schema import IterationLog, TreeLog
from ..utils.helpers import compute_max_depth, parse_sklearn_tree


class SklearnGBTObserver(BaseObserver):
    """Record per-iteration tree structure from sklearn gradient boosting.

    For `GradientBoostingClassifier` and `GradientBoostingRegressor`. sklearn
    has no training callbacks, so the observer holds the model and trains it
    itself in `fit()`, one boosting round at a time via `warm_start`, logging
    each round's new trees. The fitted model ends up identical in structure
    to a normal `fit`, and is available as `observer.model`.

    Each iteration holds one tree for regression and binary classification
    and one per class for multiclass. No metrics are logged. Split gains are
    weighted impurity decreases (see `SplitInfo.gain`); leaf values are the
    raw tree outputs, before `learning_rate` is applied.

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
        """Wrap `model` and remember its target number of rounds.

        Args:
            model: An sklearn `GradientBoostingClassifier` or
                `GradientBoostingRegressor`, normally unfitted. Its
                `n_estimators` is read **now** and used by every `fit()`;
                changing `model.n_estimators` afterwards has no effect.
            feature_names: Column names of the training data, in column
                order. `None` leaves `SplitInfo.feature_name` as `None`.

        Raises:
            AttributeError: If `model` has no `n_estimators` attribute.
        """
        super().__init__(feature_names=feature_names)
        self.model = model
        self._n_estimators_target: int = model.n_estimators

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
        """Train `observer.model` one round at a time, recording each round's trees.

        Fits the first round from scratch (`warm_start=False`, so refitting
        works), then sets `warm_start=True` and raises `n_estimators` by one
        per call to `model.fit` until the target from construction is
        reached, logging the new trees after each. Afterwards the model's
        original `warm_start` value is restored and `n_estimators` is reset
        to the target, also if training raises.

        Because each call adds a single round, sklearn's own early stopping
        (`n_iter_no_change`) never triggers: all `n_estimators` rounds are
        trained. Training is also slower than a single `fit`, as each round
        is a separate `fit` call.

        Args:
            X: Training features: a pandas DataFrame, a 2-D numpy array or
                anything else the model's `fit` accepts.
            y: Training targets (1-D array-like).
            **kwargs: Forwarded to every `model.fit()` call, e.g.
                `sample_weight`.

        Returns:
            The observer itself, so calls can be chained. Its logs then hold
            one `IterationLog` per round with `framework="sklearn"`,
            zero-based `iteration`, one tree per class (or one), and empty
            `metrics`.

        Examples:
            ```python
            observer = watch(GradientBoostingRegressor(n_estimators=50))
            observer.fit(X, y, sample_weight=w)
            observer.model.predict(X)
            ```
        """
        model = self.model
        n_target = self._n_estimators_target

        original_warm_start = model.warm_start

        try:
            # First tree without warm start so a refit starts from scratch
            # instead of failing on the previously fitted estimators.
            model.warm_start = False
            model.n_estimators = 1
            model.fit(X, y, **kwargs)
            self._capture_iteration(0)

            model.warm_start = True
            for i in range(1, n_target):
                model.n_estimators = i + 1
                model.fit(X, y, **kwargs)
                self._capture_iteration(i)
        finally:
            model.n_estimators = n_target
            model.warm_start = original_warm_start

        return self

    def _capture_iteration(self, i: int) -> None:
        """Extract tree structure from the i-th round of estimators."""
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
            metrics={},
        ))
