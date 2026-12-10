"""NGBoost integration: `NGBoostObserver`.

NGBoost does not have a native callback mechanism. Instead, use
`observer.fit(model, X, y)`, which calls `model.fit()` and then inspects
the fitted `model.base_models` to build per-iteration logs.
"""

from __future__ import annotations

import warnings
from typing import Any, List, Optional

from ..core.base import BaseObserver
from ..core.log_schema import IterationLog, TreeLog
from ..utils.helpers import compute_max_depth, parse_sklearn_tree


class NGBoostObserver(BaseObserver):
    """Record per-iteration tree structure from NGBoost training.

    NGBoost has no training callbacks, so train through `fit()`, which fits
    the model and then reads the base learners it grew. Each iteration holds
    one tree per parameter of the predicted distribution (e.g. 2 for
    `Normal`: loc and scale; 1 for `Bernoulli`), indexed in parameter order.
    Requires tree base learners with a `tree_` attribute (NGBoost's default
    `DecisionTreeRegressor`); other base learners are skipped.

    No metrics are logged (`IterationLog.metrics` is always empty).
    Split gains are weighted impurity decreases of trees fit to natural
    gradients. With column subsampling (`col_sample < 1`), each iteration's
    trees were fit on a subset of columns; their feature indices and names
    are mapped back to the original columns.

    Usually created by `boostwatch.watch(model)`. Fitting again with the same
    observer replaces the logs.

    Attributes:
        logs: Recorded `IterationLog` objects (prefer `get_logs()`).
        feature_names: Names used for `SplitInfo.feature_name`; with `None`
            the names are `None` (NGBoost does not keep column names).

    Examples:
        ```python
        from ngboost import NGBRegressor
        from boostwatch import watch

        model = NGBRegressor(n_estimators=300)
        observer = watch(model, feature_names=list(X.columns))
        observer.fit(model, X_train, y_train)
        print(observer.tree_stats()["num_trees"][0])   # 2 for Normal
        ```
    """

    def callbacks(self) -> list:
        """Raise, because NGBoost has no training callbacks; use `fit()` instead.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(
            "NGBoost does not support training callbacks. "
            "Use observer.fit(model, X, y) instead."
        )

    def fit(self, model: Any, X: Any, y: Any, **kwargs: Any) -> "NGBoostObserver":
        """Train `model` on `X`, `y`, then record its trees for every iteration.

        Calls `model.fit(X, y, **kwargs)` and then builds one `IterationLog`
        per boosting iteration from the fitted base learners
        (`model.base_models`, or `model.learners` on older NGBoost). The
        observer does not keep `model`; use your own reference to predict.

        Args:
            model: An NGBoost estimator (`NGBRegressor`, `NGBClassifier`,
                `NGBSurvival` or `NGBoost`). It is fitted in place.
            X: Training features: anything `model.fit` accepts, e.g. a
                pandas DataFrame or a 2-D numpy array.
            y: Training targets, as accepted by `model.fit` (a 1-D array or
                Series).
            **kwargs: Forwarded to `model.fit()`, e.g. `X_val`, `Y_val`,
                `sample_weight` or `early_stopping_rounds`.

        Returns:
            The observer itself, so calls can be chained. Its logs then hold
            one `IterationLog` per iteration with `framework="ngboost"`,
            zero-based `iteration`, `num_trees` equal to the number of
            distribution parameters, and empty `metrics`.

        Warns:
            RuntimeWarning: If the fitted model has neither `base_models`
                nor `learners`; no iterations are captured.

        Examples:
            ```python
            from ngboost import NGBClassifier

            model = NGBClassifier(n_estimators=100, verbose=False)
            observer = watch(model).fit(model, X, y)
            proba = model.predict_proba(X)
            ```
        """
        model.fit(X, y, **kwargs)
        self._extract_logs(model)
        return self

    def _extract_logs(self, model: Any) -> None:
        """Extract per-iteration tree structure from a fitted NGBoost model.

        NGBoost stores base learners in ``model.base_models`` (``model.learners``
        in older versions).  Each element corresponds to one boosting iteration
        and is a list of base estimators (one per distribution parameter).

        When column subsampling is used (``col_sample < 1``), the estimators of
        iteration ``i`` were fit on ``X[:, model.col_idxs[i]]``, so their feature
        indices are mapped back to the original columns.
        """
        learners = getattr(model, "base_models", None)
        if learners is None:
            learners = getattr(model, "learners", None)
        if learners is None:
            warnings.warn(
                "NGBoostObserver: fitted model has neither 'base_models' nor "
                "'learners'; no iterations were captured.",
                RuntimeWarning,
                stacklevel=3,
            )
            return

        feature_names = self.feature_names
        col_idxs = getattr(model, "col_idxs", None) or []

        for iteration, learner_group in enumerate(learners):
            # learner_group is a list — one base estimator per distribution parameter
            if not isinstance(learner_group, (list, tuple)):
                learner_group = [learner_group]

            col_idx = (
                [int(c) for c in col_idxs[iteration]]
                if iteration < len(col_idxs)
                else None
            )
            if col_idx is not None and feature_names:
                tree_feature_names = [
                    feature_names[c] if 0 <= c < len(feature_names) else None
                    for c in col_idx
                ]
            else:
                tree_feature_names = feature_names

            trees: List[TreeLog] = []
            for idx, base_estimator in enumerate(learner_group):
                tree_ = getattr(base_estimator, "tree_", None)
                if tree_ is None:
                    continue
                splits, leaves = parse_sklearn_tree(tree_, tree_feature_names)
                if col_idx is not None:
                    for split in splits:
                        if split.feature_index < len(col_idx):
                            split.feature_index = col_idx[split.feature_index]
                trees.append(TreeLog(
                    tree_index=idx,
                    num_leaves=len(leaves),
                    depth=compute_max_depth(splits),
                    splits=splits,
                    leaves=leaves,
                ))

            self._log_iteration(IterationLog(
                iteration=iteration,
                framework="ngboost",
                num_trees=len(trees),
                trees=trees,
                metrics={},
            ))
