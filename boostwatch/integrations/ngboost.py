"""NGBoost integration for boostwatch.

NGBoost does not have a native callback mechanism.  Instead, use
``observer.fit(model, X, y)`` which calls ``model.fit()`` internally and
then inspects ``model.base_models`` to build per-iteration logs.
"""

from __future__ import annotations

import warnings
from typing import Any, List, Optional

from ..core.base import BaseObserver
from ..core.log_schema import IterationLog, TreeLog
from ..utils.helpers import compute_max_depth, parse_sklearn_tree


class NGBoostObserver(BaseObserver):
    """Observer for NGBoost training.

    Because NGBoost has no native callback system, use :meth:`fit` instead of
    passing callbacks to the model directly::

        observer = NGBoostObserver(feature_names=list(X.columns))
        observer.fit(model, X, y)
        observer.plot_summary()

    Or use the :func:`~boostwatch.watch` factory.
    """

    def callbacks(self) -> list:
        raise NotImplementedError(
            "NGBoost does not support training callbacks. "
            "Use observer.fit(model, X, y) instead."
        )

    def fit(self, model: Any, X: Any, y: Any, **kwargs: Any) -> "NGBoostObserver":
        """Train the NGBoost model and capture per-iteration tree information.

        Args:
            model: An unfitted NGBoost model instance.
            X: Training features.
            y: Training targets.
            **kwargs: Additional keyword arguments forwarded to ``model.fit()``.

        Returns:
            self, so calls can be chained.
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
                    feature_names[c] if c < len(feature_names) else None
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
