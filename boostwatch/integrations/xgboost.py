"""XGBoost integration: `XGBoostObserver`, driven by an XGBoost `TrainingCallback`."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from ..core.base import BaseObserver
from ..core.log_schema import IterationLog, TreeLog
from ..utils.helpers import compute_max_depth, parse_xgb_tree_json


class XGBoostObserver(BaseObserver):
    """Record per-iteration tree structure and metrics from XGBoost training.

    Works with the native API (`xgb.train`) and the sklearn API
    (`XGBClassifier`, `XGBRegressor`, ...). After each round the callback
    reads `get_dump(dump_format="json", with_stats=True)` and logs the trees
    added in that round, plus the eval metrics in XGBoost's `evals_log`
    (only datasets given via `evals=` / `eval_set=` produce metrics).

    **xgboost >= 2.0:** the sklearn-API `fit()` no longer accepts
    `callbacks` (it raises `TypeError`). Set them on the estimator with
    `model.set_params(callbacks=observer.callbacks())`, or pass
    `callbacks=` to the constructor, before calling `fit()`.

    Usually created by `boostwatch.watch(model)`.

    **Refits and continued training:** fitting again with the same observer
    replaces the logs. Continuing a model (`xgb_model=`) logs the booster's
    global round number, so those rounds are appended after the existing
    ones rather than restarting at 0.

    Attributes:
        logs: Recorded `IterationLog` objects (prefer `get_logs()`).
        feature_names: Ordered training feature names. Needed to resolve
            feature indices when training on a DataFrame (XGBoost's dump then
            refers to features by column name); with numpy input and
            `None`, `SplitInfo.feature_name` is `None`.

    Examples:
        ```python
        import xgboost as xgb
        from boostwatch import watch

        model = xgb.XGBClassifier(n_estimators=200)
        observer = watch(model, feature_names=list(X.columns))
        model.set_params(callbacks=observer.callbacks())
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

        # Native API:
        booster = xgb.train(params, xgb.DMatrix(X, y), 200,
                            callbacks=observer.callbacks())
        ```
    """

    def __init__(self, feature_names: Optional[List[str]] = None) -> None:
        """Create the observer; xgboost is imported only when `callbacks()` is called.

        Args:
            feature_names: Column names of the training data, in column order.
                `None` keeps the names XGBoost stores, if any.
        """
        super().__init__(feature_names=feature_names)
        # We lazily build the callback so that xgboost is only imported when
        # this class is actually used.
        self._callback: Optional[Any] = None

    def callbacks(self) -> list:
        """Return the callback to give XGBoost.

        The callback is created on the first call and the same object is
        returned on later calls. It subclasses
        `xgboost.callback.TrainingCallback` and never stops training.

        Returns:
            A one-element list holding the callback. Per round it logs one
            `IterationLog` with `framework="xgboost"`, zero-based `iteration`
            (the booster's round number), one `TreeLog` per tree added that
            round (one per class for multiclass), and metrics keyed
            `"<dataset>-<metric>"`, e.g. `"validation_0-logloss"`.

        Examples:
            ```python
            model.set_params(callbacks=observer.callbacks())  # sklearn API, xgboost >= 2.0
            model.fit(X, y)
            ```
        """
        if self._callback is None:
            self._callback = _XGBoostCallback(self)
        return [self._callback]


class _XGBoostCallback:
    """XGBoost TrainingCallback wrapper — avoids hard import at module level."""

    def __init__(self, observer: XGBoostObserver) -> None:
        self._observer = observer
        # Dynamically inherit from xgboost.callback.TrainingCallback so that
        # xgboost is only imported when this class is instantiated.
        try:
            import xgboost as xgb
            self.__class__ = type(
                "_XGBoostCallbackImpl",
                (self.__class__, xgb.callback.TrainingCallback),
                {},
            )
            # Call TrainingCallback.__init__ on self
            xgb.callback.TrainingCallback.__init__(self)
        except ImportError:
            pass  # If xgboost isn't installed the user will get an error at fit time

    def after_iteration(self, model: Any, epoch: int, evals_log: Dict) -> bool:
        """Called by XGBoost after each boosting round."""
        # get_dump() returns ALL trees accumulated so far.
        # For multi-class with k classes there are k trees per round.
        # Extract only the trees belonging to the current round.
        # with_stats=True adds gain and cover fields to each node (required since XGBoost 3.x
        # which no longer includes them by default).
        dump = model.get_dump(dump_format="json", with_stats=True)
        total = len(dump)
        # ``epoch`` counts rounds of *this* training call and restarts at 0
        # when training continues an existing model (``xgb_model=``), so use
        # the booster's own round count to find the current round's trees.
        rounds_done = model.num_boosted_rounds()
        trees_per_round = total // rounds_done if rounds_done else 0
        round_index = rounds_done - 1
        round_dump = dump[total - trees_per_round:] if trees_per_round else []

        feature_names = self._observer.feature_names

        trees: List[TreeLog] = []
        for idx, tree_json in enumerate(round_dump):
            node = json.loads(tree_json)
            splits, leaves = parse_xgb_tree_json(node, feature_names=feature_names)
            trees.append(TreeLog(
                tree_index=idx,
                num_leaves=len(leaves),
                depth=compute_max_depth(splits),
                splits=splits,
                leaves=leaves,
            ))

        metrics: Dict[str, float] = {}
        for dataset, metric_dict in evals_log.items():
            for metric, values in metric_dict.items():
                metrics["{}-{}".format(dataset, metric)] = float(values[-1])

        self._observer._log_iteration(IterationLog(
            iteration=round_index,
            framework="xgboost",
            num_trees=len(trees),
            trees=trees,
            metrics=metrics,
        ))
        return False  # returning False means "do not stop training"
