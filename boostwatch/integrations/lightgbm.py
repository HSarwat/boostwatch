"""LightGBM integration: `LightGBMObserver`, driven by a LightGBM training callback."""

from __future__ import annotations

from typing import List, Optional

from ..core.base import BaseObserver
from ..core.log_schema import IterationLog, TreeLog
from ..utils.helpers import compute_max_depth, traverse_lgb_tree


class LightGBMObserver(BaseObserver):
    """Record per-iteration tree structure and metrics from LightGBM training.

    Works with the sklearn API (`LGBMClassifier`, `LGBMRegressor`,
    `LGBMRanker`), `lgb.train` and `lgb.cv`: pass the list from
    `callbacks()` to their `callbacks` parameter. After each round the
    callback reads the booster's `dump_model()` and logs the trees added in
    that round, plus whatever eval metrics LightGBM computed (only datasets
    you pass via `eval_set` / `valid_sets` produce metrics).

    Usually created by `boostwatch.watch(model)`.

    **`lgb.cv`:** each round's log holds every fold's trees (fold 0's first,
    one per class for multiclass, then fold 1's, ...) with the fold-averaged
    metrics LightGBM reports, keyed in the `lgb.train` form
    (`"valid-binary_logloss"`, not `"valid binary_logloss-mean"`; the
    `-stdv` values are not logged). Feature split counts, `num_trees` and
    `total_splits` are therefore pooled over folds, roughly `nfold` times
    those of a single fit. With early stopping the logs also include the
    rounds after the best one.

    **Refits and continued training:** fitting again with the same observer
    replaces the logs. Continuing a model with `init_model=` keeps counting
    rounds up from the existing model, so those rounds are appended to the
    current logs.

    Attributes:
        logs: Recorded `IterationLog` objects (prefer `get_logs()`).
        feature_names: Names used for `SplitInfo.feature_name`; when `None`,
            the names LightGBM stored are used (`"Column_<i>"` unless trained
            on a DataFrame).

    Examples:
        ```python
        import lightgbm as lgb
        from boostwatch import watch

        model = lgb.LGBMClassifier(n_estimators=200)
        observer = watch(model, feature_names=list(X.columns))
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                  callbacks=observer.callbacks())

        # Cross-validation, pooled over folds:
        cv_observer = watch(lgb.LGBMClassifier())
        lgb.cv(params, lgb.Dataset(X, y), nfold=5,
               callbacks=cv_observer.callbacks())
        ```
    """

    def callbacks(self) -> list:
        """Return the callback to pass to LightGBM's `callbacks` parameter.

        Each call builds a new callback bound to this observer; all of them
        log into the same `logs`.

        Returns:
            A one-element list holding a callable `callback(env)` with
            `order = 10`. Per round it logs one `IterationLog` with
            `framework="lightgbm"`, zero-based `iteration`, one `TreeLog` per
            tree added that round (`num_class` trees for multiclass, times
            `nfold` under `lgb.cv`), and metrics keyed
            `"<dataset>-<metric>"`, e.g. `"valid_0-binary_logloss"`.

        Examples:
            ```python
            model.fit(X, y, callbacks=observer.callbacks())
            # or
            booster = lgb.train(params, dtrain, 100, valid_sets=[dvalid],
                                callbacks=observer.callbacks())
            ```
        """

        def _callback(env) -> None:
            iteration = env.iteration

            # lgb.cv() passes a CVBooster holding one Booster per fold; log
            # every fold's trees for the round (alongside the fold-averaged
            # metrics LightGBM reports). lgb.train()/fit() pass a single Booster.
            boosters = getattr(env.model, "boosters", None) or [env.model]

            trees: List[TreeLog] = []
            for booster in boosters:
                dump = booster.dump_model()
                raw_tree_info = dump.get("tree_info", [])

                # For multi-class models LightGBM emits num_class trees per
                # round. dump_model() returns ALL trees up to the current
                # iteration, so grab the trees added in this round: the last
                # num_class entries (1 for binary/regression).
                num_class = dump.get("num_class", 1)
                round_trees = raw_tree_info[-(num_class):]

                # LightGBM puts feature names at the top of dump_model(), not
                # per-node. Prefer the user-supplied list (matches training
                # column order); fall back to whatever LightGBM stored.
                names = self.feature_names or dump.get("feature_names")

                for t in round_trees:
                    splits, leaves = traverse_lgb_tree(t["tree_structure"], feature_names=names)
                    trees.append(TreeLog(
                        tree_index=len(trees),
                        num_leaves=t.get("num_leaves", len(leaves)),
                        depth=compute_max_depth(splits),
                        splits=splits,
                        leaves=leaves,
                    ))

            # evaluation_result_list: [(dataset, metric, value, higher_is_better), ...]
            metrics = {}
            for entry in (env.evaluation_result_list or []):
                dataset, metric, value = entry[0], entry[1], entry[2]
                metrics["{}-{}".format(dataset, metric)] = float(value)

            self._log_iteration(IterationLog(
                iteration=iteration,
                framework="lightgbm",
                num_trees=len(trees),
                trees=trees,
                metrics=metrics,
            ))

        _callback.order = 10  # LightGBM requires the order attribute
        return [_callback]
