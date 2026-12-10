"""CatBoost integration: `CatBoostObserver`.

CatBoost does not expose full tree structure through training callbacks, so
boostwatch uses a two-tier approach:

1. **Live metrics** — the callback from `callbacks()` captures per-iteration eval
   metrics via `after_iteration(info)`.
2. **Post-fit tree extraction** — call `observer.finalize(model)` after
   `model.fit()` to back-fill tree structure into the existing logs using
   CatBoost's internal model object (`model._object`).

The internal `_get_tree_splits(tree_idx, pool)` method returns the exact
feature index and threshold for each split level in every oblivious tree,
giving accurate per-tree feature usage without requiring file I/O or a Pool.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Optional

from ..core.base import BaseObserver
from ..core.log_schema import IterationLog, LeafInfo, SplitInfo, TreeLog


class CatBoostObserver(BaseObserver):
    """Record per-iteration metrics and (after `finalize`) tree structure from CatBoost.

    CatBoost's training callbacks expose metrics but not trees, so capture
    takes two steps:

    1. Pass `callbacks()` to `model.fit()`. Each iteration is logged with its
       eval metrics and no trees (`num_trees=0`).
    2. Call `finalize(model)` after `fit()` returns. It reads the fitted
       model's trees and fills them into the existing logs.

    Without step 2, tree-based stats and charts have nothing to show.

    Note that CatBoost numbers iterations from **1**, and the logs keep that
    numbering. Fitting again with the same observer replaces the logs; with
    `init_model=` the logs cover only the new iterations, and `finalize`
    matches them to the last trees of the model.

    Usually created by `boostwatch.watch(model)`.

    Attributes:
        logs: Recorded `IterationLog` objects (prefer `get_logs()`).
        feature_names: Names used for `SplitInfo.feature_name`; when `None`,
            `finalize` uses the names stored in the model (`"0"`, `"1"`, ...
            unless trained on a DataFrame).

    Examples:
        ```python
        from catboost import CatBoostClassifier
        from boostwatch import watch

        model = CatBoostClassifier(iterations=200, verbose=0)
        observer = watch(model, feature_names=list(X.columns))
        model.fit(X_train, y_train, eval_set=(X_val, y_val),
                  callbacks=observer.callbacks())
        observer.finalize(model)   # back-fill tree structure
        logs = observer.get_logs()
        ```
    """

    def callbacks(self) -> list:
        """Return the callback to pass to CatBoost's `fit(callbacks=...)`.

        Each call builds a new callback bound to this observer. The callback
        never stops training.

        Returns:
            A one-element list holding an object with CatBoost's
            `after_iteration(info)` method. Per iteration it logs one
            `IterationLog` with `framework="catboost"`, one-based
            `iteration`, `num_trees=0`, no trees, and metrics keyed
            `"<dataset>-<metric>"`, e.g. `"learn-Logloss"` or
            `"validation-Logloss"`. Call `finalize()` after training to add
            the trees.

        Examples:
            ```python
            model.fit(X, y, callbacks=observer.callbacks())
            observer.finalize(model)
            ```
        """
        return [_CatBoostCallback(self)]

    def finalize(self, model: Any) -> None:
        """Fill the fitted model's tree structure into the logged iterations.

        Call once after `model.fit(..., callbacks=observer.callbacks())`
        returns. It reads CatBoost's internal model object (`model._object`)
        and replaces each logged `IterationLog` with one that has a single
        `TreeLog` (`num_trees=1`), keeping its `iteration` and `metrics`.
        Calling it again rebuilds the same trees.

        What gets filled in:

        - **Splits:** one `SplitInfo` per level of the oblivious tree, with
          the level's feature index and border value as threshold.
        - **Gain:** CatBoost does not expose per-split gain. Each split on a
          feature gets `get_feature_importance()[feature] / n_splits_on_feature`.
          So in `feature_stats()`, a feature's `total_gain` equals CatBoost's
          global (PredictionValuesChange) importance, which sums to 100 over
          all features, and its `avg_gain` is that importance divided by its
          split count. Split count is the main per-feature signal. If
          importances cannot be read, gain is 0.0.
        - **Leaves:** values from the model, counts from CatBoost's leaf
          weights (rounded). Models with K > 1 values per leaf (e.g.
          **multiclass** with K classes) store the mean absolute value
          across the K values, which is non-negative and not comparable with
          signed single-output values, and a count of 0, because CatBoost
          cannot report per-leaf sample counts for them.

        **Alignment:** when the fit continued an existing model
        (`init_model=`), the model holds more trees than there are logs, and
        the logs are matched to the *last* trees. When the model holds fewer
        trees than logs (e.g. `use_best_model=True` cut it short), the
        later logs keep no trees.

        Args:
            model: The fitted CatBoost model (`CatBoostClassifier`,
                `CatBoostRegressor`, `CatBoostRanker` or `CatBoost`) that was
                trained with this observer's callbacks. If it has no
                `_object` attribute, the call does nothing.

        Returns:
            None. The observer's `logs` are updated in place.

        Warns:
            UserWarning: Once per call, if leaf data is degraded: leaf values
                are mean absolute values over several dimensions (multiclass),
                leaf values could not be read (reported as 0.0), or per-leaf
                counts are unavailable (reported as 0). Never emitted for
                binary classification or regression.
            RuntimeWarning: If the tree layout cannot be read at all (nothing
                is filled in), or if the splits of some trees cannot be read
                (those iterations get no splits).

        Examples:
            ```python
            import warnings

            model.fit(X, y, callbacks=observer.callbacks())
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)  # multiclass notice
                observer.finalize(model)
            print(observer.feature_stats())
            ```
        """
        obj = getattr(model, "_object", None)
        if obj is None:
            return

        try:
            n_trees = int(obj._get_tree_count())
            leaf_counts = obj._get_tree_leaf_counts()   # int array, one per tree
        except Exception as exc:
            warnings.warn(
                "boostwatch: could not read CatBoost tree layout ({}: {}); "
                "tree structure was not captured.".format(type(exc).__name__, exc),
                RuntimeWarning,
                stacklevel=2,
            )
            return
        total_leaves = sum(int(c) for c in leaf_counts)

        # The logs describe the most recent fit. When that fit continued an
        # existing model (``init_model``), the model holds more trees than
        # there are logs and the logged iterations are the *last* trees, so
        # align logs to the end of the tree list. (With ``use_best_model`` the
        # model can hold fewer trees than logs; later logs then get no trees.)
        tree_offset = max(0, n_trees - len(self.logs))
        n_logged_trees = min(n_trees - tree_offset, len(self.logs))

        # Leaf values and weights are optional: splits are captured without them.
        #
        # Layout of _get_leaf_values(): trees in order; within a tree, leaf-major
        # with the approx dimension innermost, i.e. for K dimensions
        #   [leaf0_d0, ..., leaf0_d(K-1), leaf1_d0, ...]
        # (verified against save_model(format="json")). K == 1 for regression
        # and binary classification, K == n_classes for multiclass.
        leaf_values_flat = _optional_array(obj, "_get_leaf_values")
        n_dims = 1
        if leaf_values_flat is not None:
            if total_leaves > 0 and len(leaf_values_flat) % total_leaves == 0:
                n_dims = max(1, len(leaf_values_flat) // total_leaves)
            else:
                leaf_values_flat = None

        # _get_leaf_weights() raises "wrong number of leaf weights" for
        # multi-dimensional models (it sizes its buffer by the number of leaf
        # values, not leaves), so counts fall back to 0 in that case.
        leaf_weights_flat = _optional_array(obj, "_get_leaf_weights")
        if leaf_weights_flat is not None and len(leaf_weights_flat) != total_leaves:
            leaf_weights_flat = None

        # Tell the user, once per call, about any leaf data that is degraded.
        # Never fires for binary/regression models where both reads succeed.
        if total_leaves > 0:
            notes: List[str] = []
            if leaf_values_flat is None:
                notes.append("leaf values could not be read and are reported as 0.0")
            elif n_dims > 1:
                notes.append(
                    "leaf values are the mean absolute value across the model's "
                    "{} leaf value dimensions (not signed outputs), so they are "
                    "not comparable with single-output models".format(n_dims))
            if leaf_weights_flat is None:
                notes.append(
                    "per-leaf sample counts are unavailable and are reported as 0")
            if notes:
                warnings.warn(
                    "boostwatch: CatBoost tree structure captured, but "
                    + "; ".join(notes) + ".",
                    UserWarning,
                    stacklevel=2,
                )

        # --- First pass: count splits per feature across all trees -----------
        # Used to compute the per-split gain proxy.
        split_counts: Dict[int, int] = {}
        failed_trees = 0
        for t in range(tree_offset, tree_offset + n_logged_trees):
            try:
                raw = obj._get_tree_splits(t, None)
            except Exception:
                failed_trees += 1
                continue
            for entry in raw:
                feat_idx = _parse_split_feat(entry)
                if feat_idx >= 0:
                    split_counts[feat_idx] = split_counts.get(feat_idx, 0) + 1
        if failed_trees:
            warnings.warn(
                "boostwatch: could not read CatBoost splits for {} of {} trees; "
                "those iterations have no split information.".format(
                    failed_trees, n_logged_trees),
                RuntimeWarning,
                stacklevel=2,
            )

        # --- Global importance as gain proxy ---------------------------------
        # PredictionValuesChange: different from LGB/XGB gain (loss reduction
        # per split), but the best per-feature signal available without data.
        # Each split gets importance / split_count, so per feature
        # total_gain == importance (sums to 100) and avg_gain == importance /
        # split_count.
        try:
            global_imp = model.get_feature_importance()
        except Exception:
            global_imp = None

        per_split_gain: Dict[int, float] = {}
        if global_imp is not None:
            for feat_idx, count in split_counts.items():
                if feat_idx < len(global_imp) and count > 0:
                    per_split_gain[feat_idx] = float(global_imp[feat_idx]) / count

        # --- Build feature index → name map ----------------------------------
        idx_to_name: Dict[int, str] = {}
        if self.feature_names:
            for i, name in enumerate(self.feature_names):
                idx_to_name[i] = name
        else:
            try:
                for i, name in enumerate(obj._get_feature_names()):
                    idx_to_name[i] = name
            except Exception:
                pass

        # --- Second pass: build TreeLog for each iteration -------------------
        leaf_offset = sum(int(c) for c in leaf_counts[:tree_offset])
        value_offset = leaf_offset * n_dims
        for i, log in enumerate(self.logs):
            if i >= n_logged_trees:
                break
            t = tree_offset + i

            n_leaves = int(leaf_counts[t])
            try:
                raw_splits = obj._get_tree_splits(t, None)
            except Exception:
                raw_splits = []

            depth = len(raw_splits)

            # Build SplitInfo: one entry per depth level (one feature per level
            # in CatBoost's oblivious/symmetric trees)
            splits: List[SplitInfo] = []
            for level, entry in enumerate(raw_splits):
                feat_idx = _parse_split_feat(entry)
                threshold = _parse_split_threshold(entry)
                splits.append(SplitInfo(
                    feature_index=feat_idx,
                    feature_name=idx_to_name.get(feat_idx),
                    threshold=threshold,
                    gain=per_split_gain.get(feat_idx, 0.0),
                    depth=level,
                ))

            # Build LeafInfo with actual sample counts from _get_leaf_weights()
            tree_weights = (leaf_weights_flat[leaf_offset:leaf_offset + n_leaves]
                            if leaf_weights_flat is not None else [])
            tree_values = (
                leaf_values_flat[value_offset:value_offset + n_leaves * n_dims]
                if leaf_values_flat is not None else [])
            leaves: List[LeafInfo] = []
            for j in range(n_leaves):
                if n_dims == 1:
                    leaf_value = (float(tree_values[j])
                                  if j < len(tree_values) else 0.0)
                else:
                    # Multi-dimensional leaf (e.g. multiclass): LeafInfo holds a
                    # single float, so store the mean absolute value across
                    # dimensions as the leaf's magnitude. Per-class values sum
                    # to ~0, so a signed mean would be uninformative.
                    dims = tree_values[j * n_dims:(j + 1) * n_dims]
                    leaf_value = (sum(abs(float(v)) for v in dims) / n_dims
                                  if len(dims) == n_dims else 0.0)
                leaves.append(LeafInfo(
                    leaf_index=j,
                    leaf_value=leaf_value,
                    leaf_count=int(round(float(tree_weights[j])))
                    if j < len(tree_weights) else 0,
                ))

            leaf_offset += n_leaves
            value_offset += n_leaves * n_dims

            self.logs[i] = IterationLog(
                iteration=log.iteration,
                framework=log.framework,
                num_trees=1,
                trees=[TreeLog(
                    tree_index=0,
                    num_leaves=n_leaves,
                    depth=depth,
                    splits=splits,
                    leaves=leaves,
                )],
                metrics=log.metrics,
            )


def _optional_array(obj: Any, method: str) -> Optional[Any]:
    """Call an optional CatBoost ``_object`` accessor; return None if it fails."""
    try:
        return getattr(obj, method)()
    except Exception:
        return None


def _parse_split_feat(entry: str) -> int:
    """Parse feature index from a CatBoost split string like '0, bin=5.74365'."""
    try:
        return int(entry.split(",")[0].strip())
    except (ValueError, IndexError):
        return -1


def _parse_split_threshold(entry: str) -> float:
    """Parse threshold from a CatBoost split string like '0, bin=5.74365'."""
    try:
        return float(entry.split("bin=")[1].strip())
    except (ValueError, IndexError):
        return 0.0


class _CatBoostCallback:
    """CatBoost callback that captures per-iteration metrics."""

    def __init__(self, observer: CatBoostObserver) -> None:
        self._observer = observer

    def after_iteration(self, info: Any) -> bool:
        """Called by CatBoost after each boosting iteration.

        Returns:
            ``True`` to continue training, ``False`` to stop early.
            (CatBoost convention: True=continue, False=stop.)
        """
        metrics: Dict[str, float] = {}
        if hasattr(info, "metrics") and info.metrics:
            for dataset, metric_dict in info.metrics.items():
                for metric_name, values in metric_dict.items():
                    if values:
                        metrics["{}-{}".format(dataset, metric_name)] = float(values[-1])

        self._observer._log_iteration(IterationLog(
            iteration=int(info.iteration),
            framework="catboost",
            num_trees=0,
            trees=[],
            metrics=metrics,
        ))
        return True  # True = continue training (CatBoost: True=continue, False=stop)
