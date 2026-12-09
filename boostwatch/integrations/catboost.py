"""CatBoost integration for boostwatch.

CatBoost does not expose full tree structure through training callbacks, so
boostwatch uses a two-tier approach:

1. **Live metrics** — the ``_CatBoostCallback`` captures per-iteration eval
   metrics via ``after_iteration(info)``.
2. **Post-fit tree extraction** — call ``observer.finalize(model)`` after
   ``model.fit()`` to back-fill tree structure into the existing logs using
   CatBoost's internal model object (``model._object``).

The internal ``_get_tree_splits(tree_idx, pool)`` method returns the exact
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
    """Observer for CatBoost training.

    Usage::

        observer = CatBoostObserver(feature_names=list(X.columns))
        model.fit(X, y, callbacks=observer.callbacks())
        # Back-fill tree structure after training:
        observer.finalize(model)

    Or use the :func:`~boostwatch.watch` factory.
    """

    def callbacks(self) -> list:
        """Return a CatBoost-compatible callback list."""
        return [_CatBoostCallback(self)]

    def finalize(self, model: Any) -> None:
        """Back-fill tree structure into logs after model.fit() completes.

        Uses ``model._object._get_tree_splits(tree_idx, None)`` to read the
        exact feature index and threshold at each split level of every
        oblivious tree, and ``model._object._get_leaf_weights()`` for actual
        sample counts at each leaf.

        Multi-dimensional models (e.g. multiclass with K classes) have K
        values per leaf; ``LeafInfo.leaf_value`` then holds the mean absolute
        value across the K dimensions, which is non-negative and not
        comparable with the signed leaf values of single-output models.
        CatBoost cannot report per-leaf sample counts for such models, so
        ``LeafInfo.leaf_count`` is 0. If leaf values cannot be read at all,
        ``leaf_value`` is 0.0. In these cases one ``UserWarning`` is emitted
        per call; binary and regression models are unaffected.

        Feature split count (across all trees) is the primary importance proxy.
        Per-split gain is set to ``global_importance / split_count`` so that
        ``feature_stats().avg_gain ≈ global_importance`` per feature.

        Args:
            model: A fitted CatBoost model (CatBoostClassifier,
                CatBoostRegressor, etc.)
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
