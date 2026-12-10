"""Functions that return the numbers behind the charts as data.

Each function takes `logs`, the list returned by `observer.get_logs()`
(`IterationLog` objects), and returns a pandas DataFrame or a plain dict of
lists, ready for your own analysis, plotting library or export (e.g.
`df.to_csv(...)`). They never draw anything. Empty logs give an empty
DataFrame with the documented columns (dtype `object`), or a dict of empty
lists.

The meaning of gain depends on the framework; see `boostwatch.viz.charts`.
With `lgb.cv`, each round's log holds every fold's trees, so counts and gains
are pooled over the folds.

Examples:
    ```python
    from boostwatch import get_feature_stats, get_iteration_metrics

    logs = observer.get_logs()
    get_feature_stats(logs).to_csv("feature_stats.csv", index=False)
    metrics = get_iteration_metrics(logs).pivot(
        index="iteration", columns="metric", values="value"
    )
    ```
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from ..analysis.feature_stats import compute_feature_stats
from ..analysis.tree_analysis import (
    compute_tree_stats,
    compute_leaf_distribution,
    compute_split_depth_distribution,
)
from ._helpers import _feature_label, _resolve_feature_names


def get_feature_stats(
    logs: List[Any], feature_names: Optional[List[str]] = None
) -> pd.DataFrame:
    """Return one row of split statistics per feature, highest total gain first.

    The table behind `plot_feature_stats`: how often each feature was split on
    over the whole run and how much gain those splits carried. Sorting by
    `count` instead of `total_gain` ranks features by usage rather than
    impact. For CatBoost, `total_gain` is the feature's global importance
    (PredictionValuesChange; the column sums to about 100) and `avg_gain` is
    that divided by the split count. For `lgb.cv` logs, `count` and the gains
    are pooled over the folds.

    Args:
        logs: The list returned by `observer.get_logs()` (`IterationLog`
            objects). Legacy dict logs (the pre-0.2 `GBDTObserver` format) are
            also accepted.
        feature_names: Names indexed by feature index. Every named feature
            gets a row, including those never split on (with zero count and
            gain). If `None`, names stored in the splits are used, and rows
            cover feature indices 0 up to the highest index that was split on;
            if the logs hold no names either, only features that were split
            on get a row.

    Returns:
        A DataFrame with one row per feature and these columns:

        - `feature_index` (int): the feature's column index in the training
            data.
        - `name` (str): the feature name, or `f<index>` if unknown;
            `(unknown)` for feature index `-1` (unparseable splits).
        - `count` (int): number of splits on the feature, over all trees of
            all iterations.
        - `total_gain` (float): sum of the gain of those splits.
        - `avg_gain` (float): `total_gain / count`, or 0.0 when `count` is 0.

        Rows are sorted by `total_gain`, descending, with a fresh 0-based
        index. Empty logs (and no `feature_names`) give an empty DataFrame
        with these columns.

    Examples:
        ```python
        from boostwatch import get_feature_stats

        df = get_feature_stats(observer.get_logs(), list(X_train.columns))
        unused = df.loc[df["count"] == 0, "name"].tolist()
        ```
    """
    names = _resolve_feature_names(logs, feature_names)
    stats = compute_feature_stats(logs, names or None)
    rows = []
    for feat_idx, s in stats.items():
        rows.append({
            "feature_index": feat_idx,
            "name": _feature_label(feat_idx, stored_name=s["name"]),
            "count": s["count"],
            "total_gain": s["total_gain"],
            "avg_gain": s["avg_gain"],
        })
    df = pd.DataFrame(rows, columns=["feature_index", "name", "count", "total_gain", "avg_gain"])
    return df.sort_values("total_gain", ascending=False).reset_index(drop=True)


def get_iteration_metrics(logs: List[Any]) -> pd.DataFrame:
    """Return every logged eval metric value as a long-format DataFrame.

    The data behind `plot_learning_curve`, one row per (iteration, metric)
    pair, so it handles any number of metrics and eval sets. Use
    `df.pivot(index="iteration", columns="metric", values="value")` for one
    column per metric, e.g. to find the best iteration. Metrics are only
    logged when an eval set is passed to `fit()` (LightGBM, XGBoost,
    CatBoost), except for sklearn GBT, whose observer logs the per-stage
    losses sklearn records: `"train-loss"`, plus `"oob-loss"` when
    `subsample < 1` (scikit-learn 1.3 and later). NGBoost observers never log
    any. For `lgb.cv` logs, the values are the fold means.

    Args:
        logs: The list returned by `observer.get_logs()` (`IterationLog`
            objects). Legacy dict logs have no metrics and give an empty
            DataFrame.

    Returns:
        A DataFrame with columns:

        - `iteration` (int): `IterationLog.iteration`.
        - `metric` (str): the metric key, `"<dataset>-<metric>"`, e.g.
            `"valid_0-multi_logloss"` (LightGBM), `"validation_0-logloss"`
            (XGBoost), `"learn-MultiClass"` (CatBoost).
        - `value` (float): the metric value at that iteration.

        Rows follow the order of `logs`, and within one iteration the order
        the metrics were logged in. Unlike `plot_learning_curve`, metrics
        that only appear in later logs are included. If no metrics were
        logged, an empty DataFrame with these columns.

    Examples:
        ```python
        from boostwatch import get_iteration_metrics

        df = get_iteration_metrics(observer.get_logs())
        wide = df.pivot(index="iteration", columns="metric", values="value")
        best_iteration = wide["valid_0-multi_logloss"].idxmin()
        ```
    """
    rows = []
    for log in logs:
        if hasattr(log, "metrics"):
            for metric, value in log.metrics.items():
                rows.append({"iteration": log.iteration, "metric": metric, "value": value})
    return pd.DataFrame(rows, columns=["iteration", "metric", "value"])


def get_tree_stats(logs: List[Any]) -> Dict:
    """Return per-iteration tree size statistics as a dict of parallel lists.

    The data behind `plot_tree_complexity` and `plot_splits_per_iteration`.
    `pd.DataFrame(get_tree_stats(logs))` turns it into a table with one row
    per iteration. For multiclass models there is one tree per class per
    iteration; for `lgb.cv` logs, one per fold and class, so `num_trees` and
    `total_splits` are about `nfold` times those of a single fit (exactly so
    for `num_trees`).

    Args:
        logs: The list returned by `observer.get_logs()` (`IterationLog`
            objects). Legacy dict logs have no tree structure and give empty
            lists.

    Returns:
        A dict with five keys, each a list with one entry per iteration that
        has at least one tree, in log order. All five lists have the same
        length, but iterations without trees (e.g. CatBoost logs before
        `observer.finalize(model)`) are skipped, so they may be shorter than
        `logs`:

        - `"iterations"` (`List[int]`): `IterationLog.iteration`.
        - `"avg_depth"` (`List[float]`): mean tree depth (edges from root to
            deepest leaf) over the iteration's trees.
        - `"avg_leaves"` (`List[float]`): mean number of leaves per tree.
        - `"total_splits"` (`List[int]`): number of splits summed over the
            iteration's trees.
        - `"num_trees"` (`List[int]`): number of trees in the iteration.

    Examples:
        ```python
        import pandas as pd
        from boostwatch import get_tree_stats

        df = pd.DataFrame(get_tree_stats(observer.get_logs()))
        ```
    """
    return compute_tree_stats(logs)


def get_split_depth_distribution(logs: List[Any]) -> pd.DataFrame:
    """Return the number of splits at each tree depth, over all trees.

    The data behind `plot_split_depth_dist`. Depth 0 is the root split; a
    full binary tree has `2 ** depth` splits at each level, so comparing
    `split_count` with `num_trees * 2 ** depth` shows how full each level is.
    For `lgb.cv` logs, the counts are pooled over the folds.

    Args:
        logs: The list returned by `observer.get_logs()` (`IterationLog`
            objects). Legacy dict logs have no depth information and give an
            empty DataFrame.

    Returns:
        A DataFrame with one row per depth level that has at least one split,
        sorted by depth ascending, and columns:

        - `depth` (int): depth of the split node, 0 for the root.
        - `split_count` (int): number of splits at that depth, summed over all
            trees of all iterations.

        If the logs contain no splits, an empty DataFrame with these columns.

    Examples:
        ```python
        from boostwatch import get_split_depth_distribution

        df = get_split_depth_distribution(observer.get_logs())
        ```
    """
    dist = compute_split_depth_distribution(logs)
    rows = [{"depth": d, "split_count": c} for d, c in sorted(dist.items())]
    return pd.DataFrame(rows, columns=["depth", "split_count"])


def get_leaf_distribution(logs: List[Any]) -> Dict:
    """Return the output value and sample count of every leaf in every tree.

    The data behind `plot_leaf_distribution`, plus the per-leaf counts, which
    let you weight leaf values by how many samples reach them. The two lists
    are parallel: entry `i` of each describes the same leaf.

    What the values and counts mean depends on the framework:

    - **LightGBM, sklearn GBT, NGBoost:** `leaf_count` is the number of
      training samples that reach the leaf.
    - **XGBoost:** `leaf_count` is the leaf's `cover` (sum of the hessians of
      its samples) rounded to an int. It equals the sample count only for
      squared-error loss.
    - **CatBoost binary and regression:** `leaf_count` is the leaf weight
      CatBoost reports, rounded to an int.
    - **CatBoost multiclass:** each leaf holds one value per class;
      `leaf_value` is their mean absolute value (non-negative, not comparable
      with signed values) and `leaf_count` is always 0, because CatBoost
      can't report per-leaf counts for these models.

    Args:
        logs: The list returned by `observer.get_logs()` (`IterationLog`
            objects). Legacy dict logs have no leaves and give empty lists.

    Returns:
        A dict with two keys, ordered by iteration, then tree, then leaf:

        - `"leaf_values"` (`List[float]`): each leaf's output value as stored
            in the framework's tree dump.
        - `"leaf_counts"` (`List[int]`): each leaf's sample count (see above).

        Both lists are empty if the logs contain no leaves, e.g. CatBoost
        logs before `observer.finalize(model)`.

    Examples:
        ```python
        import numpy as np
        from boostwatch import get_leaf_distribution

        dist = get_leaf_distribution(observer.get_logs())
        weighted_mean = np.average(dist["leaf_values"], weights=dist["leaf_counts"])
        ```
    """
    return compute_leaf_distribution(logs)
