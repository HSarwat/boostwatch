"""Tree-level analysis of observer logs: complexity per iteration, leaf values and split depths."""

from __future__ import annotations

from typing import Any, Dict, List


def compute_tree_stats(observer_logs: List[Any]) -> Dict[str, Any]:
    """Return tree depth, leaf count, split count and tree count for each iteration.

    Use it to see how tree complexity evolves over training (e.g. trees
    getting shallower as the model converges). `observer.tree_stats()` is the
    same call on an observer's logs, and `boostwatch.get_tree_stats` returns
    the same dict.

    Args:
        observer_logs: A list of `IterationLog` objects, e.g. from
            `observer.get_logs()`. Entries without trees (CatBoost logs
            before `finalize()`, or legacy dicts) are skipped.

    Returns:
        A dict of equal-length lists, one entry per iteration that has trees,
        in the order of `observer_logs`:

        - `"iterations"` (`List[int]`): `IterationLog.iteration`.
        - `"avg_depth"` (`List[float]`): mean `TreeLog.depth` over the iteration's trees.
        - `"avg_leaves"` (`List[float]`): mean `TreeLog.num_leaves` over the iteration's trees.
        - `"total_splits"` (`List[int]`): number of `SplitInfo` entries summed over the trees.
        - `"num_trees"` (`List[int]`): number of trees in the iteration.

        For multiclass models the averages are over the per-class trees; for
        `lgb.cv` logs they are over all folds' trees, and `total_splits` /
        `num_trees` are pooled over folds. Empty input (or input with no
        trees) gives the same keys with empty lists.

    Examples:
        ```python
        from boostwatch.analysis.tree_analysis import compute_tree_stats

        ts = compute_tree_stats(observer.get_logs())
        for it, d in zip(ts["iterations"], ts["avg_depth"]):
            print(it, d)
        ```
    """
    result: Dict[str, List] = {
        "iterations": [],
        "avg_depth": [],
        "avg_leaves": [],
        "total_splits": [],
        "num_trees": [],
    }

    for log in observer_logs:
        if not hasattr(log, "trees") or not log.trees:
            continue

        depths = [t.depth for t in log.trees]
        leaves = [t.num_leaves for t in log.trees]
        splits = [len(t.splits) for t in log.trees]

        result["iterations"].append(log.iteration)
        result["avg_depth"].append(sum(depths) / len(depths))
        result["avg_leaves"].append(sum(leaves) / len(leaves))
        result["total_splits"].append(sum(splits))
        result["num_trees"].append(len(log.trees))

    return result


def compute_leaf_distribution(observer_logs: List[Any]) -> Dict[str, List]:
    """Return every leaf's output value and sample count, over all trees and iterations.

    Use it to inspect the distribution of leaf outputs (e.g. how large the
    updates are) or how many samples leaves hold. `boostwatch.get_leaf_distribution`
    returns the same dict.

    Args:
        observer_logs: A list of `IterationLog` objects, e.g. from
            `observer.get_logs()`. Entries without a `trees` attribute
            (legacy dicts) are skipped.

    Returns:
        A dict with two lists of equal length, one entry per leaf, ordered by
        iteration, then tree, then leaf:

        - `"leaf_values"` (`List[float]`): `LeafInfo.leaf_value` of each leaf.
        - `"leaf_counts"` (`List[int]`): `LeafInfo.leaf_count` of each leaf.

        See `LeafInfo` for what the values and counts mean per framework;
        notably, CatBoost multiclass values are mean absolute values and its
        counts are all 0, and XGBoost counts are rounded Hessian sums. Empty
        input gives two empty lists.

    Examples:
        ```python
        import numpy as np
        from boostwatch.analysis.tree_analysis import compute_leaf_distribution

        dist = compute_leaf_distribution(observer.get_logs())
        print(np.percentile(dist["leaf_values"], [5, 50, 95]))
        ```
    """
    leaf_values: List[float] = []
    leaf_counts: List[int] = []

    for log in observer_logs:
        if not hasattr(log, "trees"):
            continue
        for tree in log.trees:
            for leaf in tree.leaves:
                leaf_values.append(leaf.leaf_value)
                leaf_counts.append(leaf.leaf_count)

    return {"leaf_values": leaf_values, "leaf_counts": leaf_counts}


def compute_split_depth_distribution(observer_logs: List[Any]) -> Dict[int, int]:
    """Return how many splits occur at each tree depth, over all trees and iterations.

    Use it to see whether the model's splitting is concentrated near the root
    or spread through deep trees. `boostwatch.get_split_depth_distribution`
    returns the same counts as a DataFrame with columns `depth` and
    `split_count`.

    Args:
        observer_logs: A list of `IterationLog` objects, e.g. from
            `observer.get_logs()`. Entries without a `trees` attribute
            (legacy dicts) are skipped.

    Returns:
        A dict mapping depth (`int`, 0 = root, see `SplitInfo.depth`) to the
        number of splits at that depth (`int`). Only depths with at least one
        split appear, in order of first appearance (not necessarily sorted).
        Empty input gives `{}`. For CatBoost each depth gets exactly one
        split per tree, since its trees are oblivious.

    Examples:
        ```python
        from boostwatch.analysis.tree_analysis import compute_split_depth_distribution

        dist = compute_split_depth_distribution(observer.get_logs())
        for depth in sorted(dist):
            print(depth, dist[depth])
        ```
    """
    distribution: Dict[int, int] = {}

    for log in observer_logs:
        if not hasattr(log, "trees"):
            continue
        for tree in log.trees:
            for split in tree.splits:
                depth = split.depth
                distribution[depth] = distribution.get(depth, 0) + 1

    return distribution
