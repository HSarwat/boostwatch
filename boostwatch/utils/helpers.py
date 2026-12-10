"""Tree parsers that turn each framework's tree format into `SplitInfo` / `LeafInfo` lists.

These are the lower-level building blocks the observers use. You only need
them to parse trees yourself, e.g. from a model trained without an observer.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from ..core.log_schema import LeafInfo, SplitInfo


# ---------------------------------------------------------------------------
# LightGBM
# ---------------------------------------------------------------------------

def traverse_lgb_tree(
    node: dict,
    depth: int = 0,
    leaf_counter: Optional[List[int]] = None,
    feature_names: Optional[List[str]] = None,
) -> Tuple[List[SplitInfo], List[LeafInfo]]:
    """Parse one LightGBM tree from `Booster.dump_model()` into splits and leaves.

    Walks the tree depth-first, left child before right. Used by
    `LightGBMObserver`; call it yourself to parse a booster trained without
    an observer.

    Args:
        node: A tree node dict; pass the root,
            `booster.dump_model()["tree_info"][i]["tree_structure"]`. Split
            nodes have `split_feature`, `threshold`, `split_gain`,
            `left_child` and `right_child`; leaves have `leaf_value` and
            usually `leaf_count`.
        depth: Depth of `node`, written to `SplitInfo.depth`. Leave at 0 for
            the root; the recursion increments it.
        leaf_counter: A one-element list holding the next leaf index, shared
            across the recursion so leaves are numbered `0, 1, 2, ...` in
            depth-first order. `None` starts a new counter at 0. Note this
            is not LightGBM's own `leaf_index` numbering.
        feature_names: Feature names indexed by feature column, used for
            `SplitInfo.feature_name` when the node has no
            `split_feature_name` (LightGBM's dump keeps names only at the
            top level, `dump_model()["feature_names"]`). `None` leaves names
            as `None`.

    Returns:
        A tuple `(splits, leaves)`: a list of `SplitInfo` in depth-first
        pre-order (with `gain` = `split_gain`, missing fields as 0.0), and a
        list of `LeafInfo` in depth-first order (`leaf_count` 0 when the dump
        omits it). A root that is a leaf gives `([], [one LeafInfo])`.

    Examples:
        ```python
        from boostwatch.utils.helpers import compute_max_depth, traverse_lgb_tree

        dump = booster.dump_model()
        root = dump["tree_info"][0]["tree_structure"]
        splits, leaves = traverse_lgb_tree(root, feature_names=dump["feature_names"])
        print(len(leaves), compute_max_depth(splits))
        ```
    """
    if leaf_counter is None:
        leaf_counter = [0]

    splits: List[SplitInfo] = []
    leaves: List[LeafInfo] = []

    if "split_feature" in node:
        feat_idx = node["split_feature"]
        feat_name = node.get("split_feature_name")
        if not feat_name and feature_names and 0 <= feat_idx < len(feature_names):
            feat_name = feature_names[feat_idx]
        splits.append(SplitInfo(
            feature_index=feat_idx,
            feature_name=feat_name,
            threshold=float(node.get("threshold", 0.0)),
            gain=float(node.get("split_gain", 0.0)),
            depth=depth,
        ))
        left_splits, left_leaves = traverse_lgb_tree(
            node["left_child"], depth + 1, leaf_counter, feature_names
        )
        right_splits, right_leaves = traverse_lgb_tree(
            node["right_child"], depth + 1, leaf_counter, feature_names
        )
        splits.extend(left_splits)
        splits.extend(right_splits)
        leaves.extend(left_leaves)
        leaves.extend(right_leaves)
    else:
        # Leaf node
        idx = leaf_counter[0]
        leaf_counter[0] += 1
        leaves.append(LeafInfo(
            leaf_index=idx,
            leaf_value=float(node.get("leaf_value", 0.0)),
            leaf_count=int(node.get("leaf_count", 0)),
        ))

    return splits, leaves


# ---------------------------------------------------------------------------
# XGBoost
# ---------------------------------------------------------------------------

def parse_xgb_tree_json(
    node: dict,
    feature_names: Optional[List[str]] = None,
) -> Tuple[List[SplitInfo], List[LeafInfo]]:
    """Parse one XGBoost tree from `Booster.get_dump(dump_format="json")` into splits and leaves.

    Used by `XGBoostObserver`. Dump with `with_stats=True`: without it the
    nodes lack `gain` and `cover`, so gains and leaf counts come out as 0
    (xgboost >= 3 omits them by default).

    A split node's `split` field is `"f<index>"` when XGBoost has no feature
    names (numpy input) or the column name (DataFrame input). Names are
    resolved through `feature_names` first, then `"f<index>"` is parsed.

    Args:
        node: The tree's root node dict, i.e. `json.loads(dump[i])`. Split
            nodes have `nodeid`, `depth`, `split`, `split_condition`,
            `gain`, `cover` and `children`; leaves have `nodeid`, `leaf` and
            (with stats) `cover`.
        feature_names: Ordered feature names used in training. Needed to map
            column-name `split` values to an index; also used to name
            `"f<index>"` features. `None` gives `feature_name=None` for
            `"f<index>"` features.

    Returns:
        A tuple `(splits, leaves)`: a list of `SplitInfo` in depth-first
        pre-order (`threshold` = `split_condition`, `gain` = `gain`,
        `depth` = the dump's `depth`), and a list of `LeafInfo` with
        `leaf_index` = the leaf's `nodeid`, `leaf_value` = `leaf` and
        `leaf_count` = `cover` rounded to an int (a Hessian sum, equal to the
        sample count only for squared-error loss). A `split` value that is
        neither a known name nor `"f<index>"` gives `feature_index=-1` and
        keeps the raw string as `feature_name`.

    Examples:
        ```python
        import json
        from boostwatch.utils.helpers import parse_xgb_tree_json

        dump = booster.get_dump(dump_format="json", with_stats=True)
        splits, leaves = parse_xgb_tree_json(json.loads(dump[0]), feature_names=booster.feature_names)
        ```
    """
    name_to_idx: dict = (
        {name: idx for idx, name in enumerate(feature_names)}
        if feature_names else {}
    )

    splits: List[SplitInfo] = []
    leaves: List[LeafInfo] = []

    def _traverse(n: dict) -> None:
        if "children" in n:
            # Split field is "f<index>" for numpy input or a column name for DataFrame input
            feature_str = n.get("split", "")
            if feature_str in name_to_idx:
                # Named feature from DataFrame training
                feature_index = name_to_idx[feature_str]
                feature_name: Optional[str] = feature_str
            else:
                try:
                    feature_index = int(feature_str.lstrip("f"))
                    feature_name = (
                        feature_names[feature_index]
                        if feature_names and 0 <= feature_index < len(feature_names)
                        else None
                    )
                except (ValueError, AttributeError):
                    feature_index = -1
                    feature_name = feature_str or None

            splits.append(SplitInfo(
                feature_index=feature_index,
                feature_name=feature_name,
                threshold=float(n.get("split_condition", 0.0)),
                gain=float(n.get("gain", 0.0)),
                depth=int(n.get("depth", 0)),
            ))
            for child in n["children"]:
                _traverse(child)
        else:
            # Leaf node.  cover = sum of Hessians of samples at this leaf.
            # Equals sample count only for squared-error loss (Hessian=1 per sample);
            # for other objectives (logistic, Poisson, etc.) it is not an integer count.
            leaves.append(LeafInfo(
                leaf_index=int(n.get("nodeid", 0)),
                leaf_value=float(n.get("leaf", 0.0)),
                leaf_count=int(round(float(n.get("cover", 0)))),
            ))

    _traverse(node)
    return splits, leaves


# ---------------------------------------------------------------------------
# sklearn / NGBoost (both use DecisionTreeRegressor internally)
# ---------------------------------------------------------------------------

def parse_sklearn_tree(
    tree_,
    feature_names: Optional[List[str]] = None,
) -> Tuple[List[SplitInfo], List[LeafInfo]]:
    """Parse a fitted sklearn tree (`estimator.tree_`) into splits and leaves.

    Used by `SklearnGBTObserver` and `NGBoostObserver`, whose base learners
    are `DecisionTreeRegressor`s. Walks the tree depth-first, left before
    right.

    Args:
        tree_: The low-level `sklearn.tree._tree.Tree` of a fitted tree, i.e.
            `DecisionTreeRegressor(...).fit(...).tree_` or
            `gbt.estimators_[i, k].tree_`. Any object with `children_left`,
            `children_right`, `feature`, `threshold`, `impurity`,
            `n_node_samples` and `value` arrays works.
        feature_names: Feature names indexed by feature column, used for
            `SplitInfo.feature_name`. `None` leaves names as `None`.

    Returns:
        A tuple `(splits, leaves)`: a list of `SplitInfo` in depth-first
        pre-order, with `gain` = the weighted impurity decrease
        `n_node * impurity(node) - n_left * impurity(left) - n_right * impurity(right)`
        (unweighted sample counts, so it ranks features like
        `feature_importances_` when no `sample_weight` is used), and a list
        of `LeafInfo` numbered `0, 1, 2, ...` in depth-first order, with
        `leaf_value` = the first output value of the node and `leaf_count` =
        `n_node_samples`. A single-leaf tree gives `([], [one LeafInfo])`.

    Examples:
        ```python
        from sklearn.tree import DecisionTreeRegressor
        from boostwatch.utils.helpers import parse_sklearn_tree

        tree = DecisionTreeRegressor(max_depth=3).fit(X, y)
        splits, leaves = parse_sklearn_tree(tree.tree_, list(X.columns))
        ```
    """
    TREE_LEAF = -1  # sklearn sentinel value for leaves

    splits: List[SplitInfo] = []
    leaves: List[LeafInfo] = []
    leaf_counter = [0]

    def _traverse(node_id: int, depth: int) -> None:
        left = tree_.children_left[node_id]
        right = tree_.children_right[node_id]

        if left == TREE_LEAF:
            leaves.append(LeafInfo(
                leaf_index=leaf_counter[0],
                leaf_value=float(tree_.value[node_id].flat[0]),
                leaf_count=int(tree_.n_node_samples[node_id]),
            ))
            leaf_counter[0] += 1
        else:
            feat_idx = int(tree_.feature[node_id])
            feat_name = (
                feature_names[feat_idx]
                if feature_names and 0 <= feat_idx < len(feature_names)
                else None
            )
            # Weighted impurity reduction: the actual gain from this split.
            # This is proportional to sklearn's feature_importances_ and gives
            # correct relative rankings across features.
            # Using raw tree_.impurity[node_id] would give node impurity, not
            # the reduction, which produces wrong feature rankings.
            n_node = tree_.n_node_samples[node_id]
            n_left = tree_.n_node_samples[left]
            n_right = tree_.n_node_samples[right]
            gain = (n_node * tree_.impurity[node_id]
                    - n_left * tree_.impurity[left]
                    - n_right * tree_.impurity[right])
            splits.append(SplitInfo(
                feature_index=feat_idx,
                feature_name=feat_name,
                threshold=float(tree_.threshold[node_id]),
                gain=float(gain),
                depth=depth,
            ))
            _traverse(left, depth + 1)
            _traverse(right, depth + 1)

    _traverse(0, 0)
    return splits, leaves


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

def compute_max_depth(splits: List[SplitInfo]) -> int:
    """Return a tree's depth (edges from root to deepest leaf) from its splits.

    Split depths count from 0 at the root, so the deepest leaf is one level
    below the deepest split: the result is `max(split.depth) + 1`. This is
    the value observers store in `TreeLog.depth`.

    Args:
        splits: All `SplitInfo` objects of one tree, as returned by the
            parsers in this module.

    Returns:
        The tree depth as an int; 0 for an empty list (a single-leaf tree).

    Examples:
        ```python
        from boostwatch.core.log_schema import SplitInfo
        from boostwatch.utils.helpers import compute_max_depth

        compute_max_depth([SplitInfo(0, 0.5, 1.0, depth=0), SplitInfo(1, 0.2, 0.4, depth=1)])  # 2
        ```
    """
    if not splits:
        return 0
    return max(s.depth for s in splits) + 1
