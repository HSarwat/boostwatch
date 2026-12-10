"""Unified log schema shared by every boostwatch observer.

Every observer, whatever the framework, records training as a list of
`IterationLog` objects, one per boosting round. Each holds one `TreeLog`
per tree grown in that round, and each tree holds its `SplitInfo` (internal
nodes) and `LeafInfo` (leaves). The analysis, chart, export and report
functions all consume this format, so they work the same for every
framework.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class SplitInfo:
    """Describe one internal (split) node of a decision tree.

    Observers create these while parsing trees; you normally read them from
    `TreeLog.splits` rather than construct them yourself.

    Attributes:
        feature_index: Zero-based column index of the feature the node splits
            on, in the column order of the training data. For NGBoost with
            `col_sample < 1` it is already mapped back from the sub-sampled
            columns to the original column. It is `-1` when the framework's
            feature reference could not be parsed (possible for XGBoost when
            the dump names a feature that is not in `feature_names`, and for
            CatBoost on an unparseable split description).
        threshold: Split threshold on that feature, in the feature's raw
            units. LightGBM and sklearn/NGBoost send samples with
            `value <= threshold` left; XGBoost sends `value < threshold`
            left; for CatBoost it is the border value of the oblivious-tree
            level. `0.0` if the framework did not report one.
        gain: The split's importance, whose meaning depends on the framework:

            - **LightGBM:** `split_gain` from `dump_model()`, the reduction
              in training loss from this split.
            - **XGBoost:** `gain` from `get_dump(with_stats=True)`, the
              reduction in training loss from this split.
            - **sklearn GBT / NGBoost:** weighted impurity decrease,
              `n_node * impurity(node) - n_left * impurity(left) - n_right * impurity(right)`
              with unweighted sample counts. NGBoost trees are fit to natural
              gradients, so the scale is not comparable with sklearn's.
            - **CatBoost:** not a per-split quantity. CatBoost does not expose
              split gains, so every split on a feature gets
              `get_feature_importance()[feature] / n_splits_on_feature`
              (PredictionValuesChange divided evenly over the feature's
              splits). Summed per feature this recovers the global
              importance (which sums to 100 over all features).

            Gains are comparable within one framework and one model, not
            across frameworks.
        depth: Depth of the node, `0` for the root. For CatBoost this is the
            level of the oblivious tree (each level has a single split).
        feature_name: Human-readable feature name, or `None` if unknown. Taken
            from the observer's `feature_names` when given, otherwise from
            whatever the framework stored (LightGBM falls back to
            `"Column_<i>"`, CatBoost to `"<i>"`, XGBoost to the DataFrame
            column name; sklearn and NGBoost give `None`).
    """

    feature_index: int
    threshold: float
    gain: float
    depth: int
    feature_name: Optional[str] = None


@dataclass
class LeafInfo:
    """Describe one leaf of a decision tree.

    Observers create these while parsing trees; you normally read them from
    `TreeLog.leaves`.

    Attributes:
        leaf_index: Identifier of the leaf within its tree. LightGBM, sklearn
            GBT and NGBoost number leaves `0, 1, 2, ...` in depth-first,
            left-to-right order; for LightGBM this is **not** LightGBM's own
            leaf numbering (as returned by `predict(pred_leaf=True)`).
            XGBoost uses the leaf's `nodeid` from the dump, so the numbers are
            unique but not contiguous, and match XGBoost's `pred_leaf` output.
            CatBoost uses the leaf's position `0 .. 2**depth - 1` in the
            oblivious tree, matching `calc_leaf_indexes()`.
        leaf_value: The leaf's raw output (the value added to the prediction
            margin, before the learning rate for sklearn GBT and NGBoost and
            after it for LightGBM, XGBoost and CatBoost). For **CatBoost
            multiclass** (or any model with K > 1 values per leaf) it is the
            mean absolute value over the K values, which is non-negative and
            not comparable with signed single-output values; it is `0.0` if
            CatBoost's leaf values could not be read.
        leaf_count: Number of training samples that reach the leaf, with
            framework-specific caveats:

            - **LightGBM:** `leaf_count` from `dump_model()` (samples in the
              bagged subset when bagging is on); `0` if the dump omits it.
            - **XGBoost:** the leaf's `cover` (sum of Hessians) rounded to an
              int. It equals the sample count only for squared-error loss;
              for logistic and similar objectives it is smaller and can round
              to `0`.
            - **sklearn GBT / NGBoost:** `tree_.n_node_samples` (samples the
              tree was fit on, after any `subsample`).
            - **CatBoost:** the rounded sum of sample weights per leaf from
              CatBoost's leaf weights. It is `0` for leaves no sample
              reaches, and always `0` for **multiclass** models, for which
              CatBoost cannot report per-leaf counts.
    """

    leaf_index: int
    leaf_value: float
    leaf_count: int  # number of training samples reaching this leaf


@dataclass
class TreeLog:
    """Describe one decision tree grown during a boosting iteration.

    Attributes:
        tree_index: Position of the tree within its iteration, starting at 0.
            For multiclass LightGBM, XGBoost and sklearn GBT this is the class
            index; for NGBoost it is the index of the distribution parameter
            (e.g. 0 = loc, 1 = scale for `Normal`). With `lgb.cv` it runs
            fold by fold: fold 0's trees first, then fold 1's, and so on.
            CatBoost always has a single tree, index 0.
        num_leaves: Number of leaves in the tree.
        depth: Maximum depth of the tree: the number of edges from the root
            to the deepest leaf, i.e. the deepest `SplitInfo.depth` plus one.
            `0` for a tree that is a single leaf. For CatBoost it is the
            number of oblivious-tree levels.
        splits: Every split node of the tree. LightGBM, sklearn GBT, NGBoost
            and XGBoost list them in depth-first pre-order (root first);
            CatBoost lists one per level, root level first.
        leaves: Every leaf of the tree, as `LeafInfo` objects.
    """

    tree_index: int
    num_leaves: int
    depth: int  # max depth of the tree
    splits: List[SplitInfo] = field(default_factory=list)
    leaves: List[LeafInfo] = field(default_factory=list)


@dataclass
class IterationLog:
    """Record one boosting iteration (round): its trees and its eval metrics.

    An observer's `get_logs()` returns a list of these, in training order.

    Attributes:
        iteration: The boosting round number as the framework reports it.
            Zero-based for LightGBM, XGBoost, NGBoost and sklearn GBT, but
            **one-based for CatBoost** (CatBoost's own `info.iteration`).
            When LightGBM (`init_model=`) or XGBoost (`xgb_model=`) training
            continues an existing model, the number continues from the
            existing rounds rather than restarting at 0.
        framework: Which observer produced the log: one of `"lightgbm"`,
            `"xgboost"`, `"catboost"`, `"ngboost"` or `"sklearn"`.
        num_trees: Number of trees in `trees`. 1 for regression and binary
            classification; one per class for multiclass LightGBM, XGBoost
            and sklearn GBT; one per distribution parameter for NGBoost;
            `nfold` times that for `lgb.cv`. For CatBoost it is 0 until
            `CatBoostObserver.finalize()` has run, then 1.
        trees: The trees grown in this iteration, as `TreeLog` objects. Empty
            for CatBoost before `finalize()`.
        metrics: Evaluation metrics after this round, keyed
            `"<dataset>-<metric>"` with the latest float value, e.g.
            `"training-binary_logloss"` or `"valid-auc"` (LightGBM),
            `"validation_0-logloss"` (XGBoost), `"learn-Logloss"` or
            `"validation-Logloss"` (CatBoost). Only datasets the framework
            evaluates appear (e.g. those in `eval_set`). sklearn GBT logs the
            per-stage losses sklearn records: `"train-loss"`, plus
            `"oob-loss"` when `subsample < 1` (scikit-learn 1.3 and later).
            Always empty for NGBoost. For `lgb.cv` these are the fold means.
    """

    iteration: int
    framework: str  # "lightgbm", "xgboost", "catboost", "ngboost", "sklearn"
    num_trees: int  # >1 for multi-class (one tree per class per round)
    trees: List[TreeLog] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
