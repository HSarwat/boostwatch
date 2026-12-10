# Log format

Every observer, whatever the framework, records the same data structure.
`observer.get_logs()` returns a list of `IterationLog` objects, one per
boosting iteration, in training order. The classes are plain dataclasses
defined in [`boostwatch.core.log_schema`](../api/log-schema.md).

```text
IterationLog          one boosting round
├── metrics           {"<dataset>-<metric>": value}
└── trees: [TreeLog]  every tree added in the round
    ├── splits: [SplitInfo]   one per internal node
    └── leaves: [LeafInfo]    one per leaf
```

## Walking the logs

```python
import xgboost as xgb
from sklearn.datasets import load_iris
from boostwatch import watch

X, y = load_iris(return_X_y=True, as_frame=True)
model = xgb.XGBClassifier(n_estimators=10, max_depth=3)
observer = watch(model, feature_names=list(X.columns))
model.set_params(callbacks=observer.callbacks())
model.fit(X, y, eval_set=[(X, y)], verbose=False)

for log in observer.get_logs()[:2]:
    print(log.iteration, log.framework, log.num_trees, log.metrics)
    for tree in log.trees:
        print("  tree", tree.tree_index, "depth", tree.depth, "leaves", tree.num_leaves)
        for split in tree.splits:
            print("    depth", split.depth, split.feature_name, "<", split.threshold,
                  "gain", round(split.gain, 3))
        for leaf in tree.leaves:
            print("    leaf", leaf.leaf_index, round(leaf.leaf_value, 4), leaf.leaf_count)
```

The logs are ordinary dataclasses, so `dataclasses.asdict(log)` turns one into
nested dicts and lists, ready for `json.dumps` or a DataFrame.

## `IterationLog`

One boosting round.

| Field | Type | Meaning |
|---|---|---|
| `iteration` | `int` | Round number, starting at 0 (at 1 for CatBoost, which reports its own numbering). For continued training with LightGBM and XGBoost it carries on from the existing model's round count. |
| `framework` | `str` | `"lightgbm"`, `"xgboost"`, `"catboost"`, `"ngboost"` or `"sklearn"`. |
| `num_trees` | `int` | Number of trees added in this round; equal to `len(trees)`. |
| `trees` | `list[TreeLog]` | The trees added in this round. |
| `metrics` | `dict[str, float]` | Evaluation metrics reported by the framework for this round, keyed `"<dataset>-<metric>"`. For sklearn, the per-stage losses sklearn records: `"train-loss"`, plus `"oob-loss"` when `subsample < 1` (scikit-learn 1.3 and later). Empty for NGBoost, and for the other frameworks when no eval set is given. |

`num_trees` per framework:

| Framework | Trees per round |
|---|---|
| LightGBM | 1, or one per class for multiclass. With `lgb.cv`, that times the number of folds. |
| XGBoost | 1, or one per class for multiclass, times `num_parallel_tree`. |
| CatBoost | 0 until `finalize()` is called, then 1 (including multiclass). |
| NGBoost | One per distribution parameter (2 for `Normal`, 1 for `Bernoulli`). |
| sklearn | 1, or one per class for multiclass. |

## `TreeLog`

One decision tree.

| Field | Type | Meaning |
|---|---|---|
| `tree_index` | `int` | Position of the tree within its round, starting at 0. For multiclass this is the class index; for NGBoost the distribution parameter index; for `lgb.cv` trees run fold by fold. |
| `num_leaves` | `int` | Number of leaves. |
| `depth` | `int` | Depth of the tree: the number of split levels from the root to the deepest leaf. A single-leaf tree has depth 0. |
| `splits` | `list[SplitInfo]` | The internal (split) nodes. |
| `leaves` | `list[LeafInfo]` | The leaves. |

## `SplitInfo`

One split (internal node).

| Field | Type | Meaning |
|---|---|---|
| `feature_index` | `int` | Column index of the split feature in the training data. `-1` if the framework's feature reference could not be parsed; stats, charts and exports label it `(unknown)`, never with a real feature's name. |
| `threshold` | `float` | Split threshold. For CatBoost, the border value of the feature quantization. |
| `gain` | `float` | Split importance; framework-specific, see [below](#what-gain-means). |
| `depth` | `int` | Depth of the node, with the root at 0. |
| `feature_name` | `str` or `None` | Feature name, when you passed `feature_names` to `watch()` or the framework knows the column names. |

## `LeafInfo`

One leaf.

| Field | Type | Meaning |
|---|---|---|
| `leaf_index` | `int` | Index of the leaf in the tree. Consecutive from 0, except for XGBoost, where it is the node id. |
| `leaf_value` | `float` | The leaf's raw output as the framework stores it, before any link function. LightGBM and XGBoost store it already scaled by the learning rate; sklearn and NGBoost do not. For CatBoost multiclass, the mean absolute value across classes. |
| `leaf_count` | `int` | Training samples reaching the leaf. For XGBoost, the cover (sum of Hessians); for CatBoost multiclass, 0. |

## What gain means

`SplitInfo.gain` is always "how much this split helped", but each framework
measures it differently, so **compare gains within a framework, not across
frameworks**. Rankings of features by gain are comparable; absolute values are
not.

| Framework | `gain` is | Source |
|---|---|---|
| LightGBM | Reduction in the training loss from the split | `split_gain` in `Booster.dump_model()` |
| XGBoost | Reduction in the training loss from the split (the `gain` statistic) | `gain` in `get_dump(dump_format="json", with_stats=True)` |
| CatBoost | A **proxy**: the feature's global importance (PredictionValuesChange) divided by the number of splits on that feature. Every split on a feature gets the same value. | `get_feature_importance()` |
| NGBoost | Weighted impurity reduction of the base learner's split: `n_node * impurity(node) - n_left * impurity(left) - n_right * impurity(right)` | sklearn `tree_` of each base learner |
| sklearn | Weighted impurity reduction, as for NGBoost | sklearn `tree_` of each regression tree |

Per-feature totals and averages (`get_feature_stats`, `observer.feature_stats()`)
sum and average these values. For CatBoost, a feature's `total_gain` therefore
equals its global importance, and its `avg_gain` is that importance divided by
its split count.

## Reference

The dataclasses, generated from the source:

::: boostwatch.core.log_schema.IterationLog
    options:
      heading_level: 3

::: boostwatch.core.log_schema.TreeLog
    options:
      heading_level: 3

::: boostwatch.core.log_schema.SplitInfo
    options:
      heading_level: 3

::: boostwatch.core.log_schema.LeafInfo
    options:
      heading_level: 3
