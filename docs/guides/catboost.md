# CatBoost

## Integration style

CatBoost's training callbacks report metrics but not the trees, so boostwatch
works in two steps:

1. **During training**, `observer.callbacks()` returns a callback that logs one
   `IterationLog` per iteration with the evaluation metrics. These logs have no
   trees yet (`num_trees == 0`).
2. **After training**, `observer.finalize(model)` reads the tree structure from
   the fitted model and fills in each log's trees.

**Always call `finalize()` after `fit()`.** Without it you get the learning
curve but no splits, leaves or feature statistics.

`watch(model)` returns a
[`CatBoostObserver`](../api/integrations.md#boostwatch.integrations.catboost.CatBoostObserver).

## Full example

```python
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from boostwatch import watch, get_feature_stats

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

model = CatBoostClassifier(iterations=100, depth=4, verbose=0, allow_writing_files=False)
observer = watch(model, feature_names=list(X.columns))

model.fit(X_train, y_train, eval_set=(X_test, y_test), callbacks=observer.callbacks())
observer.finalize(model)   # back-fill tree structure from the fitted model

logs = observer.get_logs()
print(logs[0].metrics)               # {'learn-Logloss': ..., 'validation-Logloss': ...}
print(logs[0].trees[0].depth)        # 4: CatBoost trees are symmetric
print(get_feature_stats(logs, feature_names=list(X.columns)).head())

observer.plot_summary()
plt.show()
```

`allow_writing_files=False` stops CatBoost from creating a `catboost_info/`
folder; it is optional.

## Metrics

Metric keys are `"<dataset>-<metric>"` as CatBoost names them, for example
`learn-Logloss` and `validation-Logloss`.

`IterationLog.iteration` uses CatBoost's own numbering, which starts at 1
(the other frameworks start at 0).

## Caveats

### Symmetric trees

CatBoost grows oblivious (symmetric) trees: every node at the same depth splits
on the same feature and threshold. boostwatch records **one `SplitInfo` per
level**, so a depth-`d` tree has `d` splits and `2**d` leaves. Split counts are
therefore not directly comparable with LightGBM or XGBoost, where a depth-`d`
tree can have up to `2**d - 1` splits. Thresholds are CatBoost's border
values.

### Gain is a proxy

CatBoost does not expose per-split gain. `finalize()` sets every split's
`gain` to the feature's global importance
(`model.get_feature_importance()`, PredictionValuesChange) divided by the
number of splits on that feature. So `total_gain` per feature equals its
global importance (the values sum to about 100), and `avg_gain` is that
importance divided by the feature's split count. The values are not loss
reductions, and every split on a feature has the same gain. See
[what gain means per framework](../concepts/log-format.md#what-gain-means).

### Multiclass leaf values and counts

A multiclass model with K classes stores K values per leaf, while `LeafInfo`
holds one float. For these models:

- `leaf_value` is the **mean absolute value** across the K dimensions. It is
  non-negative and not comparable with the signed leaf values of binary or
  regression models.
- `leaf_count` is **0**, because CatBoost cannot report per-leaf sample counts
  for multi-dimensional models.
- `finalize()` emits **one `UserWarning` per call** saying so.

Binary classification and regression are unaffected: leaf values are signed
and leaf counts are the sample weights at each leaf. Each iteration has one
tree (`num_trees == 1`) for every loss, including multiclass.

### Continued training with `init_model`

When you continue training with `model.fit(..., init_model=previous)`, the
fitted model holds the previous trees plus the new ones, but the logs only
cover the new iterations. `finalize()` aligns the logs with the **last** trees
of the model, so each log gets the tree trained in that iteration:

```python
from catboost import CatBoostClassifier
from sklearn.datasets import load_breast_cancer
from boostwatch import watch

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
kwargs = dict(depth=3, verbose=0, allow_writing_files=False, random_seed=0)

first = CatBoostClassifier(iterations=6, **kwargs)
first.fit(X, y)

model = CatBoostClassifier(iterations=4, **kwargs)
observer = watch(model, feature_names=list(X.columns))
model.fit(X, y, init_model=first, callbacks=observer.callbacks())
observer.finalize(model)

print(model.tree_count_, len(observer.get_logs()))   # 10 4
```

CatBoost numbers the iterations of each `fit()` call from 1, so with CatBoost
continuation starts a new run: reusing an observer replaces its logs rather
than appending (unlike LightGBM and XGBoost).

With `use_best_model=True` the fitted model can hold fewer trees than there
are logs; the later logs then have no trees.

### Refitting replaces the logs

Fitting again with the same observer **replaces** its logs, so they always
describe the latest run. Call `finalize()` after every fit.
