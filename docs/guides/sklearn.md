# sklearn GradientBoosting

Covers `sklearn.ensemble.GradientBoostingClassifier` and
`GradientBoostingRegressor`. They need only the core install.

## Integration style

sklearn's gradient boosting has no training callbacks, so the observer trains
the model for you: call `observer.fit(X, y)` instead of `model.fit(X, y)`.
The observer keeps the model you passed to `watch()` and trains it one round at
a time with `warm_start=True`, recording the new trees after each round.

`observer.callbacks()` raises `NotImplementedError` for sklearn.

`watch(model)` returns a
[`SklearnGBTObserver`](../api/integrations.md#boostwatch.integrations.sklearn_gbt.SklearnGBTObserver).
Note the signature difference from NGBoost: sklearn's `observer.fit(X, y)`
does not take the model, because the observer already holds it.

## Full example

```python
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

from boostwatch import watch, get_feature_stats, get_tree_stats

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

model = GradientBoostingClassifier(n_estimators=100, max_depth=3)
observer = watch(model, feature_names=list(X.columns))

observer.fit(X_train, y_train)          # trains the model

logs = observer.get_logs()
print(len(logs))                        # 100
print(get_feature_stats(logs, feature_names=list(X.columns)).head())
print(get_tree_stats(logs)["avg_leaves"][:5])

# The fitted model is available as observer.model (the same object as model)
print(observer.model.score(X_test, y_test))

observer.plot_summary()
plt.show()
```

Extra keyword arguments to `observer.fit` go to every `model.fit` call, for
example `observer.fit(X_train, y_train, sample_weight=w)`.

## Caveats

### How training works

`observer.fit` sets `n_estimators=1` and `warm_start=False` for the first
round, so a refit starts from scratch, then switches to `warm_start=True` and
raises `n_estimators` by one per round. When it finishes, or if training
raises, it restores the model's original `n_estimators` and `warm_start`.
The resulting model is the same as a normal `fit()`, but the many small
`fit()` calls add some overhead.

The target number of rounds is read from `model.n_estimators` when you call
`watch()`. Set `n_estimators` before calling `watch()`; changing it afterwards
has no effect on the observer.

### Multiclass

sklearn fits one regression tree per class per round for multiclass problems
(and a single tree for binary classification and regression), so `num_trees`
is the number of classes for multiclass.

### No metrics

sklearn does not report evaluation metrics during training, so
`IterationLog.metrics` is always empty and the learning-curve chart has
nothing to plot. Compute staged scores yourself if you need them, for example
with `model.staged_predict`.

### Gain and leaves

`gain` is the split's weighted impurity reduction:
`n_node * impurity(node) - n_left * impurity(left) - n_right * impurity(right)`,
using the training sample counts in each node. Without `subsample` or
sample weights, the total per feature is proportional to sklearn's
`feature_importances_`, so the feature rankings match.

`leaf_value` is the tree's raw output for the leaf, before the learning rate is
applied; `leaf_count` is the number of training samples in the leaf.

### Refitting replaces the logs

Calling `observer.fit` again replaces the logs, so they always describe the
latest run.
