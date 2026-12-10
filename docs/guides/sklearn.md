# sklearn GradientBoosting

Covers `sklearn.ensemble.GradientBoostingClassifier` and
`GradientBoostingRegressor`. They need only the core install.
`HistGradientBoostingClassifier` / `HistGradientBoostingRegressor` are not
supported yet: `watch()` raises `ValueError` for them.

## Integration style

sklearn's gradient boosting has no training callbacks, so the observer trains
the model for you: call `observer.fit(X, y)` instead of `model.fit(X, y)`.
The observer keeps the model you passed to `watch()`, trains it with a single,
normal `model.fit(X, y)` call, and then logs every fitted stage from
`model.estimators_`.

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

Extra keyword arguments to `observer.fit` go to `model.fit`, for example
`observer.fit(X_train, y_train, sample_weight=w)`.

## Caveats

### How training works

`observer.fit` calls `model.fit(X, y, **kwargs)` once without changing any of
the model's parameters, so the fitted model is exactly the one a plain `fit()`
would give. It then builds one `IterationLog` per fitted stage, so the logs
hold `model.n_estimators_` iterations.

- **Early stopping** works as usual: with `n_iter_no_change` set, training
  stops when the validation loss stops improving, and the logs cover only the
  stages that were fitted.
- **Parameters** are read when `observer.fit` runs, not when you call
  `watch()`, so `model.set_params(n_estimators=...)` after `watch()` is
  honoured.
- **`warm_start=True`**, if you set it, keeps sklearn's semantics: raise
  `n_estimators` and call `observer.fit` again to continue training. The logs
  are rebuilt from the model, so they then cover all of its stages, the
  earlier ones included.

### Multiclass

sklearn fits one regression tree per class per round for multiclass problems
(and a single tree for binary classification and regression), so `num_trees`
is the number of classes for multiclass.

### Metrics

sklearn takes no eval set, but it records some per-stage losses, which the
observer copies into `IterationLog.metrics`:

| Key | sklearn attribute | When |
|---|---|---|
| `"train-loss"` | `train_score_` | Always. The loss on the training data, or on the in-bag sample when `subsample < 1`. |
| `"oob-loss"` | `oob_scores_` | `subsample < 1`, scikit-learn 1.3 and later. The out-of-bag loss. |

Both are losses, so `plot_learning_curve` and the "Eval Metrics" panel of
`plot_summary` can draw them on one axis. `oob_improvement_` (the per-stage
improvement in out-of-bag loss) is not logged, because it is on a different
scale; it remains available as `model.oob_improvement_` on the fitted model.

sklearn does not store the validation loss it uses for early stopping. For
scores on held-out data, use `model.staged_predict` or
`model.staged_predict_proba`.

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
