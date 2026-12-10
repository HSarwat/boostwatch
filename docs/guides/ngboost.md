# NGBoost

## Integration style

NGBoost has no training callbacks, so the observer trains the model for you:
call `observer.fit(model, X, y)` instead of `model.fit(X, y)`. It calls
`model.fit(X, y, **kwargs)` and then reads every iteration's base learners
from the fitted model (`model.base_models`, or `model.learners` in older
NGBoost versions).

`observer.callbacks()` raises `NotImplementedError` for NGBoost.

`watch(model)` returns an
[`NGBoostObserver`](../api/integrations.md#boostwatch.integrations.ngboost.NGBoostObserver).
`fit()` returns the observer, and the fitted model is the `model` you passed
in.

## Full example

```python
import matplotlib.pyplot as plt
from ngboost import NGBRegressor
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

from boostwatch import watch, get_feature_stats

X, y = load_diabetes(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

model = NGBRegressor(n_estimators=100, verbose=False)
observer = watch(model, feature_names=list(X.columns))

observer.fit(model, X_train, y_train)        # trains the model

logs = observer.get_logs()
print(len(logs), logs[0].num_trees)          # 100 2: one tree each for loc and scale
print(get_feature_stats(logs, feature_names=list(X.columns)).head())

preds = model.predict(X_test)                # the model you passed is now fitted
observer.plot_summary()
plt.show()
```

Extra keyword arguments to `observer.fit` go to `model.fit`, for example
validation data:

```python
from ngboost import NGBClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from boostwatch import watch

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, X_val, y_train, y_val = train_test_split(X, y, random_state=0)

model = NGBClassifier(n_estimators=50, verbose=False)
observer = watch(model, feature_names=list(X.columns))
observer.fit(model, X_train, y_train, X_val=X_val, Y_val=y_val)
print(len(observer.get_logs()), observer.get_logs()[0].num_trees)   # 50 1
```

## Caveats

### One tree per distribution parameter

Each NGBoost iteration fits one base learner per parameter of the predicted
distribution: two for `Normal` (loc and scale), one for `Bernoulli`, and
K-1 for a K-class `k_categorical`. Each iteration's `trees` holds them in
parameter order and `num_trees` is their count.

### No metrics

The logs are built after training, so `IterationLog.metrics` is always
empty and the learning-curve chart has nothing to plot. Everything based on
tree structure (feature statistics, heatmaps, tree complexity, leaf and depth
distributions) works.

### Column subsampling

With `col_sample < 1`, each iteration's learners are fit on a subset of the
columns. boostwatch maps their feature indices back to the original columns,
so `feature_index` and `feature_name` always refer to your full feature list.

### Gain

The default base learner is a sklearn `DecisionTreeRegressor`, so `gain` is
the split's weighted impurity reduction, as for
[sklearn GradientBoosting](sklearn.md). Leaf counts are training sample
counts. Base learners without a `tree_` attribute (non-tree learners) are
skipped.

### Refitting replaces the logs

Calling `observer.fit` again replaces the logs, so they always describe the
latest run.
