# LightGBM

## Integration style

LightGBM has native training callbacks. Pass `observer.callbacks()` to the
`callbacks` argument of `LGBMClassifier.fit` / `LGBMRegressor.fit`,
`lgb.train` or `lgb.cv`. After each boosting round the callback reads the
trees added in that round from `booster.dump_model()` and the metrics from the
evaluation results.

`watch(model)` returns a
[`LightGBMObserver`](../api/integrations.md#boostwatch.integrations.lightgbm.LightGBMObserver).
You can also create one directly:
`LightGBMObserver(feature_names=...)` from `boostwatch.integrations.lightgbm`.

## Full example

```python
import lightgbm as lgb
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from boostwatch import watch, get_feature_stats, get_iteration_metrics

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

model = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.05, verbose=-1)
observer = watch(model, feature_names=list(X.columns))

model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    callbacks=observer.callbacks(),
)

logs = observer.get_logs()
print(len(logs), "iterations logged")
print(logs[0].metrics)                  # {'valid_0-binary_logloss': ...}

print(get_feature_stats(logs, feature_names=list(X.columns)).head())
print(get_iteration_metrics(logs).tail())

observer.plot_summary()
plt.show()
```

### Native API

`lgb.train` takes the same callbacks:

```python
import lightgbm as lgb
from sklearn.datasets import load_breast_cancer
from boostwatch import watch

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
observer = watch(lgb.LGBMClassifier(), feature_names=list(X.columns))

booster = lgb.train(
    {"objective": "binary", "verbose": -1},
    lgb.Dataset(X, y),
    num_boost_round=50,
    valid_sets=[lgb.Dataset(X, y)],
    valid_names=["train"],
    callbacks=observer.callbacks(),
)
print(observer.get_logs()[-1].metrics)  # {'train-binary_logloss': ...}
```

`watch()` only uses the model to detect the framework, so any LightGBM
estimator instance works when you train with `lgb.train`.

## Metrics

Metric keys are `"<dataset name>-<metric name>"`, for example
`valid_0-binary_logloss` for the sklearn API's default eval set name, or
`train-binary_logloss` for a validation set named `"train"`. With no eval set,
`metrics` is empty.

The examples use `eval_set=`, which works on every supported LightGBM
version. LightGBM 4.7 added `eval_X=` / `eval_y=` and warns that `eval_set`
is deprecated; boostwatch works with either.

## Caveats

### Multiclass

LightGBM grows one tree per class per round, so `IterationLog.num_trees` is
the number of classes and `trees` holds one `TreeLog` per class.

### Cross-validation with `lgb.cv`

Pass the callbacks to `lgb.cv` as you would to `lgb.train`:

```python
import lightgbm as lgb
from sklearn.datasets import load_breast_cancer
from boostwatch import watch

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
observer = watch(lgb.LGBMClassifier(), feature_names=list(X.columns))

lgb.cv(
    {"objective": "binary", "verbose": -1},
    lgb.Dataset(X, y),
    num_boost_round=30,
    nfold=5,
    callbacks=observer.callbacks(),
)
log = observer.get_logs()[0]
print(log.num_trees)   # 5: one tree per fold
print(log.metrics)     # {'valid-binary_logloss': ...}, the fold mean
```

Each round's log holds **every fold's trees**, together with the
fold-averaged metrics LightGBM reports. As a result:

- Feature split counts, `tree_stats()` `num_trees` / `total_splits` and the
  heatmaps are **pooled over the folds**, so they are roughly `nfold` times
  those of a single fit.
- Dividing by `nfold` gives the per-fold average. That is exact for
  `num_trees`, but only approximate for `total_splits` and per-feature
  counts.
- Each fold trains on a different (nfold-1)/nfold subset and grows different
  trees, so the numbers will not match a single fit on the full data. Compare
  shapes and rankings, not exact counts.
- `tree_index` runs fold by fold: fold 0's trees first (one per class for
  multiclass), then fold 1's, and so on.
- With early stopping, as in a normal fit, the logs also include the rounds
  after the best one.
- Only the fold means are logged, not the `-stdv` values, and the metric keys
  keep the `lgb.train` form (`valid-binary_logloss`, not
  `valid binary_logloss-mean`).

### Continued training appends to the logs

When you continue training an existing model (`init_model=`), LightGBM keeps
counting iterations from where the previous model stopped. If you reuse the
same observer, the new rounds are **appended** to its logs:

```python
import lightgbm as lgb
from sklearn.datasets import load_breast_cancer
from boostwatch import watch

X, y = load_breast_cancer(return_X_y=True, as_frame=True)

first = lgb.LGBMClassifier(n_estimators=5, verbose=-1)
observer = watch(first, feature_names=list(X.columns))
first.fit(X, y, callbacks=observer.callbacks())

more = lgb.LGBMClassifier(n_estimators=3, verbose=-1)
more.fit(X, y, init_model=first.booster_, callbacks=observer.callbacks())

print([log.iteration for log in observer.get_logs()])  # [0, 1, ..., 7]
```

A fresh observer passed to the continuation only sees the new rounds, logged
as iterations 5, 6 and 7.

### Refitting replaces the logs

Fitting from scratch again with the same observer **replaces** its logs, so
they always describe the latest run. The observer detects a new run when the
iteration number stops increasing.

### Leaf counts

`LeafInfo.leaf_count` is LightGBM's `leaf_count`: the number of training
samples (after bagging) that reach the leaf.
