# XGBoost

## Integration style

XGBoost has native training callbacks. `observer.callbacks()` returns a list
holding one `xgboost.callback.TrainingCallback`. After each boosting round it
reads the trees added in that round from `booster.get_dump(dump_format="json",
with_stats=True)` and the latest value of every metric from the evaluation log.

How you hand the callbacks to XGBoost depends on the API:

| API | How to pass the callbacks |
|---|---|
| sklearn API (`XGBClassifier`, `XGBRegressor`, ...) | `model.set_params(callbacks=observer.callbacks())` before `model.fit(...)`, or `XGBClassifier(..., callbacks=observer.callbacks())` |
| Native API | `xgb.train(params, dtrain, callbacks=observer.callbacks())` |

!!! warning "xgboost >= 2.0"
    XGBoost 2.0 removed the `callbacks` argument from the sklearn API's
    `fit()`. Passing `model.fit(X, y, callbacks=...)` raises a `TypeError`.
    Set the callbacks on the estimator, as shown below.

`watch(model)` returns an
[`XGBoostObserver`](../api/integrations.md#boostwatch.integrations.xgboost.XGBoostObserver).

## Full example: sklearn API

```python
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from boostwatch import watch, get_tree_stats

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

model = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1)
observer = watch(model, feature_names=list(X.columns))

model.set_params(callbacks=observer.callbacks())
model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

logs = observer.get_logs()
print(logs[0].metrics)                    # {'validation_0-logloss': ...}
print(logs[0].trees[0].splits[0])         # the root split of the first tree
print(get_tree_stats(logs)["avg_depth"][:5])

observer.plot_summary()
plt.show()
```

## Full example: native API

```python
import xgboost as xgb
from sklearn.datasets import load_iris
from boostwatch import watch

X, y = load_iris(return_X_y=True, as_frame=True)
dtrain = xgb.DMatrix(X, label=y)

observer = watch(xgb.XGBClassifier(), feature_names=list(X.columns))
booster = xgb.train(
    {"objective": "multi:softprob", "num_class": 3, "max_depth": 3},
    dtrain,
    num_boost_round=20,
    evals=[(dtrain, "train")],
    verbose_eval=False,
    callbacks=observer.callbacks(),
)

log = observer.get_logs()[0]
print(log.num_trees)    # 3: one tree per class
print(log.metrics)      # {'train-mlogloss': ...}
```

`watch()` only uses the model to detect the framework, so any XGBoost
estimator instance works when you train with `xgb.train`.

## Metrics

Metric keys are `"<eval set name>-<metric name>"`: `validation_0-logloss` for
the sklearn API's first eval set, or the names you give in `evals=[(dmatrix,
"name")]` for `xgb.train`. With no eval set, `metrics` is empty.

## Caveats

### Multiclass

XGBoost grows one tree per class per round (times `num_parallel_tree`), so
`num_trees` is the number of trees added in the round and `trees` holds all
of them.

### Continued training appends to the logs

When you continue training an existing booster (`xgb_model=`), boostwatch
numbers iterations by the booster's total round count, not by XGBoost's
per-call `epoch` (which restarts at 0). If you reuse the same observer, the new
rounds are **appended** to its logs, and each log holds the trees added in that
round:

```python
import xgboost as xgb
from sklearn.datasets import load_breast_cancer
from boostwatch import watch

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
dtrain = xgb.DMatrix(X, label=y)
params = {"objective": "binary:logistic", "max_depth": 3}

observer = watch(xgb.XGBClassifier(), feature_names=list(X.columns))
booster = xgb.train(params, dtrain, 4, callbacks=observer.callbacks())
booster = xgb.train(params, dtrain, 2, xgb_model=booster, callbacks=observer.callbacks())

print([log.iteration for log in observer.get_logs()])  # [0, 1, 2, 3, 4, 5]
```

A fresh observer passed to the continuation only sees the new rounds, logged
as iterations 4 and 5.

### Refitting replaces the logs

Fitting from scratch again with the same observer **replaces** its logs, so
they always describe the latest run.

### Leaf counts are cover, not sample counts

`LeafInfo.leaf_count` is XGBoost's `cover`, the sum of the Hessians of the
samples in the leaf, rounded to an integer. It equals the sample count only
for squared-error regression (Hessian 1 per sample). For logistic and other
losses it is smaller and is best read as a relative weight.

`LeafInfo.leaf_index` is XGBoost's node id, so leaf indices in a tree are not
consecutive.

### Feature names

If you train on a DataFrame, XGBoost names splits by column name and
boostwatch maps them back to indices with `feature_names`. If you train on a
NumPy array, XGBoost uses `f0`, `f1`, ... and boostwatch parses the index from
that. Pass `feature_names` to `watch()` when training on a DataFrame; without
them every split has `feature_index=-1`, which stats, charts and exports
show as a single `(unknown)` feature.
