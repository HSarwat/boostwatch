# boostwatch

Training-time observability for gradient boosting models.

`boostwatch` captures per-iteration tree structure, split gains, and feature usage during model training — with a single line of code added to your existing workflow.

**Documentation:** <https://hsarwat.github.io/boostwatch/>

## Supported frameworks

| Framework | Integration style |
|---|---|
| LightGBM | `model.fit(..., callbacks=observer.callbacks())` |
| XGBoost | `model.set_params(callbacks=observer.callbacks())` before `model.fit(...)`, or `xgb.train(..., callbacks=observer.callbacks())` |
| CatBoost | `model.fit(..., callbacks=observer.callbacks())` |
| NGBoost | `observer.fit(model, X, y)` |
| sklearn GradientBoosting | `observer.fit(X, y)` |

## Installation

Requires Python 3.9 or newer.

Install the core library plus your framework of choice:

```bash
pip install boostwatch[lightgbm]
pip install boostwatch[xgboost]
pip install boostwatch[catboost]
pip install boostwatch[ngboost]
pip install boostwatch[all]      # all frameworks
```

sklearn's `GradientBoostingClassifier` / `GradientBoostingRegressor` work with the core install (no extra needed):

```bash
pip install boostwatch
```

## Quickstart

### LightGBM

```python
import lightgbm as lgb
from boostwatch import watch

model = lgb.LGBMClassifier(n_estimators=100)
observer = watch(model, feature_names=list(X.columns))

model.fit(X_train, y_train, eval_set=[(X_test, y_test)],
          callbacks=observer.callbacks())

observer.plot_summary()
```

### XGBoost

```python
import xgboost as xgb
from boostwatch import watch

model = xgb.XGBClassifier(n_estimators=100)
observer = watch(model, feature_names=list(X.columns))

# XGBoost >= 2.0 no longer accepts `callbacks` in sklearn-API fit(); set them on the estimator
model.set_params(callbacks=observer.callbacks())
model.fit(X_train, y_train, eval_set=[(X_test, y_test)])

observer.plot_summary()
```

With the native API, pass the callbacks directly: `xgb.train(params, dtrain, callbacks=observer.callbacks())`.

### CatBoost

```python
from catboost import CatBoostClassifier
from boostwatch import watch

model = CatBoostClassifier(iterations=100, verbose=0)
observer = watch(model, feature_names=list(X.columns))

model.fit(X_train, y_train, callbacks=observer.callbacks())
observer.finalize(model)   # back-fills tree structure post-fit
observer.plot_summary()
```

### sklearn GradientBoosting

```python
from sklearn.ensemble import GradientBoostingClassifier
from boostwatch import watch

model = GradientBoostingClassifier(n_estimators=100)
observer = watch(model, feature_names=list(X.columns))

observer.fit(X_train, y_train)   # trains the model internally
observer.plot_summary()

# fitted model is available at observer.model
preds = observer.model.predict(X_test)
```

### NGBoost

```python
from ngboost import NGBClassifier
from boostwatch import watch

model = NGBClassifier(n_estimators=100)
observer = watch(model, feature_names=list(X.columns))

observer.fit(model, X_train, y_train)
observer.plot_summary()
```

## Reports, charts and data

Every observer produces the same log format, so the functions below work the
same way for every framework. Pass them `observer.get_logs()`.

### Shareable HTML report

```python
from boostwatch import generate_report

generate_report(
    observer.get_logs(),
    feature_names=list(X.columns),
    title="Churn model, run 12",
    output_path="report.html",   # optional; the HTML is also returned as a string
)
```

The report is a single self-contained file (charts are embedded), with a
collapsible section per chart. Choose sections with `include=[...]`, using
any of `"learning_curve"`, `"tree_complexity"`, `"feature_stats"`,
`"feature_heatmap"`, `"leaf_distribution"`, `"split_depth"`. The
`"feature_stats"` section needs feature names.

### Individual charts

The chart functions in `boostwatch.viz.charts` each return a matplotlib
`Figure`, so you can show, save or restyle it:

```python
from boostwatch.viz.charts import plot_learning_curve, plot_tree_complexity

logs = observer.get_logs()
plot_learning_curve(logs).savefig("learning_curve.png")
plot_tree_complexity(logs).savefig("tree_complexity.png")
```

Some of the same names are also importable from `boostwatch` directly. Those
versions draw the chart without returning it, which suits notebooks (no
duplicate output), so use `boostwatch.viz.charts` when you need the `Figure`.

| Function | Shows |
|---|---|
| `plot_learning_curve(logs)` | Eval metrics per iteration |
| `plot_feature_heatmap(logs, top_k=15)` | Which features each iteration splits on, and how much gain they bring |
| `plot_feature_stats(logs, feature_names)` | Split count, total gain and average gain per feature |
| `plot_feature_usage_over_time(logs, feature_names)` | Split count per feature across iterations |
| `plot_tree_complexity(logs)` | Tree depth and leaf count per iteration |
| `plot_split_depth_dist(logs)` | How many splits happen at each depth |
| `plot_leaf_distribution(logs)` | Distribution of leaf output values |
| `plot_splits_per_iteration(logs)` | Number of splits per iteration |

### Raw data

To do your own analysis, get the underlying numbers as DataFrames and dicts:

```python
from boostwatch import get_feature_stats, get_iteration_metrics

get_feature_stats(logs, feature_names=list(X.columns))  # DataFrame, one row per feature
get_iteration_metrics(logs)                             # long DataFrame: iteration, metric, value
```

Also available: `get_tree_stats`, `get_split_depth_distribution` and
`get_leaf_distribution`.

### Summary for AI agents and terminals

`observer.summary()` returns a short text report of facts about the run, for
an AI agent or a terminal where charts and HTML are no use: where each eval
metric was best and how far the final value is from it, the train/eval gap,
how gain is spread over features, which features were never split on, and how
large the trees grew. It gives measurements, not advice, plus the framework
caveats needed to read them.

```python
print(observer.summary())               # Markdown-style text
facts = observer.summary(format="dict") # same content as a dict ("json" for a JSON string)
```

The same function is available as `boostwatch.summarize(logs, feature_names)`.

### Framework notes

- **CatBoost multiclass:** CatBoost can't report per-leaf sample counts for
  multiclass models, and stores several values per leaf. boostwatch reports
  the mean absolute leaf value and a count of 0, and warns once per
  `finalize()` call.
- **LightGBM `lgb.cv`:** pass the callbacks to `lgb.cv` as you would to
  `lgb.train`, e.g. `observer = watch(lgb.LGBMClassifier())` then
  `lgb.cv(params, lgb.Dataset(X, y), nfold=5, callbacks=observer.callbacks())`.
  Each round's log holds every fold's trees, with the fold-averaged metrics
  LightGBM reports. As a result, feature split counts, `tree_stats()`
  `num_trees` / `total_splits` and the heatmaps are pooled over the folds, so
  they are roughly `nfold` times those of one fit. Dividing by `nfold` gives
  the per-fold average: it is exact for `num_trees`, but only approximate for
  `total_splits` and per-feature counts. Each fold trains on a different
  (nfold-1)/nfold subset and grows different trees, so these will not match a
  single fit on the full data. Compare shapes and rankings, not exact counts.
  `tree_index` runs fold by fold: fold 0's trees first (one per class for
  multiclass), then fold 1's, and so on. With early stopping, as in a normal
  fit, the logs also include the rounds after the best one. Only the fold
  means are logged, not the `-stdv` values, and the metric keys keep the
  `lgb.train` form (`valid-binary_logloss`, not `valid binary_logloss-mean`).
- **Reusing an observer:** fitting again with the same observer replaces its
  logs, so they always describe the latest run.

## API reference

### `watch(model, feature_names=None)`

Auto-detects the framework and returns an observer.

### Observer methods

| Method | Description |
|---|---|
| `callbacks()` | Returns framework-specific callbacks to pass to `model.fit()` (XGBoost sklearn API: `model.set_params(callbacks=...)`) |
| `fit(X, y)` or `fit(model, X, y)` | For sklearn GBT / NGBoost (no native callbacks) |
| `get_logs()` | Returns list of `IterationLog` objects |
| `feature_stats()` | Per-feature split count, total gain, average gain |
| `tree_stats()` | Per-iteration depth, leaf count, split count |
| `summary(format="text")` | Compact factual summary as text, JSON or dict, for AI agents and terminals |
| `plot_summary()` | Multi-panel training summary figure |

### Visualization themes

```python
from boostwatch.viz.themes import apply_theme

apply_theme("dark")     # or "default", "minimal"
```
