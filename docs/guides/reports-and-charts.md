# Reports and charts

Every observer produces the same [log format](../concepts/log-format.md), so
everything on this page works the same way for every framework. Each function
takes the logs, `observer.get_logs()`.

The examples below share this setup:

```python
import lightgbm as lgb
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from boostwatch import watch

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
feature_names = list(X.columns)

model = lgb.LGBMClassifier(n_estimators=100, verbose=-1)
observer = watch(model, feature_names=feature_names)
model.fit(X_train, y_train, eval_set=[(X_test, y_test)], callbacks=observer.callbacks())

logs = observer.get_logs()
```

## HTML report

[`generate_report`](../api/report.md#boostwatch.viz.report.generate_report)
builds a single self-contained HTML file. The charts are embedded as PNG
images, so you can email it or attach it to a ticket and it opens anywhere.

```python
from boostwatch import generate_report

html = generate_report(
    logs,
    feature_names=feature_names,
    title="Breast cancer model, run 12",
    output_path="report.html",   # optional; the HTML is also returned as a string
)
```

The report opens with a header (framework, iterations, number of features,
time generated), followed by one collapsible section per chart. Choose the
sections with `include=[...]`:

| Key | Section |
|---|---|
| `"learning_curve"` | Eval metrics per iteration |
| `"tree_complexity"` | Tree depth and leaf count per iteration |
| `"feature_stats"` | Split count, total gain and average gain per feature |
| `"feature_heatmap"` | Gain per feature per iteration |
| `"leaf_distribution"` | Distribution of leaf output values |
| `"split_depth"` | Number of splits at each depth |

```python
generate_report(logs, include=["learning_curve", "feature_heatmap"],
                output_path="short_report.html")
```

The `"feature_stats"` section needs feature names: either pass
`feature_names`, or let the report read them from the logs (they are present
when you passed `feature_names` to `watch()`). Without names it is left out.
If a chart fails to render, its section shows a "Not available" note instead and the rest of
the report is still produced.

`generate_report` switches matplotlib's interactive mode off while it renders,
so the charts don't pop up or appear inline, and restores it afterwards.

In a Jupyter notebook,
[`boostwatch.viz.report.display_report`](../api/report.md#boostwatch.viz.report.display_report)
renders the same report inline.

## Charts

The chart functions live in
[`boostwatch.viz.charts`](../api/charts.md). **Each returns a matplotlib
`Figure`** and none calls `plt.show()`, so you decide whether to show, save or
restyle it:

```python
import matplotlib.pyplot as plt
from boostwatch.viz.charts import (
    plot_learning_curve,
    plot_tree_complexity,
    plot_feature_heatmap,
    plot_feature_stats,
    plot_summary,
)

fig = plot_learning_curve(logs)
fig.savefig("learning_curve.png", dpi=150)

plot_tree_complexity(logs).savefig("tree_complexity.png")
plot_feature_heatmap(logs, top_k=10).savefig("heatmap.png")
plot_feature_stats(logs, feature_names).savefig("feature_stats.png")

fig = plot_summary(logs, feature_names)
fig.suptitle("Training summary")
plt.close("all")
```

| Function | Shows |
|---|---|
| `plot_learning_curve(logs)` | Eval metrics per iteration, one line per metric |
| `plot_feature_heatmap(logs, top_k=15)` | Which features each iteration splits on, and how much gain they bring |
| `plot_feature_stats(stats_or_logs, feature_names)` | Split count, total gain and average gain per feature |
| `plot_feature_usage_over_time(logs, feature_names)` | Split count per feature across iterations |
| `plot_tree_complexity(logs)` | Tree depth and leaf count per iteration |
| `plot_split_depth_dist(logs)` | How many splits happen at each depth |
| `plot_leaf_distribution(logs)` | Distribution of leaf output values |
| `plot_splits_per_iteration(logs)` | Number of splits per iteration |
| `plot_summary(logs, feature_names)` | A multi-panel overview of the run |
| `plot_confidence_distribution(confidence)` | Histogram of prediction confidences |
| `plot_confidence_vs_errors(confidence, errors)` | Confidence per sample, coloured by whether the prediction was wrong |

`plot_feature_stats` accepts either raw logs or the dict returned by
[`compute_feature_stats`](../api/analysis.md). The last two charts work on
model predictions rather than logs:

```python
import numpy as np
from boostwatch.viz.charts import plot_confidence_distribution, plot_confidence_vs_errors

proba = model.predict_proba(X_test)
confidence = proba.max(axis=1)
errors = (proba.argmax(axis=1) != np.asarray(y_test)).astype(int)

plot_confidence_distribution(confidence, bins=20).savefig("confidence.png")
plot_confidence_vs_errors(confidence, errors).savefig("confidence_vs_errors.png")
```

### Top-level wrappers return nothing

Some chart names can also be imported straight from `boostwatch`:
`plot_summary`, `plot_tree_complexity`, `plot_feature_stats`,
`plot_feature_usage_over_time`, `plot_splits_per_iteration`,
`plot_confidence_distribution` and `plot_confidence_vs_errors`. These are
**wrappers that draw the chart and return `None`**, which suits notebooks
(no duplicate output from the returned figure). `observer.plot_summary()`
behaves the same way. Call `plt.show()` to display what they drew:

```python
import matplotlib.pyplot as plt
from boostwatch import plot_tree_complexity

plot_tree_complexity(logs)    # returns None
observer.plot_summary()       # returns None
plt.show()
```

`plot_learning_curve`, `plot_leaf_distribution`, `plot_split_depth_dist` and
`plot_feature_heatmap` are re-exported from `boostwatch.viz.charts`
unchanged, so `from boostwatch import plot_learning_curve` does return a
`Figure`. When you need the `Figure`, import from `boostwatch.viz.charts`.

### Themes

[`apply_theme`](../api/themes.md) sets matplotlib `rcParams` for all charts
that follow. The themes are `"default"`, `"dark"` and `"minimal"`; call
`matplotlib.rcdefaults()` to undo.

```python
import matplotlib
from boostwatch.viz.themes import apply_theme
from boostwatch.viz.charts import plot_learning_curve

apply_theme("dark")
plot_learning_curve(logs).savefig("learning_curve_dark.png")
matplotlib.rcdefaults()
```

## Data export

To do your own analysis, the functions in
[`boostwatch.viz.data_export`](../api/data-export.md) return the numbers behind
the charts as pandas DataFrames and dicts. All of them are importable from
`boostwatch`.

```python
from boostwatch import (
    get_feature_stats,
    get_iteration_metrics,
    get_tree_stats,
    get_split_depth_distribution,
    get_leaf_distribution,
)

features = get_feature_stats(logs, feature_names=feature_names)
print(features.head())

metrics = get_iteration_metrics(logs)
print(metrics.pivot(index="iteration", columns="metric", values="value").tail())

trees = get_tree_stats(logs)
print(trees["avg_depth"][:5])

print(get_split_depth_distribution(logs))
leaves = get_leaf_distribution(logs)
print(len(leaves["leaf_values"]), len(leaves["leaf_counts"]))
```

| Function | Returns |
|---|---|
| `get_feature_stats(logs, feature_names=None)` | DataFrame with columns `feature_index`, `name`, `count`, `total_gain`, `avg_gain`, one row per feature, sorted by `total_gain` descending |
| `get_iteration_metrics(logs)` | Long DataFrame with columns `iteration`, `metric`, `value`; empty if no metrics were logged |
| `get_tree_stats(logs)` | Dict of lists aligned by iteration: `iterations`, `avg_depth`, `avg_leaves`, `total_splits`, `num_trees` |
| `get_split_depth_distribution(logs)` | DataFrame with columns `depth`, `split_count`, sorted by depth |
| `get_leaf_distribution(logs)` | Dict with `leaf_values` (list of float) and `leaf_counts` (list of int) across all leaves of all trees |

`get_tree_stats` skips iterations that have no trees, such as CatBoost logs
before `finalize()`. Features that were never split on still get a row in
`get_feature_stats` (with a count of 0) when you pass `feature_names`.

The observer also has two shortcuts:
`observer.feature_stats()` (the same numbers as `get_feature_stats`, as a dict
keyed by feature index) and `observer.tree_stats()` (the same as
`get_tree_stats`).
