# boostwatch

**Training-time observability for gradient boosting models.**

`boostwatch` records what your gradient boosting model builds while it trains:
for each boosting iteration it captures every tree's splits (feature, threshold,
gain, depth), its leaves (value, sample count) and the evaluation metrics the
framework reports. Adding it to an existing training script takes one line.

## Why use it

Feature importances and a final loss tell you what the model ended up with.
They don't tell you how it got there. With boostwatch you can see:

- **When features matter.** Which features the model splits on early, which
  ones it only picks up late, and which stop being useful.
- **How trees change.** Depth, leaf count and number of splits per iteration,
  so you can see trees shrinking as the model converges, or a model that keeps
  growing deep trees long after the validation loss stopped improving.
- **The learning curve and the structure together.** The metrics and the tree
  structure are logged against the same iteration index.
- **One format for every framework.** LightGBM, XGBoost, CatBoost, NGBoost and
  sklearn produce the same [log format](concepts/log-format.md), so the
  analysis, charts and reports work the same way for all of them, and you can
  compare frameworks on the same data.

The output is a list of plain Python dataclasses, a set of pandas DataFrames,
matplotlib figures, or a single self-contained HTML report you can share.

## Supported frameworks

| Framework | Integration style | Guide |
|---|---|---|
| LightGBM | `model.fit(..., callbacks=observer.callbacks())`, also `lgb.train` and `lgb.cv` | [LightGBM](guides/lightgbm.md) |
| XGBoost | `model.set_params(callbacks=observer.callbacks())` before `model.fit(...)`, or `xgb.train(..., callbacks=observer.callbacks())` | [XGBoost](guides/xgboost.md) |
| CatBoost | `model.fit(..., callbacks=observer.callbacks())`, then `observer.finalize(model)` | [CatBoost](guides/catboost.md) |
| NGBoost | `observer.fit(model, X, y)` | [NGBoost](guides/ngboost.md) |
| sklearn `GradientBoostingClassifier` / `GradientBoostingRegressor` | `observer.fit(X, y)` | [sklearn](guides/sklearn.md) |

## Quickstart

```bash
pip install "boostwatch[lightgbm]"
```

```python
import lightgbm as lgb
from sklearn.datasets import load_breast_cancer
from boostwatch import watch, generate_report

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
model = lgb.LGBMClassifier(n_estimators=50, verbose=-1)
observer = watch(model, feature_names=list(X.columns))  # pick the right observer
model.fit(X, y, eval_set=[(X, y)], callbacks=observer.callbacks())

generate_report(observer.get_logs(), feature_names=list(X.columns), output_path="report.html")
```

`watch()` inspects the model and returns the matching observer. After training,
`observer.get_logs()` returns one [`IterationLog`](concepts/log-format.md) per
boosting round, and `report.html` holds the learning curve, tree complexity,
feature statistics, feature heatmap, leaf distribution and split depth charts.

## Next steps

- [Installation](installation.md): extras and version requirements.
- The guide for your framework, under **Guides**.
- [Reports and charts](guides/reports-and-charts.md): the report, every chart,
  and the data export functions.
- [Log format](concepts/log-format.md): what is recorded, field by field.
- [API reference](api/index.md).
