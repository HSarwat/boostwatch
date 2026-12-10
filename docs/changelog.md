# Changelog

## Unreleased

### Added

- **Text summary for AI agents and terminals**: `summarize(logs)` and
  `observer.summary()` return a compact factual report of the run as text,
  JSON or a dict: each eval metric's best value and round, the final value's
  distance from the best, the train/eval gap, gain share per feature, features
  never split on, tree size ranges and leaf statistics, with the framework
  caveats needed to read them. It reports measurements only, no advice.

## 0.2.0

**Initial public release.** boostwatch captures per-iteration tree structure,
split gains, leaf statistics and evaluation metrics while gradient boosting
models train, in one log format shared by every supported framework.

### Added

- **Multi-framework support** through the `watch(model)` factory, which detects
  the framework and returns the matching observer: LightGBM, XGBoost, CatBoost,
  NGBoost and sklearn `GradientBoostingClassifier` / `GradientBoostingRegressor`.
- **Unified log format**: `IterationLog`, `TreeLog`, `SplitInfo` and `LeafInfo`
  dataclasses in `boostwatch.core.log_schema`.
- **LightGBM `lgb.cv` support**: the callback logs every fold's trees for each
  round, with the fold-averaged metrics.
- **HTML report**: `generate_report()` writes a single self-contained HTML file
  with collapsible chart sections, selectable with `include=[...]`.
- **Charts**: `boostwatch.viz.charts`, where every plot function returns a
  matplotlib `Figure`, including the learning curve, tree complexity, feature
  statistics, the feature/iteration heatmap, leaf distribution and split depth
  distribution.
- **Data export**: `get_feature_stats`, `get_iteration_metrics`,
  `get_tree_stats`, `get_split_depth_distribution` and `get_leaf_distribution`
  return the numbers behind the charts as DataFrames and dicts.
- PyPI packaging metadata, optional extras per framework, and CI on Linux,
  Windows and macOS (including a core-only install and a build check).
- Integration, visualisation, README and example tests.

### Fixed

- XGBoost: the quickstart uses `model.set_params(callbacks=...)`, since
  xgboost 2.0 removed `callbacks` from the sklearn API's `fit()`.
- XGBoost: continuing training (`xgb_model=`) logs the right trees for each
  round and numbers iterations by the booster's total round count.
- NGBoost: iterations are captured from `base_models` (newer NGBoost versions)
  as well as `learners`.
- CatBoost: `finalize()` captures tree structure for multiclass models; leaf
  values are the mean absolute value across classes and leaf counts are 0, with
  a warning.
- CatBoost: after `init_model` continuation, logs are aligned with the last
  trees of the model.
- Refitting with the same observer replaces its logs instead of appending to
  them.
- `plot_feature_stats` accepts raw logs as well as a stats dict, and all charts
  handle empty logs consistently.
- The feature heatmap no longer uses `matplotlib.cm.get_cmap`, which recent
  matplotlib removed.
- `generate_report` restores matplotlib's interactive mode after rendering.
- sklearn GBT: `observer.fit` calls `model.fit` once and reads the fitted
  stages afterwards, instead of training one round at a time with
  `warm_start`. Early stopping (`n_iter_no_change`) now works, `set_params`
  after `watch()` is honoured.
- sklearn GBT logs now include metrics: `train-loss` (from `train_score_`),
  plus `oob-loss` (from `oob_scores_`) when `subsample < 1` on scikit-learn
  1.3 and later, so `plot_learning_curve` and the "Eval Metrics" panel of
  `plot_summary` now show them.
- `watch()` rejects sklearn `HistGradientBoostingClassifier` /
  `HistGradientBoostingRegressor` with a clear `ValueError` (they are not
  supported yet) instead of failing with an `AttributeError`.
- Feature index `-1` (an unparseable split) is no longer labelled with the
  last feature's name; `compute_feature_stats` gives it `name=None`, and
  charts and exports show it as `(unknown)`.
- The feature heatmap labels unnamed features `f<index>`, like the other
  charts, instead of `feat_<index>`; `plot_splits_per_iteration`,
  `plot_summary` and `plot_feature_stats` return the "No logs to plot."
  placeholder for empty input instead of empty axes.
- `generate_report` HTML-escapes the title, the framework name and chart error
  messages instead of inserting them as raw HTML.
- `examples/basic_usage.py` runs on current matplotlib and on Windows consoles.

### Changed

- Requires Python 3.9 or newer.
- The license is declared as an SPDX expression (`Apache-2.0`).
