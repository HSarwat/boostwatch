# API reference

These pages are generated from the docstrings in the source code.

| Page | Contents |
|---|---|
| [`watch`](watch.md) | The `watch()` factory that picks the right observer for a model |
| [`BaseObserver`](base-observer.md) | The interface every observer shares: `callbacks()`, `get_logs()`, `feature_stats()`, `tree_stats()`, `summary()`, `plot_summary()` |
| [Observers](integrations.md) | The framework observers: LightGBM, XGBoost, CatBoost, NGBoost, sklearn |
| [Log schema](log-schema.md) | `IterationLog`, `TreeLog`, `SplitInfo`, `LeafInfo` |
| [Analysis](analysis.md) | `compute_feature_stats`, `compute_tree_stats`, the other computations behind the charts, and `summarize` for a text summary |
| [Charts](charts.md) | `boostwatch.viz.charts`: plot functions that return a matplotlib `Figure` |
| [Data export](data-export.md) | `boostwatch.viz.data_export`: the numbers as DataFrames and dicts |
| [Report](report.md) | `generate_report` and `display_report` |
| [Themes](themes.md) | `apply_theme` |

The top-level `boostwatch` package re-exports `watch`, `BaseObserver`,
`summarize`, `generate_report`, the data export functions and some chart functions. The
chart names it re-exports from `boostwatch.viz.plotting` (`plot_summary`,
`plot_tree_complexity`, `plot_feature_stats`, `plot_feature_usage_over_time`,
`plot_splits_per_iteration`, `plot_confidence_distribution`,
`plot_confidence_vs_errors`) are thin wrappers around the functions of the same
name in [`boostwatch.viz.charts`](charts.md). They draw the same chart but
return `None` instead of the `Figure`; see
[Top-level wrappers return nothing](../guides/reports-and-charts.md#top-level-wrappers-return-nothing).
