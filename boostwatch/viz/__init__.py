"""Charts, data exports, HTML reports and themes for boostwatch logs.

- `boostwatch.viz.charts`: `plot_*` functions that return a matplotlib Figure.
- `boostwatch.viz.data_export`: `get_*` functions that return DataFrames and
  dicts.
- `boostwatch.viz.report`: `generate_report` and `display_report` for
  single-file HTML reports.
- `boostwatch.viz.themes`: `apply_theme` for matplotlib style presets.
- `boostwatch.viz.plotting`: backward-compatible wrappers that draw a chart
  and return `None`.

Apart from the confidence charts and `apply_theme`, they all take the list
returned by `observer.get_logs()`.
"""
