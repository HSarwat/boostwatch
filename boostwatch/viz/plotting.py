"""Top-level plot functions that draw a chart without returning it.

Seven of the `plot_*` functions exported from `boostwatch` itself come from
here and are kept for backward compatibility: `plot_splits_per_iteration`,
`plot_feature_usage_over_time`, `plot_feature_stats`,
`plot_confidence_distribution`, `plot_confidence_vs_errors`,
`plot_tree_complexity` and `plot_summary`. (The other top-level ones,
`plot_learning_curve`, `plot_leaf_distribution`, `plot_split_depth_dist` and
`plot_feature_heatmap`, are the `boostwatch.viz.charts` functions and do
return the Figure.) Each function here is a
thin wrapper around the function of the same name in
`boostwatch.viz.charts`: it creates the same Figure, leaves it open in
matplotlib's current state and returns `None`. Like most plotting libraries
(seaborn, pandas), they do not call `plt.show()`; call it yourself once you
have created all the figures you want to display.

To save a figure, close it, or embed it in a report, use the
`boostwatch.viz.charts` functions instead: they return the Figure. The
arguments, layouts and placeholder behaviour of each chart are documented
there.

Examples:
    ```python
    import matplotlib.pyplot as plt
    import boostwatch

    logs = observer.get_logs()
    boostwatch.plot_summary(logs)
    boostwatch.plot_tree_complexity(logs)
    plt.show()
    ```
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from . import charts as _charts


def plot_splits_per_iteration(logs: List[Any]) -> None:
    """Draw the splits-per-iteration chart without returning the Figure.

    See `boostwatch.viz.charts.plot_splits_per_iteration` for the arguments
    and the chart. Call `plt.show()` to display it.

    Args:
        logs: The list returned by `observer.get_logs()`; see `charts.plot_splits_per_iteration`.

    Returns:
        None. The Figure is created but not returned.
    """
    _charts.plot_splits_per_iteration(logs)


def plot_feature_usage_over_time(
    logs: List[Any], feature_names: Optional[List[str]] = None
) -> None:
    """Draw the feature-usage-over-time chart without returning the Figure.

    See `boostwatch.viz.charts.plot_feature_usage_over_time` for the
    arguments, the chart and the `ValueError` raised when no feature names
    are available. Call `plt.show()` to display it.

    Args:
        logs: The list returned by `observer.get_logs()`; see `charts.plot_feature_usage_over_time`.
        feature_names: Optional feature names indexed by feature index; see
            `charts.plot_feature_usage_over_time`.

    Returns:
        None. The Figure is created but not returned.
    """
    _charts.plot_feature_usage_over_time(logs, feature_names)


def plot_feature_stats(
    stats: Any, feature_names: Optional[List[str]] = None
) -> None:
    """Draw the per-feature count and gain bar charts without returning the Figure.

    See `boostwatch.viz.charts.plot_feature_stats` for the arguments (a
    stats dict or the logs) and the chart. Call `plt.show()` to display it.

    Args:
        stats: A `compute_feature_stats()` dict, or the logs; see
            `charts.plot_feature_stats`.
        feature_names: Optional feature names indexed by feature index; see
            `charts.plot_feature_stats`.

    Returns:
        None. The Figure is created but not returned.
    """
    _charts.plot_feature_stats(stats, feature_names)


def plot_confidence_distribution(confidence: np.ndarray, bins: int = 10) -> None:
    """Draw the prediction-confidence histogram without returning the Figure.

    See `boostwatch.viz.charts.plot_confidence_distribution` for the
    arguments and the chart. Call `plt.show()` to display it.

    Args:
        confidence: 1-D array of prediction confidences; see `charts.plot_confidence_distribution`.
        bins: Number of histogram bins.

    Returns:
        None. The Figure is created but not returned.
    """
    _charts.plot_confidence_distribution(confidence, bins)


def plot_confidence_vs_errors(confidence: np.ndarray, errors: np.ndarray) -> None:
    """Draw the confidence-vs-errors scatter plot without returning the Figure.

    See `boostwatch.viz.charts.plot_confidence_vs_errors` for the arguments
    and the chart. Call `plt.show()` to display it.

    Args:
        confidence: 1-D array of prediction confidences; see `charts.plot_confidence_vs_errors`.
        errors: 1-D array of the same length marking errors; see
            `charts.plot_confidence_vs_errors`.

    Returns:
        None. The Figure is created but not returned.
    """
    _charts.plot_confidence_vs_errors(confidence, errors)


def plot_tree_complexity(logs: List[Any]) -> None:
    """Draw the tree depth and leaf count chart without returning the Figure.

    See `boostwatch.viz.charts.plot_tree_complexity` for the arguments and
    the chart. Call `plt.show()` to display it.

    Args:
        logs: The list returned by `observer.get_logs()`; see `charts.plot_tree_complexity`.

    Returns:
        None. The Figure is created but not returned.
    """
    _charts.plot_tree_complexity(logs)


def plot_summary(logs: List[Any], feature_names: Optional[List[str]] = None) -> None:
    """Draw the multi-panel training summary without returning the Figure.

    See `boostwatch.viz.charts.plot_summary` for the arguments and the
    panels. `observer.plot_summary()` calls this function. Call `plt.show()`
    to display it.

    Args:
        logs: The list returned by `observer.get_logs()`; see `charts.plot_summary`.
        feature_names: Optional feature names indexed by feature index; see
            `charts.plot_summary`.

    Returns:
        None. The Figure is created but not returned.
    """
    _charts.plot_summary(logs, feature_names)


def plot_feature_heatmap(
    logs: List[Any],
    top_k: int = 15,
    features: Optional[List] = None,
    smoothing_window: int = 10,
    cmap: str = "YlOrRd",
    figsize: tuple = (14, 8),
    alpha_floor: float = 0.15,
) -> None:
    """Draw the feature gain-share heatmap without returning the Figure.

    See `boostwatch.viz.charts.plot_feature_heatmap` for the arguments and
    the chart. Note that two defaults differ from that function: `cmap` is
    `"YlOrRd"` here (`"viridis"` there) and `alpha_floor` is 0.15 here (0.10
    there). `boostwatch.plot_feature_heatmap` is the `charts` version, not
    this one. Call `plt.show()` to display it.

    Args:
        logs: The list returned by `observer.get_logs()`; see `charts.plot_feature_heatmap`.
        top_k: When `features` is `None`, show the `top_k` features with the
            highest total gain.
        features: Explicit features (indices or names) to show instead of the
            top `top_k`.
        smoothing_window: Width, in iterations, of the rolling mean applied
            along each heatmap row; see `charts.plot_feature_heatmap`.
        cmap: Matplotlib colormap name (default `"YlOrRd"` here).
        figsize: Figure size in inches, `(width, height)`.
        alpha_floor: Opacity, between 0 and 1, of a cell with the smallest
            non-zero split count (default 0.15 here).

    Returns:
        None. The Figure is created but not returned.
    """
    _charts.plot_feature_heatmap(
        logs, top_k, features, smoothing_window, cmap, figsize, alpha_floor
    )
