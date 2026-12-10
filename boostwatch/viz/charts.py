# boostwatch/viz/charts.py
"""Chart functions that turn boostwatch logs into matplotlib Figures.

Every function here builds a new `matplotlib.figure.Figure` and returns it.
None of them call `plt.show()`, so you decide whether to display, save or
embed the figure. The top-level `boostwatch.plot_*` wrappers in
`boostwatch.viz.plotting` draw the same charts but return `None`.

Most functions take `logs`, the list returned by `observer.get_logs()` after
training: one `IterationLog` per boosting round, each holding the round's
trees (`TreeLog`), their splits (`SplitInfo`) and leaves (`LeafInfo`), and any
eval metrics. When a chart has nothing to draw (empty logs, no tree structure,
no metrics), it returns a small placeholder Figure with one turned-off axes and
a grey note explaining why, rather than raising. Each function's `Returns:`
section says exactly when.

What "gain" means depends on the framework:

- **LightGBM:** `split_gain` from the model dump (loss reduction of the split).
- **XGBoost:** the `gain` field of the tree dump (loss reduction of the split).
- **sklearn GBT and NGBoost:** the weighted impurity decrease of the node,
  `n_node * impurity - n_left * impurity_left - n_right * impurity_right`
  (not normalised).
- **CatBoost:** not a per-split measurement. Every split on a feature gets the
  same value, the feature's `get_feature_importance()` (PredictionValuesChange)
  divided by the number of splits on it, so a feature's total gain equals its
  global importance and the totals sum to about 100.

Gains are only comparable within one framework.

With `lgb.cv`, each round's log holds the trees of every fold, so split
counts, tree counts and gains are pooled over the folds (roughly `nfold` times
a single fit).

Examples:
    ```python
    import lightgbm as lgb
    from boostwatch import watch
    from boostwatch.viz import charts

    model = lgb.LGBMClassifier(n_estimators=100)
    observer = watch(model, feature_names=list(X_train.columns))
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
              callbacks=observer.callbacks())

    fig = charts.plot_summary(observer.get_logs())
    fig.savefig("summary.png", dpi=120, bbox_inches="tight")
    ```
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np

from ._helpers import (
    _iter_log,
    _split_feature,
    _split_gain,
    _get_framework,
    _all_equal,
    _note_axis,
    _constant_note,
    _resolve_feature_names,
    _feature_label,
)


def plot_splits_per_iteration(logs: List[Any]) -> plt.Figure:
    """Plot the total number of splits in each boosting iteration.

    Answers "are the trees getting simpler or more complex as training goes
    on?". The count for an iteration is the sum over all of that iteration's
    trees, so multiclass models (one tree per class per round) and `lgb.cv`
    logs (one tree per fold) show proportionally larger counts. A falling
    curve usually means the model has run out of useful splits. For depth
    and leaf counts rather than splits, use `plot_tree_complexity`.

    Args:
        logs: The list returned by `observer.get_logs()` (`IterationLog`
            objects). Legacy dict logs (the pre-0.2 `GBDTObserver` format,
            `{"iteration": int, "splits": [{"feature": int, "gain": float}]}`)
            are also accepted.

    Returns:
        If the split count varies, a 10 x 6 inch Figure with one axes: a line
        with markers, x = iteration number (`IterationLog.iteration`),
        y = number of splits, titled "Tree Complexity Over Time".

        If every iteration has the same count (always the case for CatBoost's
        symmetric trees and for sklearn GBT with a fixed `max_depth` that every
        tree reaches), an 8 x 3 inch placeholder Figure titled
        "Splits per Iteration — Constant" with a note giving the count. If
        that count is 0 (e.g. CatBoost logs before `observer.finalize(model)`),
        the note says no split data was found.

        Empty `logs` give an 8 x 3 inch placeholder Figure titled "Splits
        per Iteration" with the note "No logs to plot."

    Examples:
        ```python
        from boostwatch.viz.charts import plot_splits_per_iteration

        fig = plot_splits_per_iteration(observer.get_logs())
        fig.savefig("splits.png")
        ```
    """
    if not logs:
        fig, ax = plt.subplots(figsize=(8, 3))
        _note_axis(ax, "Splits per Iteration", "No logs to plot.")
        fig.tight_layout()
        return fig

    iterations = []
    split_counts = []
    for log in logs:
        iteration, splits = _iter_log(log)
        iterations.append(iteration)
        split_counts.append(len(splits))

    if _all_equal(split_counts):
        fig, ax = plt.subplots(figsize=(8, 3))
        _note_axis(
            ax,
            "Splits per Iteration \u2014 Constant",
            _constant_note(_get_framework(logs), "splits", split_counts[0], len(logs)),
        )
        fig.tight_layout()
        return fig

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(iterations, split_counts, marker="o")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Number of splits")
    ax.set_title("Tree Complexity Over Time")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_feature_usage_over_time(
    logs: List[Any], feature_names: Optional[List[str]] = None
) -> plt.Figure:
    """Plot how many times each feature is split on in each iteration.

    Answers "which features does the model rely on early in training, and
    which only later?". Every feature gets one line, so this works best with a
    small number of features. For many features, `plot_feature_heatmap` shows
    the same information (plus gain) for the top features only and stays
    readable.

    Args:
        logs: The list returned by `observer.get_logs()` (`IterationLog`
            objects). Legacy dict logs (the pre-0.2 `GBDTObserver` format) are
            also accepted, but carry no feature names, so `feature_names` is
            then required.
        feature_names: Names indexed by feature index; one line is drawn per
            name. If `None`, names are taken from the splits in `logs`,
            covering indices 0 up to the highest feature index that was split
            on (features above that index get no line). Indices without a
            stored name are labelled `f<index>`.

    Returns:
        A 12 x 8 inch Figure with one axes titled "Feature Usage Over Time":
        one line per feature, x = position in `logs` (0, 1, 2, ...; not
        `IterationLog.iteration`), y = number of splits on that feature in
        that iteration, summed over the iteration's trees. The legend sits
        outside the axes on the right.

        Empty `logs` give an 8 x 3 inch placeholder Figure with the note
        "No logs to plot."

    Raises:
        ValueError: If `logs` is not empty, `feature_names` is `None`, and no
            feature names are stored in the logs (legacy dict logs, or
            observers created without `feature_names` on data without column
            names).

    Examples:
        ```python
        from boostwatch.viz.charts import plot_feature_usage_over_time

        fig = plot_feature_usage_over_time(
            observer.get_logs(), feature_names=list(X_train.columns)
        )
        ```
    """
    if not logs:
        fig, ax = plt.subplots(figsize=(8, 3))
        _note_axis(ax, "Feature Usage Over Time", "No logs to plot.")
        fig.tight_layout()
        return fig
    names = _resolve_feature_names(logs, feature_names)
    if not names:
        raise ValueError("feature_names must be provided when logs do not contain feature names.")

    n_features = len(names)
    n_iters = len(logs)
    usage_matrix = np.zeros((n_iters, n_features))

    for i, log in enumerate(logs):
        _, splits = _iter_log(log)
        for split in splits:
            f = _split_feature(split)
            if 0 <= f < n_features:
                usage_matrix[i, f] += 1

    fig, ax = plt.subplots(figsize=(12, 8))
    for f in range(n_features):
        ax.plot(range(n_iters), usage_matrix[:, f], label=names[f], linewidth=2)

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Split Count")
    ax.set_title("Feature Usage Over Time")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_feature_stats(
    stats: Any, feature_names: Optional[List[str]] = None
) -> plt.Figure:
    """Plot split count, total gain and average gain per feature, side by side.

    Answers "which features matter, and is that because they are split on
    often or because each split is valuable?". A feature with many splits but
    a low average gain is used for fine adjustments; one with few splits but a
    high average gain makes a few decisive cuts. For the same numbers as a
    table, use `get_feature_stats`. For how usage changes over training, use
    `plot_feature_heatmap`.

    The meaning of gain depends on the framework (see the module docstring).
    For CatBoost, total gain is the feature's global importance and every
    split of a feature has the same gain. For `lgb.cv` logs, counts and gains
    are pooled over the folds.

    Args:
        stats: Either the dict returned by
            `boostwatch.compute_feature_stats` (feature index ->
            `{"count", "total_gain", "avg_gain", "name"}`), or the list
            returned by `observer.get_logs()`, in which case the stats are
            computed here. Legacy dict logs are also accepted.
        feature_names: Names indexed by feature index. Used for the bar
            labels; when `stats` is a list of logs, also passed to
            `compute_feature_stats`, which then adds a zero bar for every named
            feature that was never split on. If `None`, labels come from the
            names stored in the stats or splits, falling back to `f<index>`,
            and only features that were split on are shown. Feature index
            `-1` (unparseable splits) is labelled `(unknown)`.

    Returns:
        An 18 x 5 inch Figure with three horizontal bar charts in one row,
        sharing the same feature order (ascending feature index, bottom to
        top):

        1. "Split Frequency": x = number of splits on the feature.
        2. "Total Gain": x = sum of the gain of those splits.
        3. "Average Gain per Split": x = total gain / split count (0 for
            features never split on).

        With empty logs or an empty stats dict (e.g. no splits and no
        `feature_names`), an 8 x 3 inch placeholder Figure titled "Feature
        Statistics" with the note "No logs to plot." is returned instead.

    Examples:
        ```python
        from boostwatch.viz.charts import plot_feature_stats

        names = list(X_train.columns)
        fig = plot_feature_stats(observer.get_logs(), feature_names=names)
        ```
    """
    if not isinstance(stats, dict):
        from ..analysis.feature_stats import compute_feature_stats

        stats = compute_feature_stats(stats, feature_names)

    if not stats:
        fig, ax = plt.subplots(figsize=(8, 3))
        _note_axis(ax, "Feature Statistics", "No logs to plot.")
        fig.tight_layout()
        return fig

    sorted_keys = sorted(stats.keys())
    names_list = []
    counts = []
    gains = []
    avg_gains = []

    for i in sorted_keys:
        s = stats[i]
        label = _feature_label(i, feature_names, s.get("name"))
        names_list.append(label)
        counts.append(s["count"])
        gains.append(s["total_gain"])
        avg_gains.append(s["avg_gain"])

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].barh(names_list, counts)
    axes[0].set_title("Split Frequency")
    axes[0].set_xlabel("Count")

    axes[1].barh(names_list, gains)
    axes[1].set_title("Total Gain")
    axes[1].set_xlabel("Gain")

    axes[2].barh(names_list, avg_gains)
    axes[2].set_title("Average Gain per Split")
    axes[2].set_xlabel("Average Gain")

    fig.tight_layout()
    return fig


def plot_confidence_distribution(confidence: np.ndarray, bins: int = 10) -> plt.Figure:
    """Plot a histogram of per-sample prediction confidence.

    Unlike the other charts, this one does not use boostwatch logs: you
    compute the confidence yourself from the trained model, typically the
    highest predicted class probability per sample. A pile-up near the top
    means the model is mostly sure of itself; a broad spread means many
    borderline predictions. To see whether low confidence goes with wrong
    predictions, use `plot_confidence_vs_errors`.

    Args:
        confidence: 1-D array of confidence values, one per sample (e.g.
            `model.predict_proba(X).max(axis=1)`). Any numeric range works;
            the bins span the data's minimum to maximum.
        bins: Number of equal-width histogram bins.

    Returns:
        A 10 x 6 inch Figure with one axes titled
        "Prediction Confidence Distribution": a histogram with x = confidence
        and y = number of samples in each bin. An empty array gives an empty
        histogram, not a placeholder.

    Examples:
        ```python
        from boostwatch.viz.charts import plot_confidence_distribution

        confidence = model.predict_proba(X_test).max(axis=1)
        fig = plot_confidence_distribution(confidence, bins=20)
        ```
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(confidence, bins=bins, edgecolor="black", alpha=0.7)
    ax.set_title("Prediction Confidence Distribution")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Frequency")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_confidence_vs_errors(confidence: np.ndarray, errors: np.ndarray) -> plt.Figure:
    """Plot each sample's confidence, coloured by whether it was misclassified.

    Answers "are the model's mistakes the low-confidence predictions?". If the
    misclassified points sit mostly at low confidence, confidence is a usable
    signal for flagging uncertain predictions; errors at high confidence point
    to confidently wrong regions of the data. Like
    `plot_confidence_distribution`, this does not use boostwatch logs.

    Args:
        confidence: 1-D array of confidence values, one per sample (e.g.
            `model.predict_proba(X).max(axis=1)`).
        errors: 1-D array of the same length, truthy where the prediction is
            wrong (e.g. `model.predict(X) != y`). Booleans or numbers; the
            values are mapped onto the `coolwarm` colormap, so with booleans
            correct samples are blue and errors are red.

    Returns:
        A 12 x 6 inch Figure with two axes: the scatter plot titled
        "Confidence vs Errors" (x = sample index, i.e. position in the arrays;
        y = confidence) and a colorbar labelled
        "Error (True = Misclassified)". Empty arrays give an empty scatter,
        not a placeholder.

    Examples:
        ```python
        from boostwatch.viz.charts import plot_confidence_vs_errors

        proba = model.predict_proba(X_test)
        fig = plot_confidence_vs_errors(
            proba.max(axis=1), proba.argmax(axis=1) != y_test
        )
        ```
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    scatter = ax.scatter(range(len(confidence)), confidence, c=errors, cmap="coolwarm", alpha=0.7)
    ax.set_title("Confidence vs Errors")
    ax.set_xlabel("Sample Index")
    ax.set_ylabel("Confidence")
    fig.colorbar(scatter, ax=ax, label="Error (True = Misclassified)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_tree_complexity(logs: List[Any]) -> plt.Figure:
    """Plot the average tree depth and leaf count in each iteration.

    Answers "how big are the trees, and does that change during training?".
    Values are averaged over the iteration's trees (one per class for
    multiclass, one per fold and class for `lgb.cv`). Trees that stop well
    short of `max_depth` / `num_leaves` late in training suggest the model has
    little left to learn. For raw split counts per iteration use
    `plot_splits_per_iteration`; for where in the tree the splits happen use
    `plot_split_depth_dist`.

    Args:
        logs: The list returned by `observer.get_logs()` (`IterationLog`
            objects). Legacy dict logs carry no tree structure and always give
            the placeholder.

    Returns:
        A 14 x 5 inch Figure with two axes side by side:

        1. "Average Tree Depth per Iteration": x = iteration number, y = mean
            tree depth (edges from root to deepest leaf).
        2. "Average Leaf Count per Iteration": x = iteration number, y = mean
            number of leaves.

        A panel whose values vary by less than 0.5 over the whole run is
        replaced by a note ("Tree Depth — Constant" / "Leaf Count —
        Constant") giving the rounded value, with a framework-specific
        explanation for CatBoost (symmetric trees, fixed depth, 2^depth
        leaves), XGBoost and sklearn GBT (depth) and LightGBM (leaves).

        If no iteration has any trees (empty logs, legacy dict logs, CatBoost
        logs before `observer.finalize(model)`), an 8 x 3 inch placeholder
        Figure with the note "No tree structure data available in logs."

    Examples:
        ```python
        from boostwatch.viz.charts import plot_tree_complexity

        fig = plot_tree_complexity(observer.get_logs())
        ```
    """
    from ..analysis.tree_analysis import compute_tree_stats

    stats = compute_tree_stats(logs)
    if not stats["iterations"]:
        fig, ax = plt.subplots(figsize=(8, 3))
        _note_axis(ax, "Tree Complexity", "No tree structure data available in logs.")
        fig.tight_layout()
        return fig

    framework = _get_framework(logs)
    n_iters = len(logs)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    if _all_equal(stats["avg_depth"]):
        value = round(stats["avg_depth"][0])
        _note_axis(axes[0], "Tree Depth \u2014 Constant",
                   _constant_note(framework, "depth", value, n_iters))
    else:
        axes[0].plot(stats["iterations"], stats["avg_depth"], marker="o", color="steelblue")
        axes[0].set_title("Average Tree Depth per Iteration")
        axes[0].set_xlabel("Iteration")
        axes[0].set_ylabel("Avg Depth")
        axes[0].grid(True, alpha=0.3)

    if _all_equal(stats["avg_leaves"]):
        value = round(stats["avg_leaves"][0])
        _note_axis(axes[1], "Leaf Count \u2014 Constant",
                   _constant_note(framework, "leaves", value, n_iters))
    else:
        axes[1].plot(stats["iterations"], stats["avg_leaves"], marker="o", color="darkorange")
        axes[1].set_title("Average Leaf Count per Iteration")
        axes[1].set_xlabel("Iteration")
        axes[1].set_ylabel("Avg Leaves")
        axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def plot_summary(logs: List[Any], feature_names: Optional[List[str]] = None) -> plt.Figure:
    """Plot a one-row overview of a training run.

    The quickest first look at a run: tree size, the most used features and
    the eval metrics in one Figure. Each panel is a condensed version of a
    dedicated chart (`plot_splits_per_iteration`, `plot_tree_complexity`,
    `plot_feature_stats`, `plot_learning_curve`); use those for more detail,
    or `boostwatch.viz.report.generate_report` for everything in one HTML
    file. `observer.plot_summary()` draws this chart for an observer.

    Args:
        logs: The list returned by `observer.get_logs()` (`IterationLog`
            objects). Legacy dict logs are also accepted; they give only the
            splits panel, the "N/A" depth panel and, if names are available,
            the feature panel.
        feature_names: Names indexed by feature index, used for the feature
            panel's labels. If `None`, names stored in the splits are used.
            If no names are available either way, the feature panel is left
            out.

    Returns:
        A Figure titled "Boostwatch Training Summary" with 2 to 4 panels in
        one row, 6 inches wide each and 5 inches tall, in this order:

        1. Splits per iteration (x = iteration, y = total splits). Replaced
            by a "Constant" note if the count never changes, as in
            `plot_splits_per_iteration`.
        2. Average tree depth per iteration. Replaced by a "Constant" note if
            it never changes, or titled "Avg Tree Depth (N/A)" and left blank
            if the logs have no tree structure.
        3. "Feature Split Frequency (Top N)": horizontal bars of the up to 15
            most split-on features, most used at the top. Present whenever
            feature names are available (given, or stored in the splits). If
            no split was logged, the bars are all zero.
        4. "Eval Metrics": one line per metric found in the first log's
            `metrics` (x = iteration, y = metric value). Only present when the
            first log has metrics, so never for NGBoost or legacy dict logs.

        Empty `logs` give an 8 x 3 inch placeholder Figure titled "Boostwatch
        Training Summary" with the note "No logs to plot." instead, whether
        or not `feature_names` is given.

    Examples:
        ```python
        from boostwatch.viz.charts import plot_summary

        fig = plot_summary(observer.get_logs(), list(X_train.columns))
        fig.savefig("summary.png", bbox_inches="tight")
        ```
    """
    from ..analysis.feature_stats import compute_feature_stats
    from ..analysis.tree_analysis import compute_tree_stats

    if not logs:
        fig, ax = plt.subplots(figsize=(8, 3))
        _note_axis(ax, "Boostwatch Training Summary", "No logs to plot.")
        fig.tight_layout()
        return fig

    names = _resolve_feature_names(logs, feature_names)
    stats = compute_feature_stats(logs, names or None)
    tree_stats = compute_tree_stats(logs)
    framework = _get_framework(logs)
    n_iters = len(logs)

    iterations = []
    split_counts = []
    for log in logs:
        it, splits = _iter_log(log)
        iterations.append(it)
        split_counts.append(len(splits))

    metric_names: List[str] = []
    if logs and hasattr(logs[0], "metrics"):
        metric_names = list(logs[0].metrics.keys())

    n_panels = 2 + (1 if names else 0) + (1 if metric_names else 0)
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5))
    if n_panels == 1:
        axes = [axes]

    panel = 0

    # Panel 1: splits per iteration
    if _all_equal(split_counts):
        _note_axis(axes[panel], "Splits per Iteration \u2014 Constant",
                   _constant_note(framework, "splits", split_counts[0], n_iters))
    else:
        axes[panel].plot(iterations, split_counts, marker="o", color="steelblue")
        axes[panel].set_title("Splits per Iteration")
        axes[panel].set_xlabel("Iteration")
        axes[panel].set_ylabel("Splits")
        axes[panel].grid(True, alpha=0.3)
    panel += 1

    # Panel 2: avg tree depth
    if tree_stats["iterations"] and _all_equal(tree_stats["avg_depth"]):
        value = round(tree_stats["avg_depth"][0])
        _note_axis(axes[panel], "Tree Depth \u2014 Constant",
                   _constant_note(framework, "depth", value, n_iters))
    elif tree_stats["iterations"]:
        axes[panel].plot(tree_stats["iterations"], tree_stats["avg_depth"],
                         marker="o", color="darkorange")
        axes[panel].set_title("Avg Tree Depth")
        axes[panel].set_xlabel("Iteration")
        axes[panel].set_ylabel("Depth")
        axes[panel].grid(True, alpha=0.3)
    else:
        axes[panel].set_title("Avg Tree Depth (N/A)")
        axes[panel].axis("off")
    panel += 1

    # Panel 3: feature split frequency (top 15)
    if names and stats:
        sorted_feats = sorted(stats.items(), key=lambda x: x[1]["count"], reverse=True)[:15]
        feat_labels = [
            _feature_label(i, names, stats[i].get("name"))
            for i, _ in sorted_feats
        ]
        feat_counts = [s["count"] for _, s in sorted_feats]
        axes[panel].barh(feat_labels[::-1], feat_counts[::-1], color="mediumseagreen")
        axes[panel].set_title("Feature Split Frequency (Top {})".format(len(sorted_feats)))
        axes[panel].set_xlabel("Count")
        axes[panel].grid(True, alpha=0.3)
        panel += 1

    # Panel 4: eval metrics
    if metric_names:
        for metric in metric_names:
            metric_iters = []
            metric_vals = []
            for log in logs:
                if hasattr(log, "metrics") and metric in log.metrics:
                    metric_iters.append(log.iteration)
                    metric_vals.append(log.metrics[metric])
            if metric_vals:
                axes[panel].plot(metric_iters, metric_vals, marker="o", label=metric)
        axes[panel].set_title("Eval Metrics")
        axes[panel].set_xlabel("Iteration")
        axes[panel].legend(fontsize=8)
        axes[panel].grid(True, alpha=0.3)

    fig.suptitle("Boostwatch Training Summary", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_feature_heatmap(
    logs: List[Any],
    top_k: int = 15,
    features: Optional[List] = None,
    smoothing_window: int = 10,
    cmap: str = "viridis",
    figsize: tuple = (14, 8),
    alpha_floor: float = 0.10,
) -> plt.Figure:
    """Plot a feature-by-iteration heatmap of gain share and split count.

    Answers "when during training does each feature matter, and do its splits
    pay off?". Each cell (one feature, one iteration) encodes two values:

    - **Colour:** the feature's *gain share* of the iteration, i.e. the gain
      of its splits divided by the gain of all splits in that iteration
      (including features not shown), scaled so the largest cell in the
      chart is the top of the colormap.
    - **Opacity:** the feature's *split count* in the iteration, scaled so
      the largest count in the chart is fully opaque. Cells with at least one
      split are never fainter than `alpha_floor`; cells with no splits are
      fully transparent.

    So a faint cell means "rarely picked" and a vivid one "picked often", and
    the colour tells you whether those splits carried much of the gain. It
    reads better than `plot_feature_usage_over_time` once there are more than
    a handful of features. For CatBoost every split of a feature has the same
    gain (see the module docstring), so colour there mostly tracks split
    count weighted by global importance.

    Args:
        logs: The list returned by `observer.get_logs()` (`IterationLog`
            objects). Legacy dict logs are also accepted; their rows are
            labelled `f<index>` because they carry no names.
        top_k: When `features` is `None`, show the `top_k` features with the
            highest total gain over the whole run.
        features: Features to show, in this order (top to bottom), instead of
            the top `top_k`. Either all names (as stored in the splits; names
            that don't match are silently dropped) or all integer feature
            indices (not checked: an index that was never split on gives an
            empty row). The type of the first element decides which.
            `None` selects by `top_k`.
        smoothing_window: Width, in iterations, of a centred rolling mean
            applied to both gain share and split count along each row before
            scaling. Smoothing is skipped when this is 1 or less, or when the
            run has fewer iterations than the window (the title still shows
            `(smoothing=N)` whenever the value is above 1).
        cmap: Name of a registered matplotlib colormap for the gain share,
            e.g. `"viridis"`, `"magma"`, `"YlOrRd"`.
        figsize: Figure size in inches, `(width, height)`.
        alpha_floor: Opacity, between 0 and 1, of a cell with the smallest
            non-zero split count.

    Returns:
        A Figure of size `figsize` (constrained layout) titled
        "Feature Gain Share × Split Count over Training", with
        `(smoothing=N)` appended when `smoothing_window > 1`. It has five
        axes:

        - Top left: total gain of all splits per iteration (filled line,
            y label "Total Gain"), aligned with the heatmap's columns.
        - Bottom left: the heatmap. Rows are the selected features (by
            default in descending total gain), labelled with their stored name
            or `f<index>` (`(unknown)` for index `-1`); columns are
            iterations, with about ten x tick
            labels showing `IterationLog.iteration`.
        - Right: a square 2-D legend (x = gain share from 0 to the chart's
            maximum, y = splits per iteration from 0 to the maximum, after
            smoothing), with two blank axes above and below it as spacers.

        An 8 x 3 inch placeholder Figure titled "Feature Heatmap" is returned
        instead when `logs` is empty ("No logs to plot."), when the logs
        contain no splits, e.g. CatBoost before `observer.finalize(model)`
        ("No split data in logs ..."), or when `features` selects nothing
        ("No matching features found.").

    Raises:
        ValueError: If `cmap` is not a registered colormap name (raised by
            matplotlib).

    Examples:
        ```python
        from boostwatch.viz.charts import plot_feature_heatmap

        logs = observer.get_logs()
        fig = plot_feature_heatmap(logs, top_k=10, smoothing_window=5)

        # Specific features, no smoothing
        fig = plot_feature_heatmap(
            logs, features=["petal length (cm)", "petal width (cm)"],
            smoothing_window=1,
        )
        ```
    """
    import pandas as pd
    from matplotlib import gridspec, colors as mcolors

    if not logs:
        fig, ax = plt.subplots(figsize=(8, 3))
        _note_axis(ax, "Feature Heatmap", "No logs to plot.")
        fig.tight_layout()
        return fig

    n_iters = len(logs)

    names_map: Dict[int, str] = {}
    for log in logs:
        if hasattr(log, "trees"):
            for tree in log.trees:
                for split in tree.splits:
                    if getattr(split, "feature_name", None) and split.feature_index >= 0:
                        names_map[split.feature_index] = split.feature_name

    total_feat_gain: Dict[int, float] = {}
    for log in logs:
        _, splits = _iter_log(log)
        for split in splits:
            f = _split_feature(split)
            g = _split_gain(split)
            total_feat_gain[f] = total_feat_gain.get(f, 0.0) + g

    if not total_feat_gain:
        fig, ax = plt.subplots(figsize=(8, 3))
        _note_axis(ax, "Feature Heatmap",
                   "No split data in logs — tree structure may not be populated yet.")
        fig.tight_layout()
        return fig

    name_to_idx: Dict[str, int] = {v: k for k, v in names_map.items()}

    if features is not None:
        if features and isinstance(features[0], str):
            selected = [name_to_idx[f] for f in features if f in name_to_idx]
        else:
            selected = [int(f) for f in features]
    else:
        by_gain = sorted(total_feat_gain, key=lambda f: total_feat_gain[f], reverse=True)
        selected = by_gain[:top_k]

    if not selected:
        fig, ax = plt.subplots(figsize=(8, 3))
        _note_axis(ax, "Feature Heatmap", "No matching features found.")
        fig.tight_layout()
        return fig

    n_selected = len(selected)
    selected_set = set(selected)

    gain_share = np.zeros((n_selected, n_iters))
    count_mat = np.zeros((n_selected, n_iters))
    total_gain_per_iter = np.zeros(n_iters)
    iter_numbers: List[int] = []

    for col, log in enumerate(logs):
        it, splits = _iter_log(log)
        iter_numbers.append(int(it))
        feat_gain: Dict[int, float] = {}
        feat_count: Dict[int, int] = {}
        iter_total = 0.0
        for split in splits:
            f = _split_feature(split)
            g = _split_gain(split)
            iter_total += g
            if f in selected_set:
                feat_gain[f] = feat_gain.get(f, 0.0) + g
                feat_count[f] = feat_count.get(f, 0) + 1
        total_gain_per_iter[col] = iter_total
        for row, f in enumerate(selected):
            gain_share[row, col] = (
                feat_gain.get(f, 0.0) / iter_total if iter_total > 0 else 0.0
            )
            count_mat[row, col] = float(feat_count.get(f, 0))

    if smoothing_window > 1 and n_iters >= smoothing_window:
        for row in range(n_selected):
            gain_share[row] = (
                pd.Series(gain_share[row])
                .rolling(smoothing_window, min_periods=1, center=True)
                .mean()
                .to_numpy()
            )
            count_mat[row] = (
                pd.Series(count_mat[row])
                .rolling(smoothing_window, min_periods=1, center=True)
                .mean()
                .to_numpy()
            )

    gain_max = gain_share.max() if gain_share.max() > 0 else 1.0
    count_max = count_mat.max() if count_mat.max() > 0 else 1.0
    gain_norm = gain_share / gain_max
    count_norm = count_mat / count_max

    cmap_obj = plt.get_cmap(cmap)
    rgba = cmap_obj(gain_norm)
    alpha = alpha_floor + (1.0 - alpha_floor) * count_norm
    alpha[count_mat == 0] = 0.0
    rgba[..., 3] = alpha

    feat_labels = [_feature_label(f, stored_name=names_map.get(f)) for f in selected]
    tick_step = max(1, n_iters // 10)
    tick_positions = list(range(0, n_iters, tick_step))
    tick_labels = [str(iter_numbers[i]) for i in tick_positions]

    fig = plt.figure(figsize=figsize, layout="constrained")
    gs = gridspec.GridSpec(
        2, 2,
        height_ratios=[1, 5],
        width_ratios=[8, 1],
        hspace=0.06, wspace=0.04,
        figure=fig,
    )
    ax_curve = fig.add_subplot(gs[0, 0])
    ax_heat = fig.add_subplot(gs[1, 0])

    # Right column: stack a square 2D bivariate legend in the middle, blank above/below.
    legend_gs = gs[:, 1].subgridspec(3, 1, height_ratios=[1, 2, 4], hspace=0.0)
    fig.add_subplot(legend_gs[0]).axis("off")
    ax_legend = fig.add_subplot(legend_gs[1])
    fig.add_subplot(legend_gs[2]).axis("off")

    ax_curve.fill_between(range(n_iters), total_gain_per_iter, alpha=0.25, color="steelblue")
    ax_curve.plot(range(n_iters), total_gain_per_iter, color="steelblue", linewidth=1.2)
    ax_curve.set_xlim(-0.5, n_iters - 0.5)
    ax_curve.set_xticks([])
    ax_curve.set_ylabel("Total\nGain", fontsize=8, labelpad=4)
    ax_curve.tick_params(axis="y", labelsize=7)
    ax_curve.grid(True, alpha=0.2)

    ax_heat.imshow(rgba, aspect="auto", interpolation="nearest")
    ax_heat.set_yticks(range(n_selected))
    ax_heat.set_yticklabels(feat_labels, fontsize=9)
    ax_heat.set_xticks(tick_positions)
    ax_heat.set_xticklabels(tick_labels, fontsize=8)
    ax_heat.set_xlabel("Iteration", fontsize=10)

    # Bivariate 2D legend: hue along x (gain share), alpha along y (splits / iter).
    legend_res = 96
    GX, CY = np.meshgrid(np.linspace(0, 1, legend_res), np.linspace(0, 1, legend_res))
    legend_rgba = cmap_obj(GX)
    legend_rgba[..., 3] = alpha_floor + (1.0 - alpha_floor) * CY
    ax_legend.imshow(legend_rgba, origin="lower", extent=(0, 1, 0, 1), aspect="equal")
    ax_legend.set_xticks([0, 1])
    ax_legend.set_xticklabels(["0", "{:g}".format(round(gain_max, 2))], fontsize=7)
    ax_legend.set_yticks([0, 1])
    ax_legend.set_yticklabels(["0", "{:g}".format(round(count_max, 2))], fontsize=7)
    ax_legend.tick_params(length=2, pad=2)
    ax_legend.set_xlabel("gain share", fontsize=8, labelpad=2)
    ax_legend.set_ylabel("splits / iter", fontsize=8, labelpad=2)
    for spine in ax_legend.spines.values():
        spine.set_linewidth(0.5)
        spine.set_color("#666")

    title = "Feature Gain Share × Split Count over Training"
    if smoothing_window > 1:
        title += "  (smoothing={})".format(smoothing_window)
    fig.suptitle(title, fontsize=12, fontweight="bold")
    return fig


def plot_learning_curve(logs: List[Any]) -> plt.Figure:
    """Plot the eval metrics logged at each boosting iteration.

    Answers "is the model still improving, and is it overfitting?". A
    validation curve that flattens or turns up while the training curve keeps
    falling is the usual sign to stop earlier. Metrics are only logged when
    you pass an eval set to `fit()` (LightGBM, XGBoost, CatBoost), except for
    sklearn GBT, whose observer logs the per-stage losses sklearn records
    (`"train-loss"`, plus `"oob-loss"` with `subsample < 1` on scikit-learn
    1.3 and later). NGBoost observers never log metrics.

    Metric names follow `"<dataset>-<metric>"`, e.g.
    `"valid_0-multi_logloss"` (LightGBM), `"validation_0-logloss"`
    (XGBoost), `"learn-MultiClass"` and `"validation-MultiClass"`
    (CatBoost). For `lgb.cv` logs the values are the fold means.

    Args:
        logs: The list returned by `observer.get_logs()` (`IterationLog`
            objects). Legacy dict logs have no metrics and give the
            placeholder.

    Returns:
        A 10 x 5 inch Figure with one axes titled "Learning Curve": one line
        per metric key found in the *first* log's `metrics` (keys that only
        appear in later logs are not drawn), x = iteration number
        (`IterationLog.iteration`), y = metric value, with a legend. All
        metrics share one y axis, so metrics on very different scales can
        flatten each other.

        If `logs` is empty or the first log has no metrics, an 8 x 3 inch
        placeholder Figure with the note "No eval metrics found in logs."
        and a hint to pass an eval set.

    Examples:
        ```python
        import xgboost as xgb
        from boostwatch import watch
        from boostwatch.viz.charts import plot_learning_curve

        model = xgb.XGBClassifier(n_estimators=200)
        observer = watch(model, feature_names=list(X_train.columns))
        model.set_params(callbacks=observer.callbacks())
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

        fig = plot_learning_curve(observer.get_logs())
        ```
    """
    metric_names: List[str] = []
    if logs and hasattr(logs[0], "metrics"):
        metric_names = list(logs[0].metrics.keys())

    if not metric_names:
        fig, ax = plt.subplots(figsize=(8, 3))
        _note_axis(
            ax, "Learning Curve",
            "No eval metrics found in logs.\n\n"
            "Pass an eval set to your model's fit() call\n"
            "(e.g. eval_set=[(X_val, y_val)] for XGBoost/LightGBM).",
        )
        fig.tight_layout()
        return fig

    fig, ax = plt.subplots(figsize=(10, 5))
    for metric in metric_names:
        iters = []
        vals = []
        for log in logs:
            if hasattr(log, "metrics") and metric in log.metrics:
                iters.append(log.iteration)
                vals.append(log.metrics[metric])
        if vals:
            ax.plot(iters, vals, marker="o", markersize=3, label=metric, linewidth=1.5)

    ax.set_title("Learning Curve")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Metric Value")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_leaf_distribution(logs: List[Any]) -> plt.Figure:
    """Plot a histogram of the output values of every leaf in every tree.

    Answers "how large are the corrections each tree makes?". Most leaf
    values cluster near zero in a well-regularised model; a wide spread or
    heavy tails mean individual trees make big jumps, which a lower learning
    rate or stronger regularisation would damp. Values are the leaf outputs
    as each framework stores them in its tree dump, so they are only
    comparable within one framework. For the values and per-leaf sample
    counts as data, use
    `get_leaf_distribution`.

    **CatBoost multiclass:** each leaf holds one value per class; boostwatch
    stores their mean absolute value, so the histogram is non-negative and
    not comparable with signed single-output leaf values.

    Args:
        logs: The list returned by `observer.get_logs()` (`IterationLog`
            objects). Legacy dict logs have no leaves and give the
            placeholder.

    Returns:
        A 10 x 5 inch Figure with one axes titled
        "Leaf Output Value Distribution": a 40-bin histogram, x = leaf value,
        y = number of leaves (each leaf counts once, however many samples
        reach it).

        If the logs contain no leaves (empty logs, legacy dict logs, CatBoost
        logs before `observer.finalize(model)`), an 8 x 3 inch placeholder
        Figure with the note "No leaf data found in logs."

    Examples:
        ```python
        from boostwatch.viz.charts import plot_leaf_distribution

        fig = plot_leaf_distribution(observer.get_logs())
        ```
    """
    from ..analysis.tree_analysis import compute_leaf_distribution

    dist = compute_leaf_distribution(logs)
    if not dist["leaf_values"]:
        fig, ax = plt.subplots(figsize=(8, 3))
        _note_axis(ax, "Leaf Distribution", "No leaf data found in logs.")
        fig.tight_layout()
        return fig

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(dist["leaf_values"], bins=40, edgecolor="none", alpha=0.8, color="steelblue")
    ax.set_title("Leaf Output Value Distribution")
    ax.set_xlabel("Leaf Value")
    ax.set_ylabel("Count")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_split_depth_dist(logs: List[Any]) -> plt.Figure:
    """Plot how many splits occur at each depth level, over all trees.

    Answers "how deep do the trees actually grow?". Depth 0 is the root
    split. A full binary tree doubles its splits at every level, so bars that
    stop doubling show where trees stop growing. sklearn GBT trees that reach
    `max_depth` double exactly at every level, while CatBoost's symmetric
    trees have exactly one split per tree at every level, giving bars of
    equal height. For per-iteration averages, use `plot_tree_complexity`;
    for the numbers, `get_split_depth_distribution`.

    Args:
        logs: The list returned by `observer.get_logs()` (`IterationLog`
            objects). Legacy dict logs have no depth information and give the
            placeholder.

    Returns:
        An 8 x 5 inch Figure with one axes titled "Splits per Depth Level":
        one bar per depth (x = depth, ticks at every depth present;
        y = total number of splits at that depth, summed over all trees of
        all iterations, and over folds for `lgb.cv` logs).

        If the logs contain no splits (empty logs, legacy dict logs, CatBoost
        logs before `observer.finalize(model)`), an 8 x 3 inch placeholder
        Figure with the note "No split depth data found in logs."

    Examples:
        ```python
        from boostwatch.viz.charts import plot_split_depth_dist

        fig = plot_split_depth_dist(observer.get_logs())
        ```
    """
    from ..analysis.tree_analysis import compute_split_depth_distribution

    dist = compute_split_depth_distribution(logs)
    if not dist:
        fig, ax = plt.subplots(figsize=(8, 3))
        _note_axis(ax, "Split Depth Distribution", "No split depth data found in logs.")
        fig.tight_layout()
        return fig

    depths = sorted(dist.keys())
    counts = [dist[d] for d in depths]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(depths, counts, color="mediumseagreen", edgecolor="none")
    ax.set_title("Splits per Depth Level")
    ax.set_xlabel("Depth")
    ax.set_ylabel("Total Splits")
    ax.set_xticks(depths)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    return fig
