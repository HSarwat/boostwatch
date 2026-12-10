"""Every public chart and data-export function must run on real logs."""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest
from sklearn.ensemble import GradientBoostingClassifier

import boostwatch
from boostwatch import watch
from boostwatch.viz import charts


@pytest.fixture(scope="module")
def observer():
    from sklearn.datasets import load_breast_cancer
    import pandas as pd

    d = load_breast_cancer()
    X = pd.DataFrame(d.data, columns=d.feature_names)
    obs = watch(GradientBoostingClassifier(n_estimators=10), feature_names=list(X.columns))
    obs.fit(X, d.target)
    return obs


LOG_CHARTS = [
    "plot_splits_per_iteration",
    "plot_feature_usage_over_time",
    "plot_tree_complexity",
    "plot_summary",
    "plot_feature_heatmap",
    "plot_learning_curve",
    "plot_leaf_distribution",
    "plot_split_depth_dist",
]


@pytest.mark.parametrize("name", LOG_CHARTS)
def test_chart_returns_figure(name, observer):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        fig = getattr(charts, name)(observer.get_logs())
    assert isinstance(fig, plt.Figure)


@pytest.mark.parametrize("name", LOG_CHARTS)
def test_chart_handles_empty_logs(name):
    assert isinstance(getattr(charts, name)([]), plt.Figure)


def test_plot_feature_stats_accepts_stats_or_logs(observer):
    logs = observer.get_logs()
    names = observer.feature_names
    from_stats = charts.plot_feature_stats(boostwatch.compute_feature_stats(logs, names), names)
    from_logs = charts.plot_feature_stats(logs, names)
    labels = lambda fig: [t.get_text() for t in fig.axes[0].get_yticklabels()]
    assert labels(from_logs) == labels(from_stats)
    assert set(labels(from_logs)) <= set(names)


def test_confidence_charts():
    conf = np.random.RandomState(0).rand(50)
    errors = conf < 0.3
    assert isinstance(charts.plot_confidence_distribution(conf), plt.Figure)
    assert isinstance(charts.plot_confidence_vs_errors(conf, errors), plt.Figure)


@pytest.mark.parametrize(
    "name",
    [
        "get_feature_stats",
        "get_iteration_metrics",
        "get_tree_stats",
        "get_split_depth_distribution",
        "get_leaf_distribution",
    ],
)
def test_data_export(name, observer):
    assert getattr(boostwatch, name)(observer.get_logs()) is not None


@pytest.mark.parametrize("interactive", [True, False])
def test_generate_report_restores_interactive_mode(interactive, observer):
    was = plt.isinteractive()
    try:
        plt.ion() if interactive else plt.ioff()
        boostwatch.generate_report(observer.get_logs(), feature_names=observer.feature_names)
        assert plt.isinteractive() == interactive
    finally:
        plt.ion() if was else plt.ioff()


def test_generate_report_escapes_user_text(observer, monkeypatch):
    from boostwatch.core.log_schema import IterationLog

    logs = [IterationLog(iteration=0, framework="<i>fw</i>", num_trees=0)]

    def boom(*args, **kwargs):
        raise RuntimeError("<script>x</script>")

    monkeypatch.setattr(charts, "plot_tree_complexity", boom)
    html = boostwatch.generate_report(
        logs, title="A <b>&</b> B", include=["tree_complexity"]
    )
    assert "<b>&</b>" not in html
    assert html.count("A &lt;b&gt;&amp;&lt;/b&gt; B") == 2
    assert "<i>fw</i>" not in html and "&lt;i&gt;fw&lt;/i&gt;" in html
    assert "<script>" not in html
    assert "Not available: &lt;script&gt;x&lt;/script&gt;" in html


def _logs_with_unknown_feature():
    from boostwatch.core.log_schema import IterationLog, SplitInfo, TreeLog

    splits = [
        SplitInfo(feature_index=-1, feature_name="raw", threshold=0.0, gain=2.0, depth=0),
        SplitInfo(feature_index=1, feature_name="b", threshold=0.0, gain=1.0, depth=1),
    ]
    tree = TreeLog(tree_index=0, num_leaves=3, depth=2, splits=splits, leaves=[])
    return [IterationLog(iteration=0, framework="x", num_trees=1, trees=[tree])]


def test_unknown_feature_index_never_gets_a_real_name():
    logs = _logs_with_unknown_feature()
    names = ["a", "b", "c"]
    stats = boostwatch.compute_feature_stats(logs, names)
    assert stats[-1]["name"] is None
    assert stats[1]["name"] == "b"

    labels = lambda ax: [t.get_text() for t in ax.get_yticklabels()]
    fs = charts.plot_feature_stats(stats, names)
    assert "(unknown)" in labels(fs.axes[0]) and labels(fs.axes[0]).count("c") == 1
    summary = charts.plot_summary(logs, names)
    feat_ax = next(ax for ax in summary.axes if "Feature" in ax.get_title())
    assert "(unknown)" in labels(feat_ax) and labels(feat_ax).count("c") == 1
    heat = charts.plot_feature_heatmap(logs)
    heat_labels = [t.get_text() for ax in heat.axes for t in ax.get_yticklabels()]
    assert "(unknown)" in heat_labels and "raw" not in heat_labels

    df = boostwatch.get_feature_stats(logs, names)
    assert df.loc[df["feature_index"] == -1, "name"].tolist() == ["(unknown)"]


@pytest.mark.parametrize(
    "call",
    [
        lambda: charts.plot_splits_per_iteration([]),
        lambda: charts.plot_summary([]),
        lambda: charts.plot_summary([], ["a", "b"]),
        lambda: charts.plot_feature_stats([]),
        lambda: charts.plot_feature_stats({}),
    ],
    ids=["splits", "summary", "summary-names", "feature_stats-logs", "feature_stats-dict"],
)
def test_empty_input_gives_no_logs_placeholder(call):
    fig = call()
    assert len(fig.axes) == 1
    assert any("No logs to plot." in t.get_text() for t in fig.axes[0].texts)


def test_unnamed_features_labelled_f_index():
    from boostwatch.core.log_schema import IterationLog, SplitInfo, TreeLog

    split = SplitInfo(feature_index=3, feature_name=None, threshold=0.0, gain=1.0, depth=0)
    tree = TreeLog(tree_index=0, num_leaves=2, depth=1, splits=[split], leaves=[])
    logs = [IterationLog(iteration=0, framework="x", num_trees=1, trees=[tree])]
    heat = charts.plot_feature_heatmap(logs)
    heat_labels = [t.get_text() for ax in heat.axes for t in ax.get_yticklabels()]
    assert "f3" in heat_labels and not any(l.startswith("feat_") for l in heat_labels)
    fs = charts.plot_feature_stats(logs)
    assert [t.get_text() for t in fs.axes[0].get_yticklabels()] == ["f3"]
