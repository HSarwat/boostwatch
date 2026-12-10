"""Self-contained HTML reports of a training run.

`generate_report` renders the main charts from `boostwatch.viz.charts` into
one HTML file with the images embedded, so it can be emailed, attached to a
ticket or archived without any other files. `display_report` shows the same
report inline in a Jupyter notebook.

Examples:
    ```python
    from boostwatch import generate_report

    generate_report(observer.get_logs(), output_path="training_report.html")
    ```
"""

from __future__ import annotations

import base64
import datetime
import html as _html
import io
from typing import Any, List, Optional

import matplotlib.pyplot as plt

from . import charts as _charts
from ._helpers import _get_framework, _resolve_feature_names

_DEFAULT_INCLUDE = [
    "header",
    "learning_curve",
    "tree_complexity",
    "feature_stats",
    "feature_heatmap",
    "leaf_distribution",
    "split_depth",
]

_CSS = """\
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
  background: #f0f2f5;
  color: #1a1a1a;
  padding: 24px;
}
.container { max-width: 1200px; margin: 0 auto; }
header {
  background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
  color: #fff;
  border-radius: 10px;
  padding: 28px 36px;
  margin-bottom: 20px;
  box-shadow: 0 2px 12px rgba(0,0,0,0.15);
}
header h1 { font-size: 1.7rem; font-weight: 700; letter-spacing: -0.02em; }
.meta { margin-top: 12px; display: flex; flex-wrap: wrap; gap: 20px; }
.meta-item { font-size: 0.82rem; color: #9db3cc; }
.meta-item b { color: #c8ddef; }
details {
  background: #fff;
  border-radius: 10px;
  margin-bottom: 16px;
  box-shadow: 0 1px 6px rgba(0,0,0,0.07);
  overflow: hidden;
}
summary.section-title {
  padding: 16px 24px;
  font-weight: 600;
  font-size: 0.95rem;
  cursor: pointer;
  list-style: none;
  user-select: none;
  border-left: 4px solid #4a90d9;
  display: flex;
  align-items: center;
  gap: 8px;
}
summary.section-title::before { content: "\\25B6"; font-size: 0.7em; color: #4a90d9; }
details[open] summary.section-title::before { content: "\\25BC"; }
summary.section-title:hover { background: #f5f9ff; }
.section-body {
  padding: 24px;
  border-top: 1px solid #eef1f5;
}
img {
  display: block;
  margin: 0 auto;
  border-radius: 6px;
  max-width: 100%;
  height: auto;
}
.unavailable {
  padding: 16px;
  background: #fafafa;
  border-radius: 6px;
  color: #888;
  font-size: 0.85rem;
  font-style: italic;
}
"""


def _fig_to_base64(fig: plt.Figure) -> str:
    """Render fig as a 120 dpi PNG, close it, and return the base64 text."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    buf.seek(0)
    data = base64.b64encode(buf.read()).decode("ascii")
    plt.close(fig)
    return data


def _img_tag(b64: str) -> str:
    """Return an <img> tag that embeds a base64 PNG as a data URI."""
    return '<img src="data:image/png;base64,{}" alt="chart">'.format(b64)


def _section(title: str, content: str, open: bool = False) -> str:
    """Wrap content in a collapsible <details> block, expanded if open.

    title is HTML-escaped; content is inserted as-is (it is already HTML).
    """
    open_attr = " open" if open else ""
    return (
        "\n<details{}>"
        "\n  <summary class=\"section-title\">{}</summary>"
        "\n  <div class=\"section-body\">{}</div>"
        "\n</details>".format(open_attr, _html.escape(title), content)
    )


def _safe_section(title: str, fn, open: bool = False) -> str:
    """Call fn() to get content HTML; return a note section on any exception."""
    try:
        content = fn()
        return _section(title, content, open=open)
    except Exception as exc:
        note = '<p class="unavailable">Not available: {}</p>'.format(
            _html.escape(str(exc))
        )
        return _section(title, note)


def generate_report(
    logs: List[Any],
    feature_names: Optional[List[str]] = None,
    title: str = "Boostwatch Training Report",
    output_path: Optional[str] = None,
    include: Optional[List[str]] = None,
) -> str:
    """Build a single-file HTML report of a training run and return it.

    The report is the easiest way to share or archive a run: a header with
    the run's key facts, followed by one collapsible `<details>` section per
    chart, with every chart embedded as a base64 PNG (120 dpi). The file has
    no external dependencies (no scripts, stylesheets or image files), so it
    opens offline in any browser. To look at a run interactively, use the
    chart functions in `boostwatch.viz.charts`; in a notebook,
    `display_report` shows this report inline.

    A chart that fails to render does not abort the report: its section shows
    "Not available: <error message>" instead, with the message HTML-escaped.
    Charts with nothing to draw (e.g. no eval metrics) show their placeholder
    note, as described in `boostwatch.viz.charts`. Matplotlib's interactive mode is switched off
    while the charts are rendered, so they don't pop up or display inline,
    and restored afterwards; every figure is closed once embedded.

    Args:
        logs: The list returned by `observer.get_logs()` (`IterationLog`
            objects) from any framework observer. Legacy dict logs are also
            accepted; sections that need tree structure or metrics then show
            their placeholder notes.
        feature_names: Names indexed by feature index, used for the feature
            count in the header and the "Feature Importance" section. If
            `None`, names stored in the splits are used. If no names are
            available either way, the header shows "?" features and the
            "Feature Importance" section is left out.
        title: Report title, shown in the header and as the browser tab title
            (`<title>`). HTML-escaped, so it is shown as plain text.
        output_path: If given, the HTML is also written to this path (UTF-8,
            overwriting any existing file). The directory must exist. If
            `None`, nothing is written.
        include: Section keys to render; sections always appear in the order
            below, whatever the order of `include`. `None` renders all of
            them. Unknown keys are ignored. Keys and the section each adds:

            - `"learning_curve"`: "Learning Curve" (`plot_learning_curve`),
              the only section expanded by default.
            - `"tree_complexity"`: "Tree Complexity" (`plot_tree_complexity`).
            - `"feature_stats"`: "Feature Importance" (`plot_feature_stats`),
              only when feature names are available.
            - `"feature_heatmap"`: "Feature Heatmap" (`plot_feature_heatmap`
              with its defaults).
            - `"leaf_distribution"`: "Leaf Distribution"
              (`plot_leaf_distribution`).
            - `"split_depth"`: "Split Depth Distribution"
              (`plot_split_depth_dist`).

            `"header"` is also accepted but has no effect: the header is
            always rendered, even with `include=[]`.

    Returns:
        The complete HTML document as a string, starting with
        `<!DOCTYPE html>`. Its header shows the title, the framework
        (`IterationLog.framework` of the first log, or "unknown" for empty or
        legacy dict logs), the number of iterations (`len(logs)`), the number
        of features (or "?") and the generation time (local time,
        `YYYY-MM-DD HH:MM`).

    Raises:
        OSError: If `output_path` is given but cannot be written, e.g.
            `FileNotFoundError` when its directory does not exist.

    Examples:
        ```python
        from boostwatch import generate_report

        html = generate_report(
            observer.get_logs(),
            feature_names=list(X_train.columns),
            title="LightGBM churn model",
            output_path="report.html",
            include=["learning_curve", "feature_stats", "feature_heatmap"],
        )
        ```
    """
    was_interactive = plt.isinteractive()
    plt.ioff()
    try:
        return _render_report(logs, feature_names, title, output_path, include)
    finally:
        if was_interactive:
            plt.ion()


def _render_report(
    logs: List[Any],
    feature_names: Optional[List[str]] = None,
    title: str = "Boostwatch Training Report",
    output_path: Optional[str] = None,
    include: Optional[List[str]] = None,
) -> str:
    if include is None:
        include = list(_DEFAULT_INCLUDE)
    include_set = set(include)

    names = _resolve_feature_names(logs, feature_names)
    framework = _get_framework(logs) or "unknown"
    n_iters = len(logs)
    n_features = len(names) if names else "?"
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    header_html = (
        "\n<header>"
        "\n  <h1>{title}</h1>"
        "\n  <div class=\"meta\">"
        "\n    <div class=\"meta-item\"><b>Framework</b> {fw}</div>"
        "\n    <div class=\"meta-item\"><b>Iterations</b> {iters}</div>"
        "\n    <div class=\"meta-item\"><b>Features</b> {feats}</div>"
        "\n    <div class=\"meta-item\"><b>Generated</b> {ts}</div>"
        "\n  </div>"
        "\n</header>"
    ).format(
        title=_html.escape(title),
        fw=_html.escape(str(framework)),
        iters=n_iters,
        feats=n_features,
        ts=timestamp,
    )

    sections_html = ""

    if "learning_curve" in include_set:
        def _learning_curve():
            fig = _charts.plot_learning_curve(logs)
            return _img_tag(_fig_to_base64(fig))
        sections_html += _safe_section("Learning Curve", _learning_curve, open=True)

    if "tree_complexity" in include_set:
        def _tree_complexity():
            fig = _charts.plot_tree_complexity(logs)
            return _img_tag(_fig_to_base64(fig))
        sections_html += _safe_section("Tree Complexity", _tree_complexity)

    if "feature_stats" in include_set and names:
        def _feature_stats():
            from ..analysis.feature_stats import compute_feature_stats
            stats = compute_feature_stats(logs, names)
            fig = _charts.plot_feature_stats(stats, names)
            return _img_tag(_fig_to_base64(fig))
        sections_html += _safe_section("Feature Importance", _feature_stats)

    if "feature_heatmap" in include_set:
        def _feature_heatmap():
            fig = _charts.plot_feature_heatmap(logs)
            return _img_tag(_fig_to_base64(fig))
        sections_html += _safe_section("Feature Heatmap", _feature_heatmap)

    if "leaf_distribution" in include_set:
        def _leaf_dist():
            fig = _charts.plot_leaf_distribution(logs)
            return _img_tag(_fig_to_base64(fig))
        sections_html += _safe_section("Leaf Distribution", _leaf_dist)

    if "split_depth" in include_set:
        def _split_depth():
            fig = _charts.plot_split_depth_dist(logs)
            return _img_tag(_fig_to_base64(fig))
        sections_html += _safe_section("Split Depth Distribution", _split_depth)

    html = (
        "<!DOCTYPE html>\n"
        "<html lang=\"en\">\n"
        "<head>\n"
        "  <meta charset=\"UTF-8\">\n"
        "  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">\n"
        "  <title>{title}</title>\n"
        "  <style>{css}</style>\n"
        "</head>\n"
        "<body>\n"
        "  <div class=\"container\">\n"
        "    {header}\n"
        "    {sections}\n"
        "  </div>\n"
        "</body>\n"
        "</html>"
    ).format(
        title=_html.escape(title), css=_CSS, header=header_html, sections=sections_html
    )

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html)

    return html


def display_report(
    logs: List[Any],
    feature_names: Optional[List[str]] = None,
    **kwargs,
) -> None:
    """Show the HTML report of a training run inline in a Jupyter notebook.

    Builds the report with `generate_report` and displays it as the cell's
    output via `IPython.display`. Use it to browse a run without leaving the
    notebook; pass `output_path` as well to keep a copy on disk. Outside
    Jupyter, call `generate_report` and open the file instead.

    Args:
        logs: The list returned by `observer.get_logs()` (`IterationLog`
            objects); see `generate_report`.
        feature_names: Names indexed by feature index; see
            `generate_report`.
        **kwargs: Passed on to `generate_report`: `title`, `output_path`,
            `include`.

    Returns:
        None. The report is displayed as a side effect.

    Raises:
        ImportError: If IPython is not installed (`ModuleNotFoundError`).
        OSError: If `output_path` is given but cannot be written.

    Examples:
        ```python
        from boostwatch.viz.report import display_report

        display_report(observer.get_logs(), include=["learning_curve"])
        ```
    """
    from IPython.display import HTML, display
    html = generate_report(logs, feature_names=feature_names, **kwargs)
    display(HTML(html))
