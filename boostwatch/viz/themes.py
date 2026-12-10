"""Matplotlib style presets for boostwatch charts.

`THEMES` maps each theme name to a dict of `matplotlib.rcParams` values
(colours, font sizes, grid style, line width). `apply_theme` installs one of
them globally, so it affects every chart drawn afterwards, including the ones
`generate_report` embeds.

Examples:
    ```python
    from boostwatch.viz.themes import apply_theme

    apply_theme("dark")
    ```
"""

from __future__ import annotations

import matplotlib.pyplot as plt

THEMES = {
    "default": {
        "axes.facecolor": "#ffffff",
        "figure.facecolor": "#ffffff",
        "axes.edgecolor": "#cccccc",
        "axes.labelcolor": "#333333",
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.color": "#555555",
        "ytick.color": "#555555",
        "grid.color": "#e5e5e5",
        "grid.linestyle": "--",
        "lines.linewidth": 1.8,
        "patch.edgecolor": "#cccccc",
        "font.family": "sans-serif",
    },
    "dark": {
        "axes.facecolor": "#1e1e2e",
        "figure.facecolor": "#181825",
        "axes.edgecolor": "#45475a",
        "axes.labelcolor": "#cdd6f4",
        "axes.titlecolor": "#cdd6f4",
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.color": "#a6adc8",
        "ytick.color": "#a6adc8",
        "text.color": "#cdd6f4",
        "grid.color": "#313244",
        "grid.linestyle": "--",
        "lines.linewidth": 1.8,
        "font.family": "sans-serif",
    },
    "minimal": {
        "axes.facecolor": "#fafafa",
        "figure.facecolor": "#ffffff",
        "axes.edgecolor": "#dddddd",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#222222",
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.color": "#666666",
        "ytick.color": "#666666",
        "grid.color": "#eeeeee",
        "grid.linestyle": "-",
        "lines.linewidth": 1.5,
        "font.family": "sans-serif",
    },
}


def apply_theme(name: str = "default") -> None:
    """Apply one of the boostwatch matplotlib themes to all later plots.

    Updates `matplotlib.rcParams` in place with the theme's settings, so
    every Figure created afterwards in this Python session uses them,
    whether it comes from boostwatch or not. Figures that already exist are
    not restyled. Settings a theme does not mention keep their current value,
    so switching from `"dark"` to `"default"` does not undo every dark
    setting (e.g. `text.color`); call `matplotlib.rcdefaults()` first for a
    clean reset. To style only some figures, apply the theme's dict inside
    `matplotlib.rc_context(THEMES[name])` instead.

    Args:
        name: Theme to apply:

            - `"default"`: white background, light grey edges and dashed grid.
            - `"dark"`: dark blue-grey background with light text.
            - `"minimal"`: off-white axes, no top or right spines, solid
              faint grid.

    Returns:
        None. The change is made to the global `matplotlib.rcParams`.

    Raises:
        ValueError: If `name` is not one of the themes above. The message
            lists the available names.

    Examples:
        ```python
        import matplotlib
        from boostwatch.viz.charts import plot_summary
        from boostwatch.viz.themes import apply_theme

        apply_theme("minimal")
        fig = plot_summary(observer.get_logs())
        matplotlib.rcdefaults()  # back to matplotlib's defaults
        ```
    """
    if name not in THEMES:
        raise ValueError(
            "Unknown theme '{}'. Available themes: {}.".format(
                name, ", ".join(sorted(THEMES.keys()))
            )
        )
    plt.rcParams.update(THEMES[name])
