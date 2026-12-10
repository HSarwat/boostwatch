"""Boostwatch: training-time observability for gradient boosting models.

Call `watch(model)` to get an observer for a LightGBM, XGBoost, CatBoost,
NGBoost or sklearn gradient boosting model. The observer records each
boosting iteration's tree structure and eval metrics while the model trains.
Pass `observer.get_logs()` to the analysis, chart, export and report
functions re-exported here.
"""

from __future__ import annotations

from typing import List, Optional

from .core.observer import GBDTObserver
from .core.base import BaseObserver
from .analysis.feature_stats import compute_feature_stats
from .analysis.summary import summarize
from .viz.plotting import (
    plot_splits_per_iteration,
    plot_feature_usage_over_time,
    plot_feature_stats,
    plot_confidence_distribution,
    plot_confidence_vs_errors,
    plot_summary,
    plot_tree_complexity,
)
from .viz.charts import (
    plot_learning_curve,
    plot_leaf_distribution,
    plot_split_depth_dist,
    plot_feature_heatmap,
)
from .viz.data_export import (
    get_feature_stats,
    get_iteration_metrics,
    get_tree_stats,
    get_split_depth_distribution,
    get_leaf_distribution,
)
from .viz.report import generate_report

__version__ = "0.2.0"
__author__ = "Hussein Sarwat"


def watch(model, feature_names: Optional[List[str]] = None) -> BaseObserver:
    """Return an observer that records training of `model`, chosen by its framework.

    This is the main entry point. It looks at the module of `model`'s class
    and returns the matching observer, which then records every boosting
    iteration's trees and eval metrics as `IterationLog` objects. Use it
    instead of constructing an observer class yourself; the classes in
    `boostwatch.integrations` are what it returns.

    How you train afterwards depends on the framework:

    - **LightGBM** (`LGBMClassifier`, `LGBMRegressor`, ...): pass
      `callbacks=observer.callbacks()` to `model.fit()`. The same callbacks
      work with `lgb.train(...)` and `lgb.cv(...)`.
    - **XGBoost** (`XGBClassifier`, `XGBRegressor`, ...): xgboost >= 2.0 no
      longer accepts `callbacks` in the sklearn-API `fit()`, so call
      `model.set_params(callbacks=observer.callbacks())` before
      `model.fit(...)`, or pass them to `xgb.train(...)`.
    - **CatBoost**: pass `callbacks=observer.callbacks()` to `model.fit()`,
      then call `observer.finalize(model)` to fill in tree structure.
    - **NGBoost**: call `observer.fit(model, X, y)` instead of `model.fit`.
    - **sklearn** `GradientBoostingClassifier` / `GradientBoostingRegressor`:
      call `observer.fit(X, y)`; the observer keeps the model and trains it.

    Args:
        model: An instantiated gradient boosting estimator, normally not yet
            fitted. Only its class is inspected, except for sklearn GBT, whose
            observer stores the model to train it later (its parameters are
            read only then).
        feature_names: Column names of the training data, in column order,
            e.g. `list(X.columns)`. They label splits (`SplitInfo.feature_name`)
            and features in stats and charts. `None` keeps whatever names
            the framework itself provides, which may be none.

    Returns:
        A new observer for the detected framework: `LightGBMObserver`,
        `XGBoostObserver`, `CatBoostObserver`, `NGBoostObserver` or
        `SklearnGBTObserver`, all subclasses of `BaseObserver`. Its logs are
        empty until training runs.

    Raises:
        ValueError: If `model` is not from LightGBM, XGBoost, CatBoost,
            NGBoost, or an sklearn class whose name contains
            `"GradientBoosting"`, or if it is an sklearn
            `HistGradientBoostingClassifier` / `HistGradientBoostingRegressor`,
            which are not supported yet.

    Examples:
        ```python
        import lightgbm as lgb
        from boostwatch import watch

        model = lgb.LGBMClassifier(n_estimators=100)
        observer = watch(model, feature_names=list(X.columns))
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)],
                  callbacks=observer.callbacks())
        logs = observer.get_logs()
        ```

        sklearn GBT trains through the observer:

        ```python
        from sklearn.ensemble import GradientBoostingRegressor

        observer = watch(GradientBoostingRegressor(n_estimators=50))
        observer.fit(X, y)
        preds = observer.model.predict(X)
        ```
    """
    module = getattr(type(model), "__module__", "") or ""
    name = type(model).__name__

    if module.startswith("lightgbm"):
        from .integrations.lightgbm import LightGBMObserver
        return LightGBMObserver(feature_names=feature_names)

    if module.startswith("xgboost"):
        from .integrations.xgboost import XGBoostObserver
        return XGBoostObserver(feature_names=feature_names)

    if module.startswith("catboost"):
        from .integrations.catboost import CatBoostObserver
        return CatBoostObserver(feature_names=feature_names)

    if module.startswith("ngboost"):
        from .integrations.ngboost import NGBoostObserver
        return NGBoostObserver(feature_names=feature_names)

    supported = (
        "Supported frameworks: LightGBM, XGBoost, CatBoost, NGBoost, "
        "sklearn GradientBoostingClassifier/GradientBoostingRegressor."
    )

    if module.startswith("sklearn") and name.startswith("HistGradientBoosting"):
        raise ValueError(
            "Unsupported model type: {}.{}. sklearn HistGradientBoosting models "
            "are not supported yet.\n{}".format(module, name, supported)
        )

    if module.startswith("sklearn") and "GradientBoosting" in name:
        from .integrations.sklearn_gbt import SklearnGBTObserver
        return SklearnGBTObserver(model, feature_names=feature_names)

    raise ValueError(
        "Unsupported model type: {}.{}.\n{}".format(module, name, supported)
    )


__all__ = [
    # Primary API
    "watch",
    "BaseObserver",
    # Backward compat
    "GBDTObserver",
    # Analysis
    "compute_feature_stats",
    "summarize",
    # Visualizations
    "plot_splits_per_iteration",
    "plot_feature_usage_over_time",
    "plot_feature_stats",
    "plot_confidence_distribution",
    "plot_confidence_vs_errors",
    "plot_summary",
    "plot_tree_complexity",
    # New chart functions
    "plot_learning_curve",
    "plot_leaf_distribution",
    "plot_split_depth_dist",
    "plot_feature_heatmap",
    # Data export
    "get_feature_stats",
    "get_iteration_metrics",
    "get_tree_stats",
    "get_split_depth_distribution",
    "get_leaf_distribution",
    # Report
    "generate_report",
]
