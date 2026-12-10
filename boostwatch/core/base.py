"""Abstract base class shared by all boostwatch framework observers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from .log_schema import IterationLog


class BaseObserver(ABC):
    """Abstract base for all gradient boosting framework observers.

    An observer records the tree structure and eval metrics of every boosting
    iteration while a model trains. Every framework's observer stores the
    same log format (a list of `IterationLog`), so the analysis, chart,
    export and report functions work the same regardless of framework.

    You rarely instantiate a subclass directly: call `boostwatch.watch(model)`
    and it returns the right one. How you then hook it into training depends
    on the framework:

    | Framework | How to train |
    |---|---|
    | LightGBM | `model.fit(..., callbacks=observer.callbacks())` (also `lgb.train` / `lgb.cv`) |
    | XGBoost | `model.set_params(callbacks=observer.callbacks())` then `model.fit(...)`, or `xgb.train(..., callbacks=observer.callbacks())` |
    | CatBoost | `model.fit(..., callbacks=observer.callbacks())`, then `observer.finalize(model)` |
    | NGBoost | `observer.fit(model, X, y)` |
    | sklearn GBT | `observer.fit(X, y)` |

    Fitting again with the same observer replaces its logs, so they always
    describe the latest run. (A new run is detected when an iteration number
    does not advance past the last one logged; continuing a LightGBM or
    XGBoost model with `init_model` / `xgb_model` keeps counting up, so
    those rounds are appended instead.)

    Attributes:
        logs: The recorded iterations, in training order. Prefer
            `get_logs()`, which returns a copy.
        feature_names: The feature names passed at construction, or `None`.

    Examples:
        ```python
        import lightgbm as lgb
        from boostwatch import watch

        model = lgb.LGBMClassifier(n_estimators=100)
        observer = watch(model, feature_names=list(X.columns))
        model.fit(X, y, callbacks=observer.callbacks())

        logs = observer.get_logs()
        print(observer.tree_stats()["avg_depth"][:5])
        ```
    """

    def __init__(self, feature_names: Optional[List[str]] = None) -> None:
        """Create an observer with no logs.

        Args:
            feature_names: Column names of the training data, in column order.
                Used to fill `SplitInfo.feature_name` and to label features in
                stats and charts. `None` keeps whatever names the framework
                provides (or none).
        """
        self.logs: List[IterationLog] = []
        self.feature_names: Optional[List[str]] = feature_names

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def callbacks(self) -> list:
        """Return the framework-specific callback object(s) for training.

        Pass the list to the framework's `callbacks` parameter. Subclasses
        for frameworks without callback support (sklearn GBT, NGBoost) raise
        instead; use their `fit()` method.

        Returns:
            A list of callback objects in the form the framework expects.

        Raises:
            NotImplementedError: In `SklearnGBTObserver` and `NGBoostObserver`,
                whose frameworks have no training callbacks.
        """

    # ------------------------------------------------------------------
    # Log access
    # ------------------------------------------------------------------

    def get_logs(self) -> List[IterationLog]:
        """Return the recorded iterations of the latest training run.

        This is the input every analysis, chart, export and report function
        takes.

        Returns:
            A new list of `IterationLog` objects, one per boosting round in
            training order. The list is a shallow copy: adding or removing
            items does not affect the observer, but the `IterationLog`
            objects themselves are shared. Empty before training. For
            CatBoost the logs have no trees until `finalize()` is called.

        Examples:
            ```python
            for log in observer.get_logs():
                print(log.iteration, log.num_trees, log.metrics)
            ```
        """
        return list(self.logs)

    def _log_iteration(self, log: IterationLog) -> None:
        """Append a new :class:`IterationLog` entry (called by subclasses).

        An iteration number that does not advance past the last logged one
        means a new training run has started with this observer (e.g. the
        model was fitted again), so the previous run's logs are discarded
        rather than mixed in.
        """
        if self.logs and log.iteration <= self.logs[-1].iteration:
            self.logs = []
        self.logs.append(log)

    # ------------------------------------------------------------------
    # Convenience analysis / visualization delegates
    # ------------------------------------------------------------------

    def feature_stats(self) -> Dict[int, Dict[str, Any]]:
        """Return split count and gain per feature over all logged iterations.

        Shortcut for `compute_feature_stats(observer.logs, observer.feature_names)`.
        See that function for details; for a DataFrame use
        `boostwatch.get_feature_stats`.

        Returns:
            A dict mapping feature index (`int`) to a dict with keys:

            - `"count"` (`int`): number of splits on the feature.
            - `"total_gain"` (`float`): sum of `SplitInfo.gain` over those splits.
            - `"avg_gain"` (`float`): `total_gain / count`, or `0.0` if `count` is 0.
            - `"name"` (`str` or `None`): the feature's name, if known.

            Features listed in `feature_names` but never split on are
            included with zero count and gain. Empty dict if nothing was
            logged and no `feature_names` were given.

        Examples:
            ```python
            stats = observer.feature_stats()
            top = sorted(stats.values(), key=lambda s: s["total_gain"], reverse=True)[:5]
            ```
        """
        from ..analysis.feature_stats import compute_feature_stats
        return compute_feature_stats(self.logs, self.feature_names)

    def tree_stats(self) -> Dict[str, Any]:
        """Return tree complexity per iteration (depth, leaves, splits, tree count).

        Shortcut for `compute_tree_stats(observer.logs)`.

        Returns:
            A dict of equal-length lists, one entry per iteration that has
            trees, in log order:

            - `"iterations"` (`List[int]`): `IterationLog.iteration`.
            - `"avg_depth"` (`List[float]`): mean `TreeLog.depth` of the iteration's trees.
            - `"avg_leaves"` (`List[float]`): mean `TreeLog.num_leaves`.
            - `"total_splits"` (`List[int]`): number of splits summed over the iteration's trees.
            - `"num_trees"` (`List[int]`): number of trees in the iteration.

            Iterations without trees (CatBoost before `finalize()`) are
            skipped, so all lists are empty before training.

        Examples:
            ```python
            ts = observer.tree_stats()
            print(max(ts["avg_depth"]))
            ```
        """
        from ..analysis.tree_analysis import compute_tree_stats
        return compute_tree_stats(self.logs)

    def summary(self, format: str = "text", top_n: int = 10) -> Any:
        """Return a compact factual summary of the latest run, for AI agents and terminals.

        Shortcut for `summarize(observer.logs, observer.feature_names, format, top_n)`.
        See `boostwatch.summarize` for what it contains.

        Args:
            format: `"text"` (Markdown-style `str`), `"json"` (JSON `str`) or
                `"dict"`.
            top_n: How many features to list by gain share.

        Returns:
            The summary as a `str` (`"text"`, `"json"`) or a `dict` (`"dict"`).

        Raises:
            ValueError: If `format` is not `"text"`, `"json"` or `"dict"`.

        Examples:
            ```python
            print(observer.summary())
            ```
        """
        from ..analysis.summary import summarize
        return summarize(self.logs, self.feature_names, format=format, top_n=top_n)

    def plot_summary(self) -> None:
        """Draw a multi-panel summary figure of the training run.

        Shortcut for `boostwatch.plot_summary(observer.logs, observer.feature_names)`.
        The figure is created with matplotlib but not shown; call
        `plt.show()` to display it (notebooks display it automatically).

        Returns:
            None.

        Examples:
            ```python
            import matplotlib.pyplot as plt

            observer.plot_summary()
            plt.show()
            ```
        """
        from ..viz.plotting import plot_summary
        plot_summary(self.logs, self.feature_names)
