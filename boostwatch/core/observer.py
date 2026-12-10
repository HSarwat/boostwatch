"""Backward-compatible `GBDTObserver` (a thin wrapper around `LightGBMObserver`)."""

from __future__ import annotations

from typing import List, Optional


class GBDTObserver:
    """Record LightGBM training through the legacy (v0.1) observer API.

    **Deprecated:** use `boostwatch.watch(model)` with a LightGBM model, or
    `boostwatch.integrations.LightGBMObserver` directly. This class remains
    so that v0.1 code keeps working, including passing the singular
    `observer.callback()` to LightGBM. No deprecation warning is emitted.

    All work is delegated to an internal `LightGBMObserver`, so the logs have
    the same `IterationLog` format. It is not a `BaseObserver` subclass.

    Note:
        `observer.logs` refers to the delegate's list as it was at
        construction. Training again with the same observer makes the
        delegate start a new list, so after a second run `observer.logs`
        still holds the first run; use `get_logs()`, which is always current.

    Attributes:
        logs: The delegate's log list (see the note above).
        feature_names: The feature names passed at construction, or `None`.

    Examples:
        ```python
        import lightgbm as lgb
        from boostwatch import GBDTObserver

        observer = GBDTObserver(feature_names=list(X.columns))
        lgb.train(params, lgb.Dataset(X, y), 100, callbacks=[observer.callback()])
        print(observer.feature_stats())
        ```
    """

    def __init__(self, feature_names: Optional[List[str]] = None) -> None:
        """Create the observer and its internal `LightGBMObserver`.

        Args:
            feature_names: Column names of the training data, in column order.
                `None` falls back to LightGBM's stored names
                (`"Column_<i>"` unless trained on a DataFrame).
        """
        from ..integrations.lightgbm import LightGBMObserver
        self._delegate = LightGBMObserver(feature_names=feature_names)
        # Keep .logs as a direct reference so existing code reading
        # observer.logs still works (both point to the same list object).
        self.logs = self._delegate.logs
        self.feature_names = feature_names

    # ------------------------------------------------------------------
    # Backward-compatible single-callback API
    # ------------------------------------------------------------------

    def callback(self):
        """Return a single LightGBM callback function (legacy API).

        Returns:
            A callable `callback(env)` with `order = 10`, to put in LightGBM's
            `callbacks` list. Equivalent to `observer.callbacks()[0]`.
        """
        return self._delegate.callbacks()[0]

    # ------------------------------------------------------------------
    # New multi-callback API (consistent with BaseObserver)
    # ------------------------------------------------------------------

    def callbacks(self) -> list:
        """Return the LightGBM callback list.

        Returns:
            A one-element list containing the callback; see
            `LightGBMObserver.callbacks`.
        """
        return self._delegate.callbacks()

    # ------------------------------------------------------------------
    # Log access and analysis helpers
    # ------------------------------------------------------------------

    def get_logs(self) -> list:
        """Return the recorded iterations of the latest training run.

        Returns:
            A new list of `IterationLog` objects in training order; see
            `BaseObserver.get_logs`.
        """
        return self._delegate.get_logs()

    def feature_stats(self) -> dict:
        """Return split count and gain per feature.

        Returns:
            The dict described in `BaseObserver.feature_stats`: feature index
            to `{"count", "total_gain", "avg_gain", "name"}`.
        """
        return self._delegate.feature_stats()

    def tree_stats(self) -> dict:
        """Return tree complexity per iteration.

        Returns:
            The dict of lists described in `BaseObserver.tree_stats`, with
            keys `"iterations"`, `"avg_depth"`, `"avg_leaves"`,
            `"total_splits"` and `"num_trees"`.
        """
        return self._delegate.tree_stats()

    def plot_summary(self) -> None:
        """Draw a multi-panel summary figure (not shown; call `plt.show()`).

        Returns:
            None.
        """
        return self._delegate.plot_summary()
