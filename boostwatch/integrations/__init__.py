"""Framework-specific observers: one `BaseObserver` subclass per framework.

`LightGBMObserver`, `XGBoostObserver` and `CatBoostObserver` hook into
training through callbacks; `NGBoostObserver` and `SklearnGBTObserver` train
the model themselves through their `fit()` method. `boostwatch.watch(model)`
picks the right one, so you rarely need to import these directly.

The classes are loaded lazily on attribute access (e.g.
`from boostwatch.integrations import XGBoostObserver`). None of the modules
imports its framework at import time; xgboost, for example, is imported only
when `XGBoostObserver.callbacks()` is first called.
"""

from __future__ import annotations


def _lazy_import(module_path: str, class_name: str):
    """Return a callable that imports and returns the named class on first call."""
    def _getter(*args, **kwargs):
        import importlib
        mod = importlib.import_module(module_path, package=__name__)
        cls = getattr(mod, class_name)
        return cls(*args, **kwargs)
    _getter.__name__ = class_name
    return _getter


# Convenience re-exports (import only when the module is accessed)
def __getattr__(name: str):
    _map = {
        "LightGBMObserver": (".lightgbm", "LightGBMObserver"),
        "XGBoostObserver": (".xgboost", "XGBoostObserver"),
        "CatBoostObserver": (".catboost", "CatBoostObserver"),
        "NGBoostObserver": (".ngboost", "NGBoostObserver"),
        "SklearnGBTObserver": (".sklearn_gbt", "SklearnGBTObserver"),
    }
    if name in _map:
        module_path, class_name = _map[name]
        import importlib
        mod = importlib.import_module(module_path, package=__package__)
        return getattr(mod, class_name)
    raise AttributeError("module 'boostwatch.integrations' has no attribute '{}'".format(name))


__all__ = [
    "LightGBMObserver",
    "XGBoostObserver",
    "CatBoostObserver",
    "NGBoostObserver",
    "SklearnGBTObserver",
]
