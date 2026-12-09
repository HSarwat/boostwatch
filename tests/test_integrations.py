"""End-to-end checks: every framework x {binary, multiclass} must capture real tree data."""

import pytest

from boostwatch import generate_report, watch

from conftest import N_ESTIMATORS


def _train_lightgbm(kind, X_train, X_test, y_train, y_test, names):
    lgb = pytest.importorskip("lightgbm")
    model = lgb.LGBMClassifier(n_estimators=N_ESTIMATORS, verbose=-1)
    obs = watch(model, feature_names=names)
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], callbacks=obs.callbacks())
    return obs


def _train_xgboost(kind, X_train, X_test, y_train, y_test, names):
    xgb = pytest.importorskip("xgboost")
    model = xgb.XGBClassifier(n_estimators=N_ESTIMATORS)
    obs = watch(model, feature_names=names)
    model.set_params(callbacks=obs.callbacks())
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    return obs


def _train_catboost(kind, X_train, X_test, y_train, y_test, names):
    cb = pytest.importorskip("catboost")
    model = cb.CatBoostClassifier(
        iterations=N_ESTIMATORS, verbose=0, allow_writing_files=False
    )
    obs = watch(model, feature_names=names)
    model.fit(X_train, y_train, eval_set=(X_test, y_test), callbacks=obs.callbacks())
    obs.finalize(model)
    return obs


def _train_sklearn(kind, X_train, X_test, y_train, y_test, names):
    from sklearn.ensemble import GradientBoostingClassifier

    model = GradientBoostingClassifier(n_estimators=N_ESTIMATORS)
    obs = watch(model, feature_names=names)
    obs.fit(X_train, y_train)
    return obs


def _train_ngboost(kind, X_train, X_test, y_train, y_test, names):
    ngboost = pytest.importorskip("ngboost")
    from ngboost.distns import k_categorical

    n_classes = len(set(y_train))
    model = ngboost.NGBClassifier(
        n_estimators=N_ESTIMATORS, verbose=False, Dist=k_categorical(n_classes)
    )
    obs = watch(model, feature_names=names)
    obs.fit(model, X_train, y_train)
    return obs


TRAINERS = {
    "lightgbm": _train_lightgbm,
    "xgboost": _train_xgboost,
    "catboost": _train_catboost,
    "sklearn": _train_sklearn,
    "ngboost": _train_ngboost,
}


@pytest.mark.parametrize("framework", list(TRAINERS))
def test_captures_tree_structure(framework, task):
    kind, X, X_train, X_test, y_train, y_test = task
    names = list(X.columns)
    obs = TRAINERS[framework](kind, X_train, X_test, y_train, y_test, names)

    logs = obs.get_logs()
    assert len(logs) == N_ESTIMATORS, "one IterationLog per boosting round"

    total_splits = sum(len(t.splits) for log in logs for t in log.trees)
    assert total_splits > 0, "no splits captured"

    split_names = {s.feature_name for log in logs for t in log.trees for s in t.splits}
    assert split_names <= set(names), "split feature names must come from feature_names"

    fs = obs.feature_stats()
    assert len(fs) > 0
    assert obs.tree_stats() is not None

    obs.plot_summary()
    html = generate_report(logs, feature_names=names)
    assert html.lstrip().lower().startswith("<!doctype html")


def test_watch_rejects_unknown_model():
    with pytest.raises(ValueError, match="Unsupported model type"):
        watch(object())


def _refit_lightgbm(X, y, names):
    lgb = pytest.importorskip("lightgbm")
    model = lgb.LGBMClassifier(n_estimators=N_ESTIMATORS, verbose=-1)
    obs = watch(model, feature_names=names)
    return obs, lambda: model.fit(X, y, callbacks=obs.callbacks())


def _refit_xgboost(X, y, names):
    xgb = pytest.importorskip("xgboost")
    model = xgb.XGBClassifier(n_estimators=N_ESTIMATORS)
    obs = watch(model, feature_names=names)
    model.set_params(callbacks=obs.callbacks())
    return obs, lambda: model.fit(X, y)


def _refit_catboost(X, y, names):
    cb = pytest.importorskip("catboost")
    model = cb.CatBoostClassifier(iterations=N_ESTIMATORS, verbose=0, allow_writing_files=False)
    obs = watch(model, feature_names=names)

    def fit():
        model.fit(X, y, callbacks=obs.callbacks())
        obs.finalize(model)

    return obs, fit


def _refit_sklearn(X, y, names):
    from sklearn.ensemble import GradientBoostingClassifier

    model = GradientBoostingClassifier(n_estimators=N_ESTIMATORS)
    obs = watch(model, feature_names=names)
    return obs, lambda: obs.fit(X, y)


def _refit_ngboost(X, y, names):
    ngboost = pytest.importorskip("ngboost")
    model = ngboost.NGBClassifier(n_estimators=N_ESTIMATORS, verbose=False)
    obs = watch(model, feature_names=names)
    return obs, lambda: obs.fit(model, X, y)


@pytest.mark.parametrize(
    "make",
    [_refit_lightgbm, _refit_xgboost, _refit_catboost, _refit_sklearn, _refit_ngboost],
    ids=list(TRAINERS),
)
def test_refit_replaces_logs(make, binary_data):
    X, X_train, X_test, y_train, y_test = binary_data
    obs, fit = make(X_train, y_train, list(X.columns))
    fit()
    fit()
    logs = obs.get_logs()
    assert len(logs) == N_ESTIMATORS, "a second fit must replace, not append to, the logs"
    assert [log.iteration for log in logs] == sorted(log.iteration for log in logs)
    assert all(len(t.splits) > 0 for log in logs for t in log.trees)



@pytest.mark.parametrize("reuse_observer", [False, True], ids=["new-observer", "same-observer"])
def test_catboost_init_model_continuation(reuse_observer):
    cb = pytest.importorskip("catboost")
    from sklearn.datasets import load_breast_cancer

    X, y = load_breast_cancer(return_X_y=True)
    kwargs = dict(verbose=0, allow_writing_files=False, depth=3, random_seed=0)

    first_model = cb.CatBoostClassifier(iterations=6, **kwargs)
    first = watch(first_model)
    first_model.fit(X, y, callbacks=first.callbacks())
    first.finalize(first_model)

    model = cb.CatBoostClassifier(iterations=4, **kwargs)
    obs = first if reuse_observer else watch(model)
    model.fit(X, y, init_model=first_model, callbacks=obs.callbacks())
    obs.finalize(model)

    logs = obs.get_logs()
    n_trees = model.tree_count_
    assert n_trees == 10 and len(logs) == 4
    for i, log in enumerate(logs):
        expected = [int(e.split(",")[0]) for e in model._object._get_tree_splits(n_trees - 4 + i, None)]
        assert [s.feature_index for s in log.trees[0].splits] == expected