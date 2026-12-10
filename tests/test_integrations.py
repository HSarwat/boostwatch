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


@pytest.mark.parametrize("cls", ["HistGradientBoostingClassifier", "HistGradientBoostingRegressor"])
def test_watch_rejects_hist_gradient_boosting(cls):
    import sklearn.ensemble

    model = getattr(sklearn.ensemble, cls)()
    with pytest.raises(ValueError, match="HistGradientBoosting models are not supported yet"):
        watch(model)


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
def test_xgboost_continued_training(reuse_observer):
    xgb = pytest.importorskip("xgboost")
    from sklearn.datasets import load_iris

    X, y = load_iris(return_X_y=True)
    dtrain = xgb.DMatrix(X, label=y)
    params = {"objective": "multi:softprob", "num_class": 3, "max_depth": 2}

    first = watch(xgb.XGBClassifier())
    booster = xgb.train(params, dtrain, 3, callbacks=first.callbacks())
    obs = first if reuse_observer else watch(xgb.XGBClassifier())
    booster = xgb.train(params, dtrain, 2, xgb_model=booster, callbacks=obs.callbacks())

    logs = obs.get_logs()
    expected = [0, 1, 2, 3, 4] if reuse_observer else [3, 4]
    assert [log.iteration for log in logs] == expected
    assert all(log.num_trees == 3 for log in logs)
    # The last logged round must hold the model's last 3 trees.
    import json

    def leaf_values(node):
        if "leaf" in node:
            return [round(node["leaf"], 6)]
        return [v for child in node["children"] for v in leaf_values(child)]

    last_trees = booster.get_dump(dump_format="json")[-3:]
    expected_leaves = [sorted(leaf_values(json.loads(t))) for t in last_trees]
    logged_leaves = [sorted(round(l.leaf_value, 6) for l in t.leaves) for t in logs[-1].trees]
    assert logged_leaves == expected_leaves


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


def test_lightgbm_cv():
    lgb = pytest.importorskip("lightgbm")
    from sklearn.datasets import load_iris

    X, y = load_iris(return_X_y=True)
    obs = watch(lgb.LGBMClassifier())
    lgb.cv(
        {"objective": "multiclass", "num_class": 3, "verbose": -1},
        lgb.Dataset(X, y),
        num_boost_round=5,
        nfold=3,
        callbacks=obs.callbacks(),
    )
    logs = obs.get_logs()
    assert [log.iteration for log in logs] == [0, 1, 2, 3, 4]
    assert all(log.num_trees == 3 * 3 for log in logs), "3 folds x 3 classes"
    assert all(len(t.splits) > 0 for log in logs for t in log.trees)
    assert "valid-multi_logloss" in logs[0].metrics


def test_sklearn_matches_plain_fit(task):
    import numpy as np
    from sklearn.ensemble import GradientBoostingClassifier

    kind, X, X_train, X_test, y_train, y_test = task
    params = dict(n_estimators=N_ESTIMATORS, subsample=0.8, random_state=0)
    plain = GradientBoostingClassifier(**params).fit(X_train, y_train)
    model = GradientBoostingClassifier(**params)
    obs = watch(model, feature_names=list(X.columns))
    obs.fit(X_train, y_train)

    np.testing.assert_array_equal(model.predict_proba(X_test), plain.predict_proba(X_test))
    logs = obs.get_logs()
    assert len(logs) == model.n_estimators_
    n_classes = len(set(y_train))
    assert all(log.num_trees == (n_classes if n_classes > 2 else 1) for log in logs)
    assert [log.metrics["train-loss"] for log in logs] == list(model.train_score_)
    assert "oob-improvement" not in logs[0].metrics
    if hasattr(model, "oob_scores_"):
        assert [log.metrics["oob-loss"] for log in logs] == list(model.oob_scores_)


def test_sklearn_early_stopping(binary_data):
    from sklearn.ensemble import GradientBoostingClassifier

    X, X_train, X_test, y_train, y_test = binary_data
    params = dict(n_estimators=300, n_iter_no_change=3, validation_fraction=0.2, random_state=0)
    plain = GradientBoostingClassifier(**params).fit(X_train, y_train)
    model = GradientBoostingClassifier(**params)
    obs = watch(model)
    obs.fit(X_train, y_train)
    assert model.n_estimators_ == plain.n_estimators_ < 300
    assert len(obs.get_logs()) == model.n_estimators_
    assert set(obs.get_logs()[0].metrics) == {"train-loss"}


def test_sklearn_honours_set_params_after_watch(binary_data):
    from sklearn.ensemble import GradientBoostingRegressor

    X, X_train, X_test, y_train, y_test = binary_data
    model = GradientBoostingRegressor(n_estimators=5)
    obs = watch(model)
    model.set_params(n_estimators=8)
    obs.fit(X_train, y_train)
    assert model.n_estimators == 8
    assert len(obs.get_logs()) == 8


def test_sklearn_user_warm_start_continues_training(binary_data):
    from sklearn.ensemble import GradientBoostingClassifier

    X, X_train, X_test, y_train, y_test = binary_data
    model = GradientBoostingClassifier(n_estimators=5, warm_start=True, random_state=0)
    obs = watch(model)
    obs.fit(X_train, y_train)
    first = obs.get_logs()
    model.set_params(n_estimators=8)
    obs.fit(X_train, y_train)
    logs = obs.get_logs()
    assert model.warm_start is True
    assert [log.iteration for log in logs] == list(range(8)), "logs cover all stages"
    assert [len(t.splits) for log in logs[:5] for t in log.trees] == [
        len(t.splits) for log in first for t in log.trees
    ]
