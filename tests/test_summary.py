"""summarize() / observer.summary(): correct facts on synthetic logs, and it runs for every framework."""

import json

import pytest

from boostwatch import summarize
from boostwatch.core.log_schema import IterationLog, LeafInfo, SplitInfo, TreeLog

from test_integrations import TRAINERS


def _tree(feature, gain, depth=1, leaf_counts=(10, 10)):
    return TreeLog(
        tree_index=0,
        num_leaves=len(leaf_counts),
        depth=depth,
        splits=[SplitInfo(feature_index=feature, threshold=0.5, gain=gain, depth=0)],
        leaves=[LeafInfo(leaf_index=i, leaf_value=0.1, leaf_count=c) for i, c in enumerate(leaf_counts)],
    )


def _logs(framework="lightgbm"):
    valid = [0.50, 0.40, 0.30, 0.35, 0.38]
    train = [0.45, 0.30, 0.20, 0.10, 0.05]
    auc = [0.80, 0.85, 0.90, 0.88, 0.87]
    return [
        IterationLog(
            iteration=i,
            framework=framework,
            num_trees=1,
            trees=[_tree(feature=0 if i < 4 else 1, gain=3.0 if i < 4 else 4.0)],
            metrics={
                "training-binary_logloss": train[i],
                "valid-binary_logloss": valid[i],
                "valid-auc": auc[i],
                "valid-custom_thing": float(i),
            },
        )
        for i in range(5)
    ]


NAMES = ["a", "b", "c"]


def test_metric_best_and_distance_from_best():
    s = summarize(_logs(), NAMES, format="dict")
    m = {x["key"]: x for x in s["metrics"]}

    ll = m["valid-binary_logloss"]
    assert ll["direction"] == "lower"
    assert ll["best"] == 0.30 and ll["best_iteration"] == 2
    assert ll["rounds_to_best"] == 3 and ll["rounds_after_best"] == 2
    assert ll["final_minus_best"] == pytest.approx(0.08)

    auc = m["valid-auc"]
    assert auc["direction"] == "higher" and auc["best"] == 0.90 and auc["best_iteration"] == 2

    unknown = m["valid-custom_thing"]
    assert unknown["direction"] is None and unknown["best"] is None
    assert unknown["max"] == 4.0 and unknown["max_iteration"] == 4


def test_train_eval_gap():
    s = summarize(_logs(), NAMES, format="dict")
    (gap,) = s["metric_gaps"]
    assert gap["eval"] == "valid-binary_logloss" and gap["train"] == "training-binary_logloss"
    assert gap["gap_first"] == pytest.approx(0.05)
    assert gap["gap_at_best"] == pytest.approx(0.10)
    assert gap["gap_final"] == pytest.approx(0.33)


def test_feature_shares_and_unused():
    f = summarize(_logs(), NAMES, format="dict")["features"]
    assert f["features_known"] == 3 and f["features_used"] == 2
    assert [r["name"] for r in f["top"]] == ["a", "b"]
    assert f["top"][0]["gain_share"] == pytest.approx(12 / 16)
    assert f["top1_share"] == pytest.approx(0.75) and f["top3_share"] == pytest.approx(1.0)
    assert f["unused"] == ["c"]


def test_tree_facts():
    t = summarize(_logs(), NAMES, format="dict")["trees"]
    assert t["total_trees"] == 5 and t["depth_max"] == 1 and t["share_at_max_depth"] == 1.0
    assert t["single_leaf_trees"] == 0 and t["leaf_count_median"] == 10


def test_text_and_json_agree():
    text = summarize(_logs(), NAMES)
    assert "valid-binary_logloss (lower is better)" in text
    assert "best 0.3 at iteration 2 (round 3 of 5, 2 rounds after it)" in text
    assert "never split on (1): c" in text
    data = json.loads(summarize(_logs(), NAMES, format="json"))
    assert data == summarize(_logs(), NAMES, format="dict")


def test_non_finite_metrics_are_skipped_and_json_stays_valid():
    logs = _logs()
    logs[1].metrics["valid-binary_logloss"] = float("nan")
    logs[2].metrics["valid-auc"] = float("inf")
    json.loads(summarize(logs, NAMES, format="json"))


def test_catboost_notes():
    logs = _logs("catboost")
    for log in logs:
        log.trees = []
    s = summarize(logs, NAMES, format="dict")
    assert any("finalize" in n for n in s["notes"])
    assert any("numbered from 1" in n for n in s["notes"])


def test_empty_logs():
    assert "No iterations logged." in summarize([])
    s = summarize([], format="dict")
    assert s["metrics"] == [] and s["trees"] == {"total_trees": 0}


def test_bad_format():
    with pytest.raises(ValueError, match="format must be"):
        summarize(_logs(), format="html")


@pytest.mark.parametrize("framework", list(TRAINERS))
def test_summary_for_every_framework(framework, task):
    kind, X, X_train, X_test, y_train, y_test = task
    names = list(X.columns)
    obs = TRAINERS[framework](kind, X_train, X_test, y_train, y_test, names)

    text = obs.summary()
    assert text.startswith("# boostwatch training summary")
    assert "framework: {}".format(framework) in text

    s = json.loads(obs.summary(format="json"))
    assert s["run"]["iterations_logged"] == len(obs.get_logs())
    assert s["features"]["total_splits"] > 0
    assert s["trees"]["total_trees"] > 0
    if framework in ("lightgbm", "xgboost", "catboost", "sklearn"):
        assert s["metrics"], "an eval or train metric was logged"
        assert all(m["direction"] is not None for m in s["metrics"]), "known metric names"


@pytest.mark.parametrize("key,expected", [
    ("my-valid-logloss", ("my-valid", "logloss")),
    ("validation_0-tweedie-nloglik@1.5", ("validation_0", "tweedie-nloglik@1.5")),
    ("valid-ndcg@5-", ("valid", "ndcg@5-")),
])
def test_split_metric_key_handles_dashes(key, expected):
    from boostwatch.analysis.summary import _split_metric_key
    assert _split_metric_key(key) == expected
