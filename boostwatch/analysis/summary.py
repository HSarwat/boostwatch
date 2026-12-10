"""A compact, text-first summary of a training run, for reading by AI agents and in terminals.

`summarize` turns observer logs into a short report of facts: how each eval
metric moved and where it was best, how gain is spread over features, and
how large the trees grew. It draws nothing and gives no advice; every line
is a measurement taken from the logs, with the framework caveats needed to
read it correctly. Use it when the run is read by an AI agent or in a
terminal rather than in a notebook or browser.
"""

from __future__ import annotations

import json
import math
from statistics import median
from typing import Any, Dict, List, Optional

# Metric names (lower-cased, without any "@k" or ":param" suffix) whose
# direction is known. Names not listed get no "best" value, only min and max.
_LOWER_IS_BETTER = {
    # LightGBM
    "l1", "l2", "rmse", "mae", "mse", "l2_root", "mape", "huber", "fair",
    "quantile", "poisson", "gamma", "gamma_deviance", "tweedie",
    "binary_logloss", "binary_error", "multi_logloss", "multi_error",
    "cross_entropy", "cross_entropy_lambda", "kullback_leibler",
    # XGBoost
    "logloss", "error", "merror", "mlogloss", "rmsle", "mphe",
    "poisson-nloglik", "gamma-nloglik", "cox-nloglik", "tweedie-nloglik",
    "aft-nloglik", "gamma-deviance",
    # CatBoost
    "multiclass", "multiclassonevsall", "crossentropy", "multilogloss",
    "multicrossentropy", "logcosh", "rmsewithuncertainty", "expectile",
    "lq", "smape", "msle", "medianabsoluteerror", "hammingloss",
    "zerooneloss", "fairloss", "loglinquantile", "multirmse", "balancederrorrate",
    "numerrors", "cox",
    # sklearn GBT
    "loss",
}
_HIGHER_IS_BETTER = {
    "auc", "aucpr", "prauc", "pr_auc", "average_precision", "auc_mu",
    "map", "ndcg", "pre", "accuracy", "balancedaccuracy", "precision",
    "recall", "f1", "totalf1", "mcc", "r2", "kappa", "wkappa",
    "pairaccuracy", "interval-regression-accuracy", "normalizedgini", "pfound", "dcg",
    "filtereddcg", "averagegain", "mrr", "err", "queryauc",
}
_TRAIN_DATASETS = {"training", "train", "learn"}

_GAIN_MEANING = {
    "lightgbm": "gain = reduction in training loss from the split (LightGBM split_gain)",
    "xgboost": "gain = reduction in training loss from the split (XGBoost gain)",
    "sklearn": "gain = weighted impurity decrease of the split",
    "ngboost": "gain = weighted impurity decrease on the natural gradients",
    "catboost": (
        "gain = CatBoost PredictionValuesChange importance spread evenly over the "
        "feature's splits (CatBoost has no per-split gain)"
    ),
}


def summarize(
    logs: List[Any],
    feature_names: Optional[List[str]] = None,
    format: str = "text",
    top_n: int = 10,
) -> Any:
    """Return a compact factual summary of a training run, as text, JSON or a dict.

    Meant for AI agents and terminals, where charts and HTML reports are of
    little use. It reports measurements only, never advice:

    - **Metrics:** for every logged eval metric, the first and final value,
      the best value and the round it was reached at (when the metric's
      direction is known), how far the final value is from the best, the
      change over the last 10% of rounds, and the eval-minus-train gap when
      the same metric was logged on a training set.
    - **Features:** how many features were split on, the top `top_n` by
      share of total gain, how concentrated gain is, and which features were
      never split on.
    - **Trees:** depth and leaf-count ranges, how many trees reached the
      largest observed size, single-leaf trees, leaf sample counts, and the
      mean absolute leaf value early versus late in training.
    - **Notes:** the framework caveats needed to read the numbers (what gain
      means, CatBoost's one-based iterations, XGBoost's cover-based leaf
      counts, missing metrics or trees).

    A metric's direction comes from its name (`auc`, `ndcg@5` and `Accuracy`
    are higher-is-better; `logloss`, `rmse`, `MultiClass` and sklearn's
    `loss` are lower-is-better). Metrics with an unrecognised name get their
    minimum and maximum instead of a best value.

    Args:
        logs: The list returned by `observer.get_logs()` (`IterationLog`
            objects). Legacy dict logs are accepted but contribute only
            the iteration count and feature statistics.
        feature_names: Feature names indexed by feature index, e.g.
            `list(X.columns)`. Needed to list features that were never split
            on; without it, only features seen in splits are counted.
        format: `"text"` for a Markdown-style report (a `str`), `"json"` for
            the same content as a JSON string, or `"dict"` for the
            underlying Python dict.
        top_n: How many features to list by gain share.

    Returns:
        A `str` for `"text"` and `"json"`, or a `dict` for `"dict"` with
        keys `"run"`, `"metrics"`, `"metric_gaps"`, `"features"`, `"trees"`
        and `"notes"`. All values are plain Python types (numbers, strings,
        lists, dicts, `None`), so the dict is JSON-serialisable. Non-finite
        numbers are given as `None`. Empty logs give a summary that says so.

    Raises:
        ValueError: If `format` is not `"text"`, `"json"` or `"dict"`.

    Examples:
        ```python
        from boostwatch import summarize

        print(summarize(observer.get_logs(), feature_names=list(X.columns)))

        facts = summarize(observer.get_logs(), format="dict")
        best = facts["metrics"][0]["best_iteration"]
        ```
    """
    if format not in ("text", "json", "dict"):
        raise ValueError("format must be 'text', 'json' or 'dict', not {!r}".format(format))

    logs = list(logs)
    framework = _framework(logs)
    summary: Dict[str, Any] = {
        "run": _run_section(logs, framework),
        "metrics": _metric_sections(logs),
        "metric_gaps": [],
        "features": _feature_section(logs, feature_names, framework, top_n),
        "trees": _tree_section(logs, framework),
        "notes": [],
    }
    summary["metric_gaps"] = _metric_gaps(logs, summary["metrics"])
    summary["notes"] = _notes(logs, framework, summary, feature_names)

    if format == "dict":
        return summary
    if format == "json":
        return json.dumps(summary, indent=2)
    return _to_text(summary)


# ----------------------------------------------------------------------
# Sections
# ----------------------------------------------------------------------


def _framework(logs: List[Any]) -> Optional[str]:
    for log in logs:
        fw = getattr(log, "framework", None)
        if fw:
            return fw
    return None


def _iteration(log: Any) -> int:
    if hasattr(log, "iteration"):
        return int(log.iteration)
    return int(log["iteration"])


def _run_section(logs: List[Any], framework: Optional[str]) -> Dict[str, Any]:
    trees_per_iter = sorted({len(log.trees) for log in logs if getattr(log, "trees", None)})
    return {
        "framework": framework,
        "iterations_logged": len(logs),
        "first_iteration": _iteration(logs[0]) if logs else None,
        "last_iteration": _iteration(logs[-1]) if logs else None,
        "trees_per_iteration": trees_per_iter,
        "total_trees": sum(len(getattr(log, "trees", []) or []) for log in logs),
    }


def _split_metric_key(key: str):
    """Split "<dataset>-<metric>" into (dataset, metric).

    Dataset names the user chose can contain "-" (`eval_names=["my-valid"]`),
    and so can metric names (`tweedie-nloglik@1.5`), so take the first split
    whose metric part is a known metric, else the first "-".
    """
    if "-" not in key:
        return None, key
    cuts = [i for i, c in enumerate(key) if c == "-"]
    for i in cuts:
        if _direction(key[i + 1:]) is not None:
            return key[:i], key[i + 1:]
    return key[:cuts[0]], key[cuts[0] + 1:]


def _direction(metric: str) -> Optional[str]:
    base = metric.lower()
    for sep in ("@", ":"):
        base = base.split(sep, 1)[0]
    base = base.rstrip("-")  # XGBoost "ndcg@5-" / "map-" (empty lists count as 0)
    if base in _LOWER_IS_BETTER:
        return "lower"
    if base in _HIGHER_IS_BETTER:
        return "higher"
    return None


def _num(x: Any) -> Optional[float]:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _metric_series(logs: List[Any]) -> Dict[str, List[tuple]]:
    """Map metric key -> [(position, iteration, value)] with finite values only."""
    series: Dict[str, List[tuple]] = {}
    for pos, log in enumerate(logs):
        for key, value in (getattr(log, "metrics", None) or {}).items():
            v = _num(value)
            if v is not None:
                series.setdefault(key, []).append((pos, _iteration(log), v))
    return series


def _metric_sections(logs: List[Any]) -> List[Dict[str, Any]]:
    out = []
    n_logs = len(logs)
    for key, points in _metric_series(logs).items():
        dataset, metric = _split_metric_key(key)
        direction = _direction(metric)
        values = [v for _, _, v in points]
        lo = min(range(len(points)), key=lambda i: values[i])
        hi = max(range(len(points)), key=lambda i: values[i])
        k = max(1, len(points) // 10)
        entry: Dict[str, Any] = {
            "key": key,
            "dataset": dataset,
            "metric": metric,
            "role": "train" if (dataset or "").lower() in _TRAIN_DATASETS else "eval",
            "direction": direction,
            "first": values[0],
            "final": values[-1],
            "final_iteration": points[-1][1],
            "min": values[lo],
            "min_iteration": points[lo][1],
            "max": values[hi],
            "max_iteration": points[hi][1],
            "recent_rounds": k if len(points) > 1 else 0,
            "recent_change": values[-1] - values[-1 - k] if len(points) > 1 else None,
            "best": None,
            "best_iteration": None,
            "rounds_to_best": None,
            "rounds_after_best": None,
            "final_minus_best": None,
        }
        if direction is not None:
            b = lo if direction == "lower" else hi
            entry.update({
                "best": values[b],
                "best_iteration": points[b][1],
                # Rounds trained up to and including the best one: the
                # framework-independent count to train for.
                "rounds_to_best": points[b][0] + 1,
                "rounds_after_best": n_logs - 1 - points[b][0],
                "final_minus_best": values[-1] - values[b],
            })
        out.append(entry)
    return out


def _metric_gaps(logs: List[Any], metrics: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Eval minus train, at the final round and at the eval metric's best round."""
    series = _metric_series(logs)
    train = {m["metric"]: m for m in metrics if m["role"] == "train"}
    gaps = []
    for m in metrics:
        t = train.get(m["metric"])
        if m["role"] != "eval" or t is None:
            continue
        t_by_pos = {pos: v for pos, _, v in series[t["key"]]}
        e_points = series[m["key"]]
        last_pos = e_points[-1][0]
        gap = {
            "metric": m["metric"],
            "eval": m["key"],
            "train": t["key"],
            "gap_final": _diff(m["final"], t_by_pos.get(last_pos)),
            "gap_at_best": None,
            "gap_first": _diff(e_points[0][2], t_by_pos.get(e_points[0][0])),
        }
        if m["rounds_to_best"] is not None:
            gap["gap_at_best"] = _diff(m["best"], t_by_pos.get(m["rounds_to_best"] - 1))
        gaps.append(gap)
    return gaps


def _diff(a: Optional[float], b: Optional[float]) -> Optional[float]:
    return None if a is None or b is None else a - b


def _feature_section(
    logs: List[Any], feature_names: Optional[List[str]], framework: Optional[str], top_n: int
) -> Dict[str, Any]:
    from ..viz.data_export import get_feature_stats

    df = get_feature_stats(logs, feature_names)
    if df.empty:
        return {"features_known": 0, "features_used": 0, "total_splits": 0,
                "top": [], "top1_share": None, "top3_share": None,
                "unused": [], "unknown_feature_splits": 0}
    used = df[df["count"] > 0]
    total_gain = _num(used["total_gain"].sum()) or 0.0
    known = df[df["feature_index"] >= 0]

    def share(g):
        return _num(float(g) / total_gain) if total_gain > 0 else None

    top = [
        {
            "name": str(r.name),
            "feature_index": int(r.feature_index),
            "splits": int(r.count),
            "gain_share": share(r.total_gain),
        }
        for r in used.head(top_n).itertuples(index=False)
    ]
    shares = [share(g) for g in used["total_gain"]]
    return {
        "features_known": int(len(known)),
        "features_used": int((known["count"] > 0).sum()),
        "total_splits": int(used["count"].sum()),
        "top": top,
        "top1_share": shares[0] if shares and shares[0] is not None else None,
        "top3_share": _num(sum(shares[:3])) if shares and shares[0] is not None else None,
        "unused": [str(n) for n in known.loc[known["count"] == 0, "name"]],
        "unknown_feature_splits": int(df.loc[df["feature_index"] < 0, "count"].sum()),
    }


def _pct(values: List[float], q: float) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return float(s[idx])


def _tree_section(logs: List[Any], framework: Optional[str]) -> Dict[str, Any]:
    tree_logs = [log for log in logs if getattr(log, "trees", None)]
    trees = [t for log in tree_logs for t in log.trees]
    if not trees:
        return {"total_trees": 0}
    depths = [int(t.depth) for t in trees]
    leaves = [int(t.num_leaves) for t in trees]
    max_d, max_l = max(depths), max(leaves)

    counts = [int(lf.leaf_count) for t in trees for lf in t.leaves]
    counts_usable = bool(counts) and any(c > 0 for c in counts)

    k = max(1, len(tree_logs) // 10)

    def mean_abs_leaf(chunk):
        vals = [abs(float(lf.leaf_value)) for log in chunk for t in log.trees for lf in t.leaves]
        return _num(sum(vals) / len(vals)) if vals else None

    return {
        "total_trees": len(trees),
        "depth_min": min(depths),
        "depth_median": float(median(depths)),
        "depth_max": max_d,
        "share_at_max_depth": sum(d == max_d for d in depths) / len(trees),
        "leaves_min": min(leaves),
        "leaves_median": float(median(leaves)),
        "leaves_max": max_l,
        "share_at_max_leaves": sum(n == max_l for n in leaves) / len(trees),
        "single_leaf_trees": sum(n <= 1 for n in leaves),
        "leaf_count_kind": "hessian cover" if framework == "xgboost" else "samples",
        "leaf_count_p5": _pct(counts, 0.05) if counts_usable else None,
        "leaf_count_median": _pct(counts, 0.5) if counts_usable else None,
        "leaf_count_min": float(min(counts)) if counts_usable else None,
        "edge_rounds": k,
        "mean_abs_leaf_value_early": mean_abs_leaf(tree_logs[:k]),
        "mean_abs_leaf_value_late": mean_abs_leaf(tree_logs[-k:]),
    }


def _notes(
    logs: List[Any],
    framework: Optional[str],
    summary: Dict[str, Any],
    feature_names: Optional[List[str]],
) -> List[str]:
    notes: List[str] = []
    if not logs:
        return ["No logs: the observer recorded nothing (has the model been trained?)."]
    if framework in _GAIN_MEANING:
        notes.append(_GAIN_MEANING[framework] + "; compare features within this model only.")
    if framework == "catboost":
        notes.append("CatBoost iterations are numbered from 1.")
        if summary["trees"].get("total_trees", 0) == 0:
            notes.append("No tree structure: call observer.finalize(model) after CatBoost training.")
        elif summary["trees"].get("leaf_count_median") is None:
            notes.append("Leaf sample counts are unavailable (CatBoost multiclass reports none).")
    if framework == "xgboost":
        notes.append(
            "XGBoost leaf counts are hessian cover, equal to sample counts only for squared error."
        )
    if not summary["metrics"]:
        if framework == "ngboost":
            notes.append("NGBoost observers record no eval metrics.")
        else:
            notes.append("No eval metrics were logged: pass an eval set to fit() to get them.")
    unknown_dir = [m["key"] for m in summary["metrics"] if m["direction"] is None]
    if unknown_dir:
        notes.append(
            "Direction unknown for {}: min and max given, no best.".format(", ".join(unknown_dir))
        )
    roles = {m["role"] for m in summary["metrics"]}
    if roles == {"eval"}:
        notes.append("No train-set metric logged, so no train/eval gap is reported.")
    elif roles == {"train"}:
        notes.append("Only train-set metrics were logged, so no train/eval gap is reported.")
    if framework == "sklearn" and "train" in roles:
        notes.append("sklearn train-loss is the in-bag loss when subsample < 1.")
    if framework == "xgboost" and any(
        (m.get("dataset") or "").lower().startswith("validation_") for m in summary["metrics"]
    ):
        notes.append(
            "XGBoost names eval sets validation_0, validation_1, ... in eval_set order; "
            "check which one is the training data."
        )
    if feature_names is None:
        notes.append("feature_names not given: features never split on may be missing.")
    if summary["features"].get("unknown_feature_splits"):
        notes.append(
            "{} splits are on an unparseable feature, listed as (unknown).".format(
                summary["features"]["unknown_feature_splits"]
            )
        )
    sizes = summary["run"]["trees_per_iteration"]
    if sizes and max(sizes) > 1:
        notes.append(
            "Several trees per iteration (one per class, distribution parameter or cv fold); "
            "tree statistics pool them."
        )
    return notes


# ----------------------------------------------------------------------
# Text rendering
# ----------------------------------------------------------------------


def _g(x: Optional[float]) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, int) or (isinstance(x, float) and x.is_integer() and abs(x) < 1e9):
        return str(int(x))
    return "{:.6g}".format(x)


def _signed(x: Optional[float]) -> str:
    return "n/a" if x is None else ("+" if x >= 0 else "") + _g(x)


def _p(x: Optional[float]) -> str:
    return "n/a" if x is None else "{:.1f}%".format(100 * x)


def _to_text(s: Dict[str, Any]) -> str:
    run = s["run"]
    lines = ["# boostwatch training summary", ""]
    if run["iterations_logged"] == 0:
        lines.append("No iterations logged.")
        lines += ["", "## Notes"] + ["- " + n for n in s["notes"]]
        return "\n".join(lines) + "\n"

    tpi = run["trees_per_iteration"]
    lines.append(
        "framework: {} | iterations logged: {} (iteration {} to {}) | trees per iteration: {} | "
        "total trees: {}".format(
            run["framework"] or "unknown", run["iterations_logged"], run["first_iteration"],
            run["last_iteration"], "/".join(str(t) for t in tpi) or "0", run["total_trees"],
        )
    )

    lines += ["", "## Metrics"]
    if not s["metrics"]:
        lines.append("none logged")
    for m in s["metrics"]:
        if m["direction"]:
            lines.append(
                "- {key} ({dir} is better): first {first}, final {final}; best {best} at "
                "iteration {bi} (round {rtb} of {n}, {after} round{s} after it); "
                "final minus best {fmb}; change over last {k} round{ks} {rc}".format(
                    key=m["key"], ks="" if m["recent_rounds"] == 1 else "s", dir=m["direction"], first=_g(m["first"]),
                    final=_g(m["final"]), best=_g(m["best"]), bi=m["best_iteration"],
                    rtb=m["rounds_to_best"], n=run["iterations_logged"],
                    after=m["rounds_after_best"], s="" if m["rounds_after_best"] == 1 else "s",
                    fmb=_signed(m["final_minus_best"]),
                    k=m["recent_rounds"], rc=_signed(m["recent_change"]),
                )
            )
        else:
            lines.append(
                "- {key} (direction unknown): first {first}, final {final}; min {mn} at "
                "iteration {mni}; max {mx} at iteration {mxi}; change over last {k} round{ks} "
                "{rc}".format(
                    key=m["key"], ks="" if m["recent_rounds"] == 1 else "s", first=_g(m["first"]), final=_g(m["final"]),
                    mn=_g(m["min"]), mni=m["min_iteration"], mx=_g(m["max"]),
                    mxi=m["max_iteration"], k=m["recent_rounds"], rc=_signed(m["recent_change"]),
                )
            )
    for g in s["metric_gaps"]:
        lines.append(
            "- gap {eval} minus {train}: first {f}, at best {b}, final {fi}".format(
                eval=g["eval"], train=g["train"], f=_signed(g["gap_first"]),
                b=_signed(g["gap_at_best"]), fi=_signed(g["gap_final"]),
            )
        )

    f = s["features"]
    lines += ["", "## Features"]
    if not f["total_splits"]:
        lines.append("no splits logged")
    else:
        lines.append(
            "{} of {} features split on, {} splits in total; top feature holds {} of gain, "
            "top 3 hold {}".format(
                f["features_used"], f["features_known"], f["total_splits"],
                _p(f["top1_share"]), _p(f["top3_share"]),
            )
        )
        lines.append("| rank | feature | splits | gain share |")
        lines.append("|---|---|---|---|")
        for i, row in enumerate(f["top"], 1):
            lines.append("| {} | {} | {} | {} |".format(
                i, row["name"], row["splits"], _p(row["gain_share"])))
        if f["unused"]:
            shown = f["unused"][:20]
            more = len(f["unused"]) - len(shown)
            lines.append("never split on ({}): {}{}".format(
                len(f["unused"]), ", ".join(shown), " (+{} more)".format(more) if more else ""))

    t = s["trees"]
    lines += ["", "## Trees"]
    if not t.get("total_trees"):
        lines.append("no tree structure logged")
    else:
        lines.append("depth: min {}, median {}, max {} ({} of trees at the max)".format(
            t["depth_min"], _g(t["depth_median"]), t["depth_max"], _p(t["share_at_max_depth"])))
        lines.append("leaves per tree: min {}, median {}, max {} ({} of trees at the max)".format(
            t["leaves_min"], _g(t["leaves_median"]), t["leaves_max"], _p(t["share_at_max_leaves"])))
        lines.append("single-leaf trees (no split): {}".format(t["single_leaf_trees"]))
        if t["leaf_count_median"] is not None:
            lines.append("leaf {}: min {}, 5th percentile {}, median {}".format(
                t["leaf_count_kind"], _g(t["leaf_count_min"]), _g(t["leaf_count_p5"]),
                _g(t["leaf_count_median"])))
        lines.append("mean |leaf value|: first {k} rounds {e}, last {k} rounds {l}".format(
            k=t["edge_rounds"], e=_g(t["mean_abs_leaf_value_early"]),
            l=_g(t["mean_abs_leaf_value_late"])))

    if s["notes"]:
        lines += ["", "## Notes"] + ["- " + n for n in s["notes"]]
    return "\n".join(lines) + "\n"
