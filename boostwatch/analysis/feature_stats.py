"""Per-feature split statistics (count, total gain, average gain) from observer logs."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union


def compute_feature_stats(
    observer_logs: List[Any],
    feature_names: Optional[List[str]] = None,
) -> Dict[int, Dict[str, Any]]:
    """Return split count and gain per feature, summed over all trees and iterations.

    Use it to rank features by how often the model split on them and how
    much those splits gained. `observer.feature_stats()` is the same call on
    an observer's own logs; `boostwatch.get_feature_stats` returns the same
    numbers as a DataFrame.

    Gains are summed as each framework reports them (see `SplitInfo.gain`),
    so compare features within one model, not across frameworks. For
    CatBoost, `total_gain` per feature equals CatBoost's global feature
    importance. Logs from `lgb.cv` pool all folds, so counts are roughly
    `nfold` times those of a single fit.

    Args:
        observer_logs: The logs to summarise: a list of `IterationLog`
            objects (from `observer.get_logs()`), or legacy v0.1 log dicts of
            the form `{"iteration": int, "splits": [{"feature": int, "gain": float}, ...]}`.
            The two forms can be mixed.
        feature_names: Feature names indexed by feature index. When given,
            they override names stored in the splits, and every listed
            feature appears in the result even if never split on. `None`
            uses the first non-empty `SplitInfo.feature_name` seen for each
            feature (always `None` for legacy dicts).

    Returns:
        A dict mapping feature index (`int`) to a dict with keys:

        - `"count"` (`int`): number of splits on the feature.
        - `"total_gain"` (`float`): sum of the splits' gains.
        - `"avg_gain"` (`float`): `total_gain / count`, or `0.0` when `count` is 0.
        - `"name"` (`str` or `None`): the feature's name, if known.

        Keys are in order of first appearance in the logs, followed by any
        never-split features from `feature_names`; they are not sorted. A
        feature index of `-1` (an unparseable split, see
        `SplitInfo.feature_index`) appears as its own key, always with
        `"name": None`, since it may group several features. Empty logs give
        `{}` without `feature_names`, or a zero entry per name with them.

    Examples:
        ```python
        from boostwatch import compute_feature_stats

        stats = compute_feature_stats(observer.get_logs(), list(X.columns))
        ranked = sorted(stats.items(), key=lambda kv: kv[1]["total_gain"], reverse=True)
        for idx, s in ranked[:5]:
            print(s["name"], s["count"], round(s["avg_gain"], 3))
        ```
    """
    stats: Dict[int, Dict[str, Any]] = {}

    for log in observer_logs:
        splits = _iter_splits(log)
        for split in splits:
            feat_idx, gain, feat_name = _unpack_split(split)

            if feat_idx not in stats:
                stats[feat_idx] = {"count": 0, "total_gain": 0.0, "name": None}

            stats[feat_idx]["count"] += 1
            stats[feat_idx]["total_gain"] += gain

            # Prefer feature_names argument; fall back to name embedded in split.
            # Index -1 (unparseable split) may group several features: no name.
            if feat_idx < 0:
                continue
            if feature_names and feat_idx < len(feature_names):
                stats[feat_idx]["name"] = feature_names[feat_idx]
            elif feat_name and stats[feat_idx]["name"] is None:
                stats[feat_idx]["name"] = feat_name

    # Compute averages and fill in any feature indices implied by feature_names
    if feature_names:
        for i, name in enumerate(feature_names):
            if i not in stats:
                stats[i] = {"count": 0, "total_gain": 0.0, "name": name}

    for feat_idx, s in stats.items():
        s["avg_gain"] = s["total_gain"] / s["count"] if s["count"] > 0 else 0.0

    return stats


# ---------------------------------------------------------------------------
# Internal helpers — support both IterationLog dataclass and legacy dicts
# ---------------------------------------------------------------------------

def _iter_splits(log: Any):
    """Yield split objects from either an IterationLog or a legacy log dict."""
    # New dataclass format
    if hasattr(log, "trees"):
        for tree in log.trees:
            for split in tree.splits:
                yield split
        return
    # Legacy flat-dict format: {"iteration": ..., "splits": [...]}
    for split in log.get("splits", []):
        yield split


def _unpack_split(split: Any):
    """Return (feature_index, gain, feature_name) from either format."""
    if hasattr(split, "feature_index"):
        # SplitInfo dataclass
        return split.feature_index, split.gain, getattr(split, "feature_name", None)
    # Legacy dict: {"feature": int, "gain": float}
    return split["feature"], float(split.get("gain", 0.0)), None
