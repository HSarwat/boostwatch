"""Every public function must document its summary, inputs and output."""

import ast
import inspect
import textwrap

import pytest

import boostwatch
from boostwatch.analysis import feature_stats, summary, tree_analysis
from boostwatch.core import base, log_schema
from boostwatch.viz import charts, data_export, report, themes

MODULES = [charts, data_export, report, themes, feature_stats, summary, tree_analysis]


def _public_callables():
    seen = {}
    for name in boostwatch.__all__:
        obj = getattr(boostwatch, name)
        seen["boostwatch." + name] = obj
    for mod in MODULES:
        for name, obj in vars(mod).items():
            if inspect.isfunction(obj) and obj.__module__ == mod.__name__ and not name.startswith("_"):
                seen[mod.__name__ + "." + name] = obj
    observers = [base.BaseObserver]
    from boostwatch.integrations import catboost, lightgbm, ngboost, sklearn_gbt, xgboost

    observers += [
        lightgbm.LightGBMObserver,
        xgboost.XGBoostObserver,
        catboost.CatBoostObserver,
        ngboost.NGBoostObserver,
        sklearn_gbt.SklearnGBTObserver,
    ]
    for cls in observers:
        for name, obj in vars(cls).items():
            if inspect.isfunction(obj) and not name.startswith("_"):
                seen["{}.{}".format(cls.__name__, name)] = obj
    return seen


CALLABLES = _public_callables()


def _always_raises(func):
    """True if the function body (after the docstring) is a single raise."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
    body = tree.body[0].body
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant):
        body = body[1:]
    return len(body) == 1 and isinstance(body[0], ast.Raise)


@pytest.mark.parametrize("qualname", sorted(CALLABLES))
def test_public_callable_is_documented(qualname):
    obj = CALLABLES[qualname]
    doc = inspect.getdoc(obj)
    assert doc and doc.strip(), "missing docstring"
    if inspect.isclass(obj):
        return
    params = [
        p for p in inspect.signature(obj).parameters.values()
        if p.name not in ("self", "cls")
    ]
    if params:
        assert "Args:" in doc, "documents no inputs (Args:)"
        for p in params:
            label = ("**" if p.kind is p.VAR_KEYWORD else "*" if p.kind is p.VAR_POSITIONAL else "") + p.name
            assert label + ":" in doc or p.name + ":" in doc, "argument {!r} not documented".format(p.name)
    returns_none = inspect.signature(obj).return_annotation in ("None", None)
    if _always_raises(obj):
        assert "Raises:" in doc, "always raises but documents no Raises:"
    elif not returns_none:
        assert "Returns:" in doc, "documents no output (Returns:)"


@pytest.mark.parametrize(
    "cls", [log_schema.SplitInfo, log_schema.LeafInfo, log_schema.TreeLog, log_schema.IterationLog]
)
def test_log_schema_fields_documented(cls):
    doc = inspect.getdoc(cls)
    assert "Attributes:" in doc
    for field in cls.__dataclass_fields__:
        assert field + ":" in doc, "field {!r} not documented".format(field)
