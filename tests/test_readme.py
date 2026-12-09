"""Every Quickstart snippet in README.md must run as written and capture data."""

import re
from pathlib import Path

import pytest

README = Path(__file__).resolve().parent.parent / "README.md"


def _quickstart_snippets():
    text = README.read_text(encoding="utf-8")
    quickstart = text.split("## Quickstart", 1)[1].split("\n## ", 1)[0]
    sections = re.split(r"^### (.+)$", quickstart, flags=re.M)[1:]
    snippets = []
    for title, body in zip(sections[::2], sections[1::2]):
        for code in re.findall(r"```python\n(.*?)```", body, flags=re.S):
            snippets.append(pytest.param(code, id=title.strip()))
    return snippets


@pytest.mark.parametrize("code", _quickstart_snippets())
def test_readme_quickstart_runs(code, binary_data, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # CatBoost writes catboost_info/ to the cwd
    for module in ("lightgbm", "xgboost", "catboost", "ngboost"):
        if "import " + module in code or "from " + module in code:
            pytest.importorskip(module)

    X, X_train, X_test, y_train, y_test = binary_data
    namespace = {
        "X": X,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }
    exec(compile(code, str(README), "exec"), namespace)

    observer = namespace["observer"]
    assert len(observer.get_logs()) > 0, "snippet ran but captured no iterations"
