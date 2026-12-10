# Installation

boostwatch requires **Python 3.9 or newer**.

## Core install

```bash
pip install boostwatch
```

The core install pulls in `numpy`, `pandas`, `matplotlib` and `scikit-learn`.
That is all you need for sklearn's `GradientBoostingClassifier` and
`GradientBoostingRegressor`, so they have no extra.

## Framework extras

Each other framework is an optional extra, so you only install what you use:

```bash
pip install "boostwatch[lightgbm]"
pip install "boostwatch[xgboost]"
pip install "boostwatch[catboost]"
pip install "boostwatch[ngboost]"
pip install "boostwatch[all]"       # all four frameworks
```

The quotes stop shells such as zsh from expanding the square brackets.

On macOS, LightGBM and XGBoost need the OpenMP runtime. If importing either
fails with `Library not loaded: @rpath/libomp.dylib`, install it with
[Homebrew](https://brew.sh): `brew install libomp`.

Framework packages are imported lazily: `import boostwatch` works without any
of them, and a framework is only imported when you create an observer for it.

## Version requirements

| Package | Minimum version | Installed by |
|---|---|---|
| Python | 3.9 | |
| numpy | 1.21.0 | core |
| pandas | 1.3.0 | core |
| matplotlib | 3.4.0 | core |
| scikit-learn | 0.24.0 | core |
| lightgbm | 3.0.0 | `lightgbm`, `all` |
| xgboost | 1.5.0 | `xgboost`, `all` |
| catboost | 1.0.0 | `catboost`, `all` |
| ngboost | 0.3.0 | `ngboost`, `all` |

!!! note "XGBoost 2.0 and later"
    XGBoost 2.0 removed the `callbacks` argument from the sklearn API's
    `fit()`. Set the callbacks on the estimator instead; see the
    [XGBoost guide](guides/xgboost.md).

## Other extras

| Extra | Contents |
|---|---|
| `test` | `pytest`, for running the test suite |
| `dev` | `pytest`, `jupyter`, `ipykernel`, for the example notebooks |
| `docs` | `mkdocs-material`, `mkdocstrings[python]`, for building this site |

## From source

```bash
git clone https://github.com/HSarwat/boostwatch.git
cd boostwatch
pip install -e ".[all,test]"
pytest
```

To build this documentation locally:

```bash
pip install -e ".[docs]"
mkdocs serve
```
