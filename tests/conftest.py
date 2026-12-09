import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.model_selection import train_test_split

N_ESTIMATORS = 15


def _split(dataset):
    X = pd.DataFrame(dataset.data, columns=dataset.feature_names)
    y = dataset.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=0, stratify=y
    )
    return X, X_train, X_test, y_train, y_test


@pytest.fixture(params=["binary", "multiclass"])
def task(request):
    """(kind, X, X_train, X_test, y_train, y_test) for a binary and a multiclass problem."""
    ds = load_breast_cancer() if request.param == "binary" else load_iris()
    return (request.param,) + _split(ds)


@pytest.fixture
def binary_data():
    return _split(load_breast_cancer())


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")
