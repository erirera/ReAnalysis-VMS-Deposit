import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from nested_predictor_groups import held_out_importance


def test_held_out_importance_keeps_repeats_and_is_reproducible():
    X = np.array([[0, np.nan], [1, 0], [2, 1], [3, 0]], dtype=float)
    y = np.array([0, 0, 1, 1])
    model = DummyClassifier(strategy="prior").fit(np.nan_to_num(X), y)
    result = held_out_importance(model, np.nan_to_num(X), y, ["first", "second"], 42, repeats=3)
    assert result["feature"].tolist() == ["first"] * 3 + ["second"] * 3
    assert result["repeat"].tolist() == [0, 1, 2, 0, 1, 2]
    assert (result["roc_auc_drop"] == 0).all()
    assert result.equals(held_out_importance(model, np.nan_to_num(X), y, ["first", "second"], 42, repeats=3))


def test_held_out_importance_rejects_mismatched_names_or_one_class():
    model = DummyClassifier().fit([[0], [1]], [0, 1])
    with pytest.raises(ValueError, match="feature"):
        held_out_importance(model, np.array([[0], [1]]), np.array([0, 1]), ["a", "b"], 42)
    with pytest.raises(ValueError, match="both classes"):
        held_out_importance(model, np.array([[0], [1]]), np.array([1, 1]), ["a"], 42)


def test_held_out_importance_identifies_predictive_column():
    X = np.column_stack((np.arange(100), np.ones(100)))
    y = (X[:, 0] >= 50).astype(int)
    model = LogisticRegression().fit(X, y)
    scores = held_out_importance(model, X, y, ["signal", "constant"], 42, repeats=5)
    means = scores.groupby("feature")["roc_auc_drop"].mean()
    assert means["signal"] > 0.3
    assert means["constant"] == 0
