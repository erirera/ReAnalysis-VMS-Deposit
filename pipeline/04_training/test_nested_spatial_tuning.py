import numpy as np
import pytest

import nested_spatial_tuning
from nested_spatial_tuning import inner_splits, tune_parameters, tuned_model


def test_class_weight_is_computed_from_fit_labels():
    model = tuned_model("xgboost", {"max_depth": 2}, 42, np.array([0, 0, 0, 1]))
    assert model.named_steps["xgbclassifier"].scale_pos_weight == 3
    with pytest.raises(ValueError, match="Both classes"):
        tuned_model("xgboost", {"max_depth": 2}, 42, np.array([0, 0]))


def test_inner_splits_are_disjoint_spatial_and_complete():
    coords = np.array([[x, y] for x in (0, 20000, 40000, 60000) for y in (0, 1000)], dtype=float)
    labels = np.tile([0, 1], 4)
    inner, splits = inner_splits(coords, labels)
    assert set(inner) == set(range(4))
    for training, validation in splits:
        assert not (training & validation).any()
        assert (training | validation).all()
        assert set(labels[training]) == {0, 1}
        assert set(labels[validation]) == {0, 1}


def test_tuning_selects_first_parameter_set_on_a_tie(monkeypatch):
    class Model:
        def fit(self, X, y):
            return self

        def predict_proba(self, X):
            return np.column_stack([1 - X[:, 0], X[:, 0]])

    monkeypatch.setattr(nested_spatial_tuning, "tuned_model", lambda *args: Model())
    X = np.array([[0.1], [0.9], [0.2], [0.8]])
    y = np.array([0, 1, 0, 1])
    splits = [(np.array([False, False, True, True]), np.array([True, True, False, False])),
              (np.array([True, True, False, False]), np.array([False, False, True, True]))]
    best, score, records = tune_parameters("random_forest", X, y, splits, 42)
    assert best == 0
    assert score == 1
    assert len(records) == 8
