import numpy as np
import pytest

from negative_label_sensitivity import make_model, remove_training_negatives


def test_removal_preserves_positives_and_validation_and_is_nested():
    labels = np.array([1, 0, 0, 0, 0, 0, 1, 0, 0, 1])
    train = np.array([True, True, True, True, True, True, True, True, False, False])
    keep_10, dropped_10 = remove_training_negatives(train, labels, 0.2, 42)
    keep_20, dropped_20 = remove_training_negatives(train, labels, 0.5, 42)
    assert set(dropped_10).issubset(set(dropped_20))
    assert len(dropped_10) == 1 and len(dropped_20) == 3
    assert keep_20[labels == 1].tolist() == train[labels == 1].tolist()
    assert not keep_10[~train].any() and not keep_20[~train].any()
    np.testing.assert_array_equal(
        dropped_20, remove_training_negatives(train, labels, 0.5, 42)[1]
    )


def test_invalid_removal_rate_is_rejected():
    with pytest.raises(ValueError, match="Removal rate"):
        remove_training_negatives(np.array([True]), np.array([0]), 1.0, 42)


@pytest.mark.parametrize("name", ["random_forest", "xgboost"])
def test_models_fit_with_training_missingness(name):
    X = np.array([[1, np.nan], [2, np.nan], [3, np.nan], [4, np.nan]], dtype=float)
    y = np.array([0, 0, 1, 1])
    model = make_model(name, 42, 2, 2)
    model.fit(X, y)
    assert np.isfinite(model.predict_proba(X)).all()
