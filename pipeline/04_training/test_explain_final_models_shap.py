import numpy as np
import pytest

from explain_final_models_shap import check_additivity, positive_class_shap


def test_positive_class_extraction_accepts_rf_and_xgboost_shapes():
    values = np.arange(24).reshape(3, 4, 2)
    rf_values, rf_base = positive_class_shap(values, np.array([0.6, 0.4]), (3, 4))
    np.testing.assert_array_equal(rf_values, values[:, :, 1])
    assert rf_base == 0.4
    xgb_values, xgb_base = positive_class_shap(values[:, :, 1], np.array(0.3), (3, 4))
    np.testing.assert_array_equal(xgb_values, values[:, :, 1])
    assert xgb_base == 0.3
    with pytest.raises(ValueError):
        positive_class_shap(values, np.array(0.4), (3, 4))


def test_additivity_rejects_misaligned_or_incorrect_contributions():
    values = np.array([[0.1, -0.2], [0.2, 0.3]])
    assert check_additivity(values, 0.4, np.array([0.3, 0.9])) < 1e-10
    with pytest.raises(ValueError):
        check_additivity(values, 0.4, np.array([0.3, 0.8]))
    with pytest.raises(ValueError):
        check_additivity(values, 0.4, np.array([0.3]))
