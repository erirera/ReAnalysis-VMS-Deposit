import numpy as np
import pandas as pd
import pytest
from rasterio.transform import from_origin, xy

from explain_final_models_shap import assemble_scenario_training, check_additivity, positive_class_shap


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


def test_scenario_training_uses_reviewed_or_saved_generated_negatives():
    study = np.ones((2, 4), dtype=bool)
    transform = from_origin(0, 200, 100, 100)
    grid = np.arange(16, dtype=np.float32).reshape(8, 2)
    rows = np.array([0, 0, 0, 1])
    cols = np.array([0, 1, 2, 0])
    xs, ys = xy(transform, rows, cols)
    frame = pd.DataFrame({
        "point_id": ["p1", "n1", "p2", "n2"], "label": [1, 0, 1, 0],
        "x": xs, "y": ys, "f1": grid[[0, 1, 2, 4], 0], "f2": grid[[0, 1, 2, 4], 1],
    })
    sx, sy = xy(transform, [1, 1], [1, 2])
    selected = pd.DataFrame({"row": [1, 1], "col": [1, 2], "x": sx, "y": sy})

    points1, X1 = assemble_scenario_training(frame, ["f1", "f2"], study, transform, grid, None, "1")
    assert points1["point_id"].tolist() == frame["point_id"].tolist()
    np.testing.assert_array_equal(X1, grid[[0, 1, 2, 4]])
    points3, X3 = assemble_scenario_training(frame, ["f1", "f2"], study, transform, grid, selected, "3")
    assert points3["point_source"].tolist() == ["deposit", "deposit", "generated_negative", "generated_negative"]
    np.testing.assert_array_equal(X3, grid[[0, 2, 5, 6]])

    selected.loc[0, ["row", "col"]] = [0, 0]
    with pytest.raises(ValueError, match="unlabelled study cells"):
        assemble_scenario_training(frame, ["f1", "f2"], study, transform, grid, selected, "3")
