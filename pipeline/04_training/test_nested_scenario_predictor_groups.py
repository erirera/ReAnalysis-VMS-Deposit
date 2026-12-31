import numpy as np
import pandas as pd
import pytest
from rasterio.transform import from_origin

from nested_scenario_predictor_groups import build_training, selected_values


def test_scenario_training_reuses_generated_cells_and_preserves_label_strategy():
    features = np.array([[1., 2.], [3., 4.], [5., 6.], [7., 8.]])
    labels = np.array([1, 0, 1, 0])
    fit = np.array([True, True, True, False])
    generated = np.array([[9., 10.]])
    x2, y2 = build_training("scenario2", features, labels, fit, generated)
    x3, y3 = build_training("scenario3", features, labels, fit, generated)
    x4, y4 = build_training("scenario4", features, labels, fit, generated)
    np.testing.assert_array_equal(x2, [[1., 2.], [5., 6.], [9., 10.]])
    np.testing.assert_array_equal(x3, x2)
    np.testing.assert_array_equal(y2, [1, 1, 0])
    np.testing.assert_array_equal(y3, y2)
    np.testing.assert_array_equal(x4, [[1., 2.], [3., 4.], [5., 6.], [9., 10.]])
    np.testing.assert_array_equal(y4, [1, 0, 1, 0])
    with pytest.raises(ValueError, match="count"):
        build_training("scenario4", features, labels, fit, np.empty((0, 2)))
    with pytest.raises(ValueError, match="complete"):
        build_training("scenario3", features, labels, fit, np.array([[9., np.nan]]))


def test_saved_cells_check_labels_buffers_and_easting_band():
    study = np.ones((1, 3), dtype=bool)
    transform = from_origin(0, 10000, 10000, 10000)
    grid = np.array([[1., 2.], [3., 4.], [5., 6.]])
    rows = pd.DataFrame([{"row": 0, "col": 1, "x": 15000., "y": 5000., "seed": 42}])
    args = (rows, 42, grid, study, transform, np.array([0]), np.array([[25000., 5000.]]))
    np.testing.assert_array_equal(selected_values(*args, np.array([0, 1, 2]), 2), grid[[1]])
    with pytest.raises(ValueError, match="labelled"):
        selected_values(*args[:5], np.array([1]), *args[6:], None, 2)
    with pytest.raises(ValueError, match="buffer"):
        selected_values(*args[:6], np.array([[15000., 5000.]]), None, 2)
    with pytest.raises(ValueError, match="easting"):
        selected_values(*args, np.array([0, 1, 2]), 1)
    with pytest.raises(ValueError, match="seed"):
        selected_values(rows, 43, *args[2:], None, 2)
