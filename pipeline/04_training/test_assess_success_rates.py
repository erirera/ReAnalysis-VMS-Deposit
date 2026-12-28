import numpy as np
import pytest

from assess_success_rates import area_capture


def test_capture_uses_grid_quantiles_including_ties_and_sample_counts():
    grid = np.array([0.1, 0.2, 0.5, 0.5, 0.9])
    points = np.array([0.5, 0.9, 0.2, 0.5])
    labels = np.array([1, 1, 0, 0])
    result = area_capture(grid, points, labels, np.array([20, 40]))
    row = result.iloc[1]
    assert row.score_cutoff == pytest.approx(0.5)
    assert row.selected_cells == 3 and row.actual_area_pct == 60
    assert (row.tp, row.fn, row.fp, row.tn) == (2, 0, 1, 1)
    assert row.sensitivity == 1 and row.specificity == 0.5 and row.precision == pytest.approx(2 / 3)


def test_capture_handles_no_selected_labels_and_rejects_bad_inputs():
    result = area_capture(np.array([0.0, 1.0]), np.array([0.0, 0.0]), np.array([0, 1]), np.array([10]))
    assert np.isnan(result.iloc[0].precision)
    with pytest.raises(ValueError):
        area_capture(np.array([np.nan]), np.array([0.0]), np.array([1]), np.array([10]))
