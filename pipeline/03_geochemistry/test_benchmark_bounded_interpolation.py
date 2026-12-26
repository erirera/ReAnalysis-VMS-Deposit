import numpy as np
import pytest

from benchmark_bounded_interpolation import interpolate_anisotropic, scores
from build_till_geochem_features import idw_interpolate_to_grid


def test_anisotropic_limits_euclidean_distance_and_handles_exact_point():
    xy = np.array([[0.0, 0.0], [6000.0, 0.0]])
    values = np.array([3.0, 9.0])
    test = np.array([[0.0, 0.0], [3000.0, 0.0], [12000.0, 0.0]])
    result = interpolate_anisotropic(xy, values, test, 90.0, 5000.0)
    assert result[0] == 3.0
    assert result[1] == pytest.approx(6.0)
    assert np.isnan(result[2])


def test_equal_coverage_with_production_isotropic_interpolator():
    xy = np.array([[0.0, 0.0], [10000.0, 0.0], [1000.0, 1000.0]])
    values = np.array([1.0, 2.0, 3.0])
    test = np.array([[0.0, 0.0], [5000.0, 0.0], [20000.0, 0.0]])
    iso, _ = idw_interpolate_to_grid(xy, values, test, k=2, max_distance=5000)
    aniso = interpolate_anisotropic(xy, values, test, 75.0, 5000, k=2)
    np.testing.assert_array_equal(np.isfinite(iso), np.isfinite(aniso))


def test_metrics_report_uncovered_points():
    result = scores(np.array([1.0, 2.0, 3.0]), np.array([1.0, np.nan, 2.0]))
    assert result["validation_n"] == 3
    assert result["predicted_n"] == 2
    assert result["coverage_pct"] == pytest.approx(200 / 3)
    assert result["rmse"] == pytest.approx(np.sqrt(0.5))
