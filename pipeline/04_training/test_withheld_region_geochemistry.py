import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

from withheld_region_geochemistry import (
    CORE_11_ELEMENTS,
    SPARSE_6_ELEMENTS,
    build_fold_geochemistry,
)


def stations_fixture():
    rng = np.random.default_rng(42)
    n = 15
    data = pd.DataFrame({
        element: rng.uniform(1, 100, size=n) for element in CORE_11_ELEMENTS + SPARSE_6_ELEMENTS
    })
    return gpd.GeoDataFrame(
        data, geometry=gpd.points_from_xy(np.arange(n) * 10, np.zeros(n)), crs="EPSG:2953"
    )


def test_withheld_station_does_not_affect_training_region_features():
    stations = stations_fixture()
    points = np.array([[0.0, 0.0], [30000.0, 0.0]])
    result = build_fold_geochemistry(stations.iloc[:-1], points)
    stations.loc[stations.index[-1], CORE_11_ELEMENTS + SPARSE_6_ELEMENTS] = 1000000.0
    repeated = build_fold_geochemistry(stations.iloc[:-1], points)
    pd.testing.assert_frame_equal(result, repeated)
    assert result.shape == (2, 25)
    assert result.iloc[0].notna().all()
    assert result.iloc[1].isna().all()


def test_missing_positive_training_values_fail_explicitly():
    stations = stations_fixture()
    stations[CORE_11_ELEMENTS[0]] = 0.0
    with pytest.raises(ValueError, match="No positive training-region values"):
        build_fold_geochemistry(stations, np.array([[0.0, 0.0]]))


def test_core_only_rebuild_matches_core_columns_and_ignores_sparse_elements():
    stations = stations_fixture()
    points = np.array([[0.0, 0.0], [30000.0, 0.0]])
    full = build_fold_geochemistry(stations, points)
    core = build_fold_geochemistry(stations.drop(columns=SPARSE_6_ELEMENTS), points, core_only=True)
    assert core.shape == (2, 19)
    pd.testing.assert_frame_equal(core, full[core.columns])
    assert core.iloc[0].notna().all() and core.iloc[1].isna().all()


def test_custom_interpolator_receives_core_and_sparse_distance_limits():
    calls = []

    def custom(sample_xy, values, points, k, power, limit):
        calls.append((k, power, limit))
        return np.full(len(points), np.log10(values.size))

    result = build_fold_geochemistry(stations_fixture(), np.array([[0.0, 0.0]]), interpolator=custom)
    assert calls.count((12, 2.0, 5000.0)) == 11
    assert calls.count((12, 2.0, 3500.0)) == 6
    assert result.shape == (1, 25) and result.notna().all().all()


@pytest.mark.parametrize("invalid", [np.array([np.inf]), np.array([1.0, 2.0])])
def test_invalid_custom_interpolation_fails(invalid):
    def custom(sample_xy, values, points, k, power, limit):
        return invalid

    with pytest.raises(ValueError, match="Invalid interpolation output"):
        build_fold_geochemistry(stations_fixture(), np.array([[0.0, 0.0]]), interpolator=custom)
