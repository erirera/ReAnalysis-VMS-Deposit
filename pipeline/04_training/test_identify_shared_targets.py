import numpy as np
import pytest
from rasterio.transform import from_origin

from identify_shared_targets import agreement_map, zone_features


def test_agreement_uses_each_models_scores_and_includes_cutoff_ties():
    study = np.array([[True, True, True], [True, True, False]])
    rf = np.array([[1.0, 0.9, 0.9], [0.2, 0.1, -9999]])
    xgb = np.array([[0.1, 0.9, 0.9], [1.0, 0.2, -9999]])
    actual, rf_cut, xgb_cut = agreement_map(rf, xgb, study, 40)
    assert rf_cut == pytest.approx(0.9) and xgb_cut == pytest.approx(0.9)
    np.testing.assert_array_equal(actual, [[1, 3, 3], [2, 0, 255]])
    with pytest.raises(ValueError, match="finite"):
        agreement_map(np.full(study.shape, np.nan), xgb, study, 40)


def test_zones_use_four_neighbours_count_deposits_and_measure_polygon_distance():
    classes = np.array([[3, 0, 3], [0, 3, 3]], dtype=np.uint8)
    scores = np.ones(classes.shape)
    known = np.array([[50.0, 150.0], [150.0, 150.0]])
    zones = zone_features(classes, from_origin(0, 200, 100, 100), "EPSG:2953",
                          scores, scores, scores * 100, scores * 100, known, 10)
    assert sorted(zones.cell_count.tolist()) == [1, 3]
    assert sorted(zones.known_vms_count.tolist()) == [0, 1]
    assert zones.area_km2.sum() == pytest.approx(0.04)
    assert zones.nearest_known_vms_m.min() == pytest.approx(0.0)
    assert zones.nearest_known_vms_m.max() == pytest.approx(50.0)
