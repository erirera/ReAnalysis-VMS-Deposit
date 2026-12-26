import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from build_dataset import FEATURE_RASTERS
from build_preliminary_maps import read_predictors, score_grid, select_features
from config import NODATA_VALUE


def test_core_selection_excludes_six_sparse_elements_but_keeps_compositional_features():
    selected = [name for name, _ in select_features(FEATURE_RASTERS, "core11")]
    all_names = [name for name, _ in FEATURE_RASTERS]
    removed = set(all_names) - set(selected)
    assert removed == {f"geochem_{element}_ppm_log10_idw" for element in ("bi", "cd", "in", "mn", "sn", "tl")}
    assert len(selected) == 45
    assert len([name for name in selected if name.startswith("geochem_")]) == 19
    assert len([name for name in selected if name.startswith(("geochem_pca_", "geochem_fa_"))]) == 8
    assert selected == [name for name in all_names if name not in removed]
    assert select_features(FEATURE_RASTERS, "all17") == FEATURE_RASTERS
    with pytest.raises(ValueError, match="all six"):
        select_features(FEATURE_RASTERS[:-14], "core11")


def test_read_predictors_keeps_order_and_masks_nodata(tmp_path):
    profile = {
        "driver": "GTiff", "height": 2, "width": 2, "count": 1,
        "dtype": "float32", "crs": "EPSG:2953",
        "transform": from_origin(0, 200, 100, 100), "nodata": -9999,
    }
    first, second = tmp_path / "first.tif", tmp_path / "second.tif"
    for path, values in ((first, [[1, -9999], [3, 4]]), (second, [[5, 6], [7, 8]])):
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(np.array(values, dtype=np.float32), 1)
    study = np.array([[True, True], [False, True]])
    actual = read_predictors([("second", second), ("first", first)], study, profile)
    np.testing.assert_equal(actual, [[5, 1], [6, np.nan], [8, 4]])
    bad_reference = {**profile, "transform": from_origin(1, 200, 100, 100)}
    with pytest.raises(ValueError, match="grid does not match"):
        read_predictors([("first", first)], study, bad_reference)


def test_score_grid_masks_outside_and_rejects_bad_scores():
    study = np.array([[True, False], [True, False]])
    np.testing.assert_equal(score_grid(np.array([0.2, 0.9]), study),
                            np.array([[0.2, NODATA_VALUE], [0.9, NODATA_VALUE]], dtype=np.float32))
    for values in (np.array([np.nan, 0.5]), np.array([0.2, 1.1]), np.array([0.2])):
        with pytest.raises(ValueError):
            score_grid(values, study)
