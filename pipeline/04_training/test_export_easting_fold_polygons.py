import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import box

from compare_negative_strategies import easting_quantile_folds
from export_easting_fold_polygons import build_fold_polygons


def test_export_preserves_fold_boundaries_and_ties(tmp_path):
    eastings = np.array([0., 1., 1., 2., 3., 4., 5., 6., 7., 8., 9.])
    folds, boundaries = easting_quantile_folds(eastings)
    assignments = pd.DataFrame({
        "point_id": [f"p{i}" for i in range(len(eastings))],
        "x": eastings,
        "y": np.ones(len(eastings)),
        "label": np.arange(len(eastings)) % 2,
        "easting_quantile_fold": folds,
    })
    study = gpd.GeoDataFrame(geometry=[box(0, 0, 10, 2)], crs="EPSG:2953")
    result = build_fold_polygons(study, assignments)
    path = tmp_path / "folds.gpkg"
    result.to_file(path, layer="easting_quantile_folds", driver="GPKG", index=False)
    result = gpd.read_file(path, layer="easting_quantile_folds")

    assert result["fold"].tolist() == list(range(5))
    assert result["label_n"].tolist() == np.bincount(folds, minlength=5).tolist()
    np.testing.assert_array_equal(result["east_m"].to_numpy()[:-1], boundaries)
    assert result.geometry.union_all().equals(study.geometry.iloc[0])
    assert sum(result.area) == pytest.approx(study.area.sum())
    assert all(geometry.is_valid and geometry.geom_type == "Polygon" for geometry in result.geometry)
    assert boundaries[0] == 1
    assert (folds[eastings == boundaries[0]] == 0).all()
    points = shapely.points(eastings, assignments["y"].to_numpy())
    assert all(shapely.covers(result.geometry.iloc[fold], points[folds == fold]).all()
               for fold in range(5))


def test_export_rejects_stale_fold_assignments():
    eastings = np.arange(10, dtype=float)
    folds, _ = easting_quantile_folds(eastings)
    assignments = pd.DataFrame({
        "point_id": [f"p{i}" for i in range(len(eastings))],
        "x": eastings,
        "y": np.ones(len(eastings)),
        "label": np.arange(len(eastings)) % 2,
        "easting_quantile_fold": (folds + 1) % 5,
    })
    study = gpd.GeoDataFrame(geometry=[box(0, 0, 10, 2)], crs="EPSG:2953")
    with pytest.raises(ValueError, match="differ from the easting-quantile rule"):
        build_fold_polygons(study, assignments)
