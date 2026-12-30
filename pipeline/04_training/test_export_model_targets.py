import json
import sys

import numpy as np
import pandas as pd
import pyogrio
import pytest
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin

import export_model_targets
from export_model_targets import model_zones


def test_model_layers_include_model_only_and_shared_cells_and_round_trip(tmp_path):
    classes = np.array([[1, 3, 2], [0, 3, 255]], dtype=np.uint8)
    transform = from_origin(0, 200, 100, 100)
    scores = np.full(classes.shape, 0.5)
    known = np.array([[50.0, 150.0], [250.0, 150.0]])
    path = tmp_path / "targets.gpkg"
    for flag, name in ((1, "rf"), (2, "xgb")):
        zones = model_zones(
            classes, flag, transform, "EPSG:2953", scores, scores,
            scores * 100, scores * 100, known, 10, 0.5,
        )
        assert zones.cell_count.sum() == 3
        assert zones.known_vms_count.sum() == 1
        zones.to_file(path, layer=name, driver="GPKG", index=False)
        actual = pyogrio.read_dataframe(path, layer=name)
        raster = rasterize(
            [(geom, 1) for geom in actual.geometry],
            out_shape=classes.shape, transform=transform, fill=0,
        )
        np.testing.assert_array_equal(raster.astype(bool), (classes == flag) | (classes == 3))
    assert set(pyogrio.list_layers(path)[:, 0]) == {"rf", "xgb"}


@pytest.mark.parametrize("scenario", ["1", "3"])
def test_scenario_export_round_trips_quantile_layers_and_preserves_existing_outputs(tmp_path, monkeypatch, scenario):
    root = tmp_path
    model_dir = root / "outputs" / "scenario1_scenario3_fixed_maps_core11"
    model_dir.mkdir(parents=True)
    (model_dir / "metadata.json").write_text(json.dumps({
        "description": "Exploratory full-data fixed-model maps for Scenarios 1 and 3",
        "features": [f"feature_{i}" for i in range(45)],
    }), encoding="utf-8")
    transform = from_origin(0, 400, 100, 100)
    profile = {
        "driver": "GTiff", "width": 4, "height": 4, "count": 1,
        "dtype": "float32", "crs": "EPSG:2953", "transform": transform, "nodata": -9999,
    }
    mask = root / "study.tif"
    with rasterio.open(mask, "w", **profile) as dst:
        dst.write(np.ones((4, 4), dtype=np.float32), 1)
    rf = np.array([[0, .1, .2, .3], [.4, .5, .6, .7], [.8, .9, .9, .9], [.9, .9, .9, 1]], dtype=np.float32)
    xgb = np.flip(rf, axis=1).copy()
    for model, scores in (("random_forest", rf), ("xgboost", xgb)):
        with rasterio.open(model_dir / f"scenario{scenario}_{model}.tif", "w", **profile) as dst:
            dst.write(scores, 1)
            dst.update_tags(scenario=f"scenario{scenario}", model=model)
    data_dir = root / "data"
    data_dir.mkdir()
    pd.DataFrame({"label": [1, 0], "x": [50., 250.], "y": [350., 150.]}).to_parquet(
        data_dir / "labelled_feature_matrix.parquet"
    )
    monkeypatch.setattr(export_model_targets, "ROOT", root)
    monkeypatch.setattr(export_model_targets, "DATASET_DIR", data_dir)
    monkeypatch.setattr(export_model_targets, "STUDY_MASK_100M", mask)
    monkeypatch.setattr(sys, "argv", ["export_model_targets.py", "--scenario", scenario])
    export_model_targets.main()
    out = model_dir / f"scenario{scenario}_targets"
    for filename, scores in (("RF_targets.gpkg", rf), ("XGBoost_targets.gpkg", xgb)):
        path = out / filename
        assert set(pyogrio.list_layers(path)[:, 0]) == {"top_10", "top_20", "top_30"}
        for percentage in (10, 20, 30):
            zones = pyogrio.read_dataframe(path, layer=f"top_{percentage}")
            cutoff = float(np.quantile(scores, 1 - percentage / 100))
            raster = rasterize(
                [(geom, 1) for geom in zones.geometry],
                out_shape=scores.shape, transform=transform, fill=0,
            )
            np.testing.assert_array_equal(raster.astype(bool), scores >= cutoff)
            np.testing.assert_allclose(zones.score_cutoff, cutoff)
    before = (out / "RF_targets.gpkg").read_bytes()
    with pytest.raises(FileExistsError, match="Move existing output files"):
        export_model_targets.main()
    assert (out / "RF_targets.gpkg").read_bytes() == before
