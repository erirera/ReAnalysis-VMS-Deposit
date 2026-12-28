import numpy as np
import pyogrio
from rasterio.features import rasterize
from rasterio.transform import from_origin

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
