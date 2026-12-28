import numpy as np
import rasterio
from rasterio.transform import from_origin

from calculate_gravity_derivatives import calculate


def test_gravity_outputs_exclude_duplicate_and_preserve_derivatives(tmp_path):
    inputs = tmp_path / "inputs"
    outputs = tmp_path / "outputs"
    inputs.mkdir()
    profile = {
        "driver": "GTiff",
        "height": 1,
        "width": 2,
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:2953",
        "transform": from_origin(0, 100, 100, 100),
        "nodata": -9999.0,
    }
    for name, value in (("rtz", 1), ("txz", 3), ("tyz", 4), ("tzz", 12)):
        with rasterio.open(inputs / f"gra_{name}_bmc.tif", "w", **profile) as dst:
            dst.write(np.array([[value, -9999]], dtype=np.float32), 1)

    calculate(inputs, outputs)

    expected = {
        "gra_rtz_bmc_thg.tif": 5.0,
        "gra_rtz_bmc_tdr_radians.tif": np.arctan2(12, 5),
        "gra_rtz_bmc_analytical_signal.tif": 13.0,
    }
    assert {path.name for path in outputs.iterdir()} == set(expected)
    for name, value in expected.items():
        with rasterio.open(outputs / name) as src:
            data = src.read(1, masked=True)
            assert np.isclose(data[0, 0], value)
            assert data.mask[0, 1]
