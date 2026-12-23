from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rasterio


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "data" / "processed" / "aligned_100m"
DEFAULT_OUTPUT = ROOT / "outputs" / "geophysics_derivatives"


def read_raster(path: Path) -> tuple[np.ndarray, dict, np.ndarray]:
    with rasterio.open(path) as src:
        data = src.read(1).astype(np.float64)
        profile = src.profile.copy()
        valid = np.isfinite(data)
        if src.nodata is not None:
            valid &= data != src.nodata
        valid &= data != 0
    return data, profile, valid


def calculate(input_dir: Path, output_dir: Path) -> None:
    rtz, rtz_profile, rtz_valid = read_raster(input_dir / "gra_rtz_bmc.tif")
    txz, txz_profile, txz_valid = read_raster(input_dir / "gra_txz_bmc.tif")
    tyz, tyz_profile, tyz_valid = read_raster(input_dir / "gra_tyz_bmc.tif")
    tzz, tzz_profile, tzz_valid = read_raster(input_dir / "gra_tzz_bmc.tif")

    profiles = (rtz_profile, txz_profile, tyz_profile, tzz_profile)
    if any(profile["crs"] != rtz_profile["crs"] for profile in profiles):
        raise ValueError("Gravity rasters have different CRS values")
    if any(
        (profile["width"], profile["height"])
        != (rtz_profile["width"], rtz_profile["height"])
        for profile in profiles
    ):
        raise ValueError("Gravity rasters have different grids")

    # gra_txz and gra_tyz are supplied derivatives of gra_rtz.
    valid = rtz_valid & txz_valid & tyz_valid & tzz_valid
    thg = np.sqrt(txz**2 + tyz**2)
    tdr = np.arctan2(tzz, thg)
    analytical_signal = np.sqrt(txz**2 + tyz**2 + tzz**2)

    rtz_profile.update(
        driver="GTiff",
        dtype="float32",
        count=1,
        nodata=-9999.0,
        compress="deflate",
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, values in (
        ("gra_rtz_bmc_fvd.tif", tzz),
        ("gra_rtz_bmc_thg.tif", thg),
        ("gra_rtz_bmc_tdr_radians.tif", tdr),
        ("gra_rtz_bmc_analytical_signal.tif", analytical_signal),
    ):
        output = np.where(valid, values, -9999.0).astype(np.float32)
        with rasterio.open(output_dir / name, "w", **rtz_profile) as dst:
            dst.write(output, 1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate gravity acceleration THG, TDR and analytical signal."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    calculate(args.input_dir.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    main()
