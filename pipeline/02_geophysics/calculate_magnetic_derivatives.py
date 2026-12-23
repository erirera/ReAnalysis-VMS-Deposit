from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rasterio
from scipy.ndimage import distance_transform_edt


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "data" / "processed" / "aligned_100m" / "mag_rmi_bmc.tif"
DEFAULT_OUTPUT = ROOT / "outputs" / "geophysics_derivatives"


def nearest_fill_to_valid(
    data: np.ndarray, valid: np.ndarray
) -> np.ndarray:
    if valid.all():
        return data.copy()
    if not valid.any():
        raise ValueError("Raster contains no usable pixels")

    # EDT cells marked True are filled from the nearest False (valid) cell.
    _, indices = distance_transform_edt(~valid, return_distances=True, return_indices=True)
    return data[tuple(indices)]


def calculate(input_path: Path, output_dir: Path) -> None:
    with rasterio.open(input_path) as src:
        data = src.read(1).astype(np.float64)
        profile = src.profile.copy()
        crs = src.crs

        valid = np.isfinite(data)
        if src.nodata is not None:
            valid &= data != src.nodata
        valid &= data != 0

    if not valid.any():
        raise ValueError("Raster contains no usable pixels")

    filled = data.copy()
    filled[~valid] = 0
    filled = nearest_fill_to_valid(filled, valid)
    filled -= np.mean(filled)

    transform = profile["transform"]
    dx = abs(float(transform.a))
    dy = abs(float(transform.e))
    if dx == 0 or dy == 0:
        raise ValueError("Raster has an invalid pixel transform")

    ny, nx = filled.shape
    kx = 2 * np.pi * np.fft.fftfreq(nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(ny, d=dy)
    ky2d, kx2d = np.meshgrid(ky, kx, indexing="ij")
    radial_k = np.sqrt(kx2d**2 + ky2d**2)

    spectrum = np.fft.fft2(filled)
    dx_field = np.fft.ifft2(1j * kx2d * spectrum).real
    dy_field = np.fft.ifft2(1j * ky2d * spectrum).real
    fvd = np.fft.ifft2(radial_k * spectrum).real
    thg = np.sqrt(dx_field**2 + dy_field**2)
    tdr = np.arctan2(fvd, thg)
    analytical_signal = np.sqrt(dx_field**2 + dy_field**2 + fvd**2)

    if crs is None:
        raise ValueError("Input raster has no CRS")

    output_dir.mkdir(parents=True, exist_ok=True)
    profile.update(
        driver="GTiff",
        dtype="float32",
        count=1,
        nodata=-9999.0,
        compress="deflate",
    )
    for name, values in (
        ("mag_fvd.tif", fvd),
        ("mag_thg.tif", thg),
        ("mag_tdr_radians.tif", tdr),
        ("mag_analytical_signal.tif", analytical_signal),
    ):
        output = np.where(valid, values, -9999.0).astype(np.float32)
        with rasterio.open(output_dir / name, "w", **profile) as dst:
            dst.write(output, 1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate FVD, THG, TDR and analytical signal for a magnetic raster."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    ns = parser.parse_args()
    calculate(ns.input.resolve(), ns.output_dir.resolve())


if __name__ == "__main__":
    main()
