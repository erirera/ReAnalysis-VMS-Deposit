"""
align_and_sanitize_rasters.py
-----------------------------
Aligns all 11 raw float32 geophysical rasters in data/raw/rasters/ to the exact
100 m study_boundary.gpkg grid (640 rows x 786 cols, EPSG:2953, bounds
[2483775.0, 7563912.5, 2562375.0, 7627912.5]).

Key sanitization rules:
  - Preserves negative and zero values in background-subtracted radiometrics
    (no <= 0 masking).
  - Winsorizes division-by-zero ratio spikes on rad_thk_bmc, rad_uk_bmc, and
    rad_uth_bmc at [p0.5, p99.5] within the study boundary.
  - Masks all pixels outside study_boundary.gpkg to nodata = -9999.0.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from rasterio.warp import reproject, Resampling

ROOT = Path(__file__).resolve().parents[2]
RAW_RASTERS_DIR = ROOT / "data" / "raw" / "rasters"
STUDY_BOUNDARY_PATH = ROOT / "data" / "raw" / "geonb" / "study_boundary.gpkg"
OUT_DIR = ROOT / "data" / "processed" / "aligned_100m"

TARGET_CRS = "EPSG:2953"
TARGET_WIDTH = 786
TARGET_HEIGHT = 640
TARGET_BOUNDS = (2483775.0, 7563912.5, 2562375.0, 7627912.5)
NODATA_VALUE = -9999.0

WINSORIZE_RATIO_STEMS = {"rad_thk_bmc", "rad_uk_bmc", "rad_uth_bmc"}


def build_study_mask(boundary_path: Path, transform) -> np.ndarray:
    sb = gpd.read_file(boundary_path)
    if str(sb.crs) != TARGET_CRS:
        sb = sb.to_crs(TARGET_CRS)
    mask = rasterize(
        [(g, 1) for g in sb.geometry],
        out_shape=(TARGET_HEIGHT, TARGET_WIDTH),
        transform=transform,
        fill=0,
        dtype="uint8",
        all_touched=False,
    )
    return mask == 1


def align_all(
    raw_dir: Path = RAW_RASTERS_DIR,
    boundary_path: Path = STUDY_BOUNDARY_PATH,
    out_dir: Path = OUT_DIR,
    winsor_low_pct: float = 0.5,
    winsor_high_pct: float = 99.5,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    dst_transform = from_bounds(*TARGET_BOUNDS, TARGET_WIDTH, TARGET_HEIGHT)
    study_mask = build_study_mask(boundary_path, dst_transform)

    # Save canonical 100 m study mask alongside aligned rasters
    mask_profile = {
        "driver": "GTiff",
        "height": TARGET_HEIGHT,
        "width": TARGET_WIDTH,
        "count": 1,
        "dtype": "uint8",
        "crs": TARGET_CRS,
        "transform": dst_transform,
        "nodata": 255,
        "compress": "deflate",
    }
    with rasterio.open(out_dir.parent / "study_mask_100m.tif", "w", **mask_profile) as dst:
        dst.write(study_mask.astype(np.uint8), 1)

    tiffs = sorted(raw_dir.glob("*.tiff"))
    if not tiffs:
        raise FileNotFoundError(f"No .tiff files found in {raw_dir}")

    print(f"Aligning {len(tiffs)} raw rasters -> {out_dir} (shape={TARGET_HEIGHT}x{TARGET_WIDTH}, study_px={int(study_mask.sum()):,})")
    for src_path in tiffs:
        dst_arr = np.full((TARGET_HEIGHT, TARGET_WIDTH), np.nan, dtype=np.float32)
        with rasterio.open(src_path) as src:
            src_nd = src.nodata
            reproject(
                source=rasterio.band(src, 1),
                destination=dst_arr,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs=TARGET_CRS,
                resampling=Resampling.bilinear,
                src_nodata=src_nd,
                dst_nodata=np.nan,
            )

        dst_arr[~study_mask] = np.nan
        valid = np.isfinite(dst_arr)

        note = ""
        if src_path.stem in WINSORIZE_RATIO_STEMS and valid.any():
            lo, hi = np.percentile(dst_arr[valid], [winsor_low_pct, winsor_high_pct])
            n_clipped = int(((dst_arr[valid] < lo) | (dst_arr[valid] > hi)).sum())
            dst_arr[valid] = np.clip(dst_arr[valid], lo, hi)
            note = f" | winsorized [{lo:.3g}, {hi:.3g}] ({n_clipped:,} px)"

        out_profile = {
            "driver": "GTiff",
            "height": TARGET_HEIGHT,
            "width": TARGET_WIDTH,
            "count": 1,
            "dtype": "float32",
            "crs": TARGET_CRS,
            "transform": dst_transform,
            "nodata": NODATA_VALUE,
            "compress": "deflate",
        }
        out_path = out_dir / f"{src_path.stem}.tif"
        out_vals = np.where(valid, dst_arr, NODATA_VALUE).astype(np.float32)
        with rasterio.open(out_path, "w", **out_profile) as dst:
            dst.write(out_vals, 1)

        vmin = float(dst_arr[valid].min()) if valid.any() else np.nan
        vmax = float(dst_arr[valid].max()) if valid.any() else np.nan
        print(f"  {out_path.name:20s}: valid={int(valid.sum()):6,}/{study_mask.sum():,} ({100*valid.sum()/study_mask.sum():5.1f}% of study) range=[{vmin:.3g}, {vmax:.3g}]{note}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Align raw geophysical .tiff files to 100 m study_boundary grid.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_RASTERS_DIR)
    parser.add_argument("--boundary", type=Path, default=STUDY_BOUNDARY_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    align_all(args.raw_dir.resolve(), args.boundary.resolve(), args.out_dir.resolve())


if __name__ == "__main__":
    main()
