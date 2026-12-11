"""
build_study_mask.py — Builds the 100 m active-survey footprint masks for Option B
(>= 80% valid sanitized continuous features) and Option A complete-case overlap,
plus a 0-4 sensor-count raster for downstream target quality tagging.
"""

import sys
import logging
from pathlib import Path
import numpy as np
import rasterio

PIPELINE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PIPELINE_DIR))

from config import (
    MASTER_RASTER_PATH, VALID_MASK_PATH, SENSOR_COVERAGE_PATH,
    PROCESSED_DIR, CRS_TARGET, MIN_VALID_FEATURE_FRACTION
)
from mpm_features import (
    OPTION_B_FEATURES,
    reproject_rasters_to_grid,
    compute_sensor_coverage,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def main():
    log.info("=== Building 100 m BMC Active-Survey & Sensor Coverage Masks ===")
    with rasterio.open(MASTER_RASTER_PATH) as m:
        shape = (m.height, m.width)
        transform = m.transform
        profile = m.profile.copy()

    log.info(f"Master grid: {shape[0]} x {shape[1]} ({shape[0]*shape[1]:,} px) in {CRS_TARGET}")
    grid_df = reproject_rasters_to_grid(shape, transform, OPTION_B_FEATURES)
    cov = compute_sensor_coverage(grid_df)

    valid_opt_b = (cov["valid_feature_frac"].values >= MIN_VALID_FEATURE_FRACTION).reshape(shape).astype(np.uint8)
    valid_opt_a = (cov["valid_feature_frac"].values >= 1.0).reshape(shape).astype(np.uint8)
    n_sensors = cov["n_sensors_valid"].values.reshape(shape).astype(np.uint8)

    profile.update(count=1, dtype="uint8", nodata=255, compress="lzw", tiled=True, blockxsize=256, blockysize=256)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    with rasterio.open(VALID_MASK_PATH, "w", **profile) as dst:
        dst.write(valid_opt_b, 1)
    with rasterio.open(PROCESSED_DIR / "bmc_strict_mask_100m.tif", "w", **profile) as dst:
        dst.write(valid_opt_a, 1)
    with rasterio.open(SENSOR_COVERAGE_PATH, "w", **profile) as dst:
        dst.write(n_sensors, 1)

    log.info(f"Option B (>=80% valid): {int(valid_opt_b.sum()):,} px ({valid_opt_b.sum()*0.01:.1f} km2) -> {VALID_MASK_PATH.name}")
    log.info(f"Option A (100% valid) : {int(valid_opt_a.sum()):,} px ({valid_opt_a.sum()*0.01:.1f} km2) -> bmc_strict_mask_100m.tif")
    for s in range(5):
        cnt = int((n_sensors == s).sum())
        log.info(f"  {s} sensors valid: {cnt:,} px ({cnt*0.01:.1f} km2)")


if __name__ == "__main__":
    main()
