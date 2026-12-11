"""
predict_prospectivity.py — Generates 100 m full-extent prospectivity rasters
(Random Forest, XGBoost, RF+XGB Consensus), RF tree-std uncertainty, and
per-pixel sensor-coverage rasters over the Option B (>=80% valid) BMC mask.
"""

import sys
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import rasterio

PIPELINE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PIPELINE_DIR))

from config import (
    MASTER_RASTER_PATH, MODELS_DIR, OUTPUTS_DIR,
    CRS_TARGET, NODATA_VALUE, MIN_VALID_FEATURE_FRACTION
)
from mpm_features import (
    OPTION_B_FEATURES,
    reproject_rasters_to_grid,
    compute_sensor_coverage,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def write_raster(path: Path, arr: np.ndarray, profile: dict, dtype: str = "float32", nodata=NODATA_VALUE):
    p = profile.copy()
    p.update(count=1, dtype=dtype, nodata=nodata, compress="lzw", tiled=True, blockxsize=256, blockysize=256)
    with rasterio.open(path, "w", **p) as dst:
        out = np.where(np.isfinite(arr), arr, nodata).astype(dtype) if dtype == "float32" else arr.astype(dtype)
        dst.write(out, 1)


def main():
    log.info("=== Stage 4a: Full-Extent 100 m Prospectivity & Uncertainty Mapping ===")
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    with rasterio.open(MASTER_RASTER_PATH) as m:
        shape = (m.height, m.width)
        transform = m.transform
        profile = m.profile.copy()

    grid_df = reproject_rasters_to_grid(shape, transform, OPTION_B_FEATURES)
    cov_df = compute_sensor_coverage(grid_df)
    valid_mask = (cov_df["valid_feature_frac"].values >= MIN_VALID_FEATURE_FRACTION)
    log.info(f"Valid Option B (>=80%) cells: {int(valid_mask.sum()):,} / {len(valid_mask):,} ({valid_mask.sum()*0.01:.1f} km2)")

    X_valid = grid_df.loc[valid_mask, OPTION_B_FEATURES].values.astype(np.float32)

    rf_pipe = joblib.load(MODELS_DIR / "rf_best_model.joblib")
    xgb_pipe = joblib.load(MODELS_DIR / "xgb_best_model.joblib")

    BATCH = 50_000
    n_val = len(X_valid)
    rf_probs = np.empty(n_val, dtype=np.float32)
    xgb_probs = np.empty(n_val, dtype=np.float32)
    rf_std = np.empty(n_val, dtype=np.float32)

    rf_imp = rf_pipe.named_steps["imputer"]
    rf_clf = rf_pipe.named_steps["clf"]

    for i in range(0, n_val, BATCH):
        sl = slice(i, i + BATCH)
        rf_probs[sl] = rf_pipe.predict_proba(X_valid[sl])[:, 1]
        xgb_probs[sl] = xgb_pipe.predict_proba(X_valid[sl])[:, 1]

        X_imp = rf_imp.transform(X_valid[sl])
        tree_probs = np.column_stack([t.predict_proba(X_imp)[:, 1] for t in rf_clf.estimators_])
        rf_std[sl] = tree_probs.std(axis=1)

    for fname, vals in [
        ("rf_prospectivity_map.tif", rf_probs),
        ("xgb_prospectivity_map.tif", xgb_probs),
        ("consensus_prospectivity_map.tif", 0.5 * (rf_probs + xgb_probs)),
        ("rf_uncertainty_map.tif", rf_std),
    ]:
        full = np.full(len(valid_mask), np.nan, dtype=np.float32)
        full[valid_mask] = vals
        write_raster(OUTPUTS_DIR / fname, full.reshape(shape), profile, dtype="float32", nodata=NODATA_VALUE)
        log.info(f"Saved -> {fname} | range=[{np.nanmin(vals):.3f}, {np.nanmax(vals):.3f}], med={np.nanmedian(vals):.3f}")

    # Save sensor coverage layers inside Option B mask
    n_sens = np.full(len(valid_mask), 255, dtype=np.uint8)
    n_sens[valid_mask] = cov_df.loc[valid_mask, "n_sensors_valid"].values.astype(np.uint8)
    write_raster(OUTPUTS_DIR / "sensor_coverage_count.tif", n_sens.reshape(shape), profile, dtype="uint8", nodata=255)

    vfrac = np.full(len(valid_mask), np.nan, dtype=np.float32)
    vfrac[valid_mask] = cov_df.loc[valid_mask, "valid_feature_frac"].values
    write_raster(OUTPUTS_DIR / "valid_feature_frac.tif", vfrac.reshape(shape), profile, dtype="float32", nodata=NODATA_VALUE)

    # Individual binary sensor masks (uint8)
    for col in ["has_mag", "has_grav", "has_rad", "has_geochem"]:
        arr = np.full(len(valid_mask), 255, dtype=np.uint8)
        arr[valid_mask] = cov_df.loc[valid_mask, col].astype(np.uint8).values
        write_raster(OUTPUTS_DIR / f"mask_{col}.tif", arr.reshape(shape), profile, dtype="uint8", nodata=255)


if __name__ == "__main__":
    main()
