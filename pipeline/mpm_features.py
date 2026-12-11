"""
mpm_features.py — Shared continuous raster feature schema, border sanitization,
and sensor-coverage accounting for Option B (>=80% valid) and Option A baselines.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from rasterio.sample import sample_gen
from rasterio.warp import reproject, Resampling

from config import (
    CRS_TARGET,
    NODATA_VALUE,
    PROCESSED_DIR,
    REPROJECTED_DIR,
    MIN_VALID_FEATURE_FRACTION,
)

# 42 continuous raster features for Option B primary model
# (Excludes uint8-clipped mag_rmi_bmc_combined1; retains continuous FFT magnetic derivatives)
MAG_FEATURES = [
    "mag_rmi_fvd_bmc",
    "mag_rmi_thg_bmc",
    "mag_rmi_as_bmc",
    "mag_rmi_tdr_bmc",
]

GRAV_FEATURES = [
    "gra_ggr_hgm_bmc",
    "gra_ggr_tdr_bmc",
    "gra_ggr_fvd_bmc",
    "gra_ggr_as_bmc",
    "gra_ggr_uc500_bmc",
    "gra_ggr_res_bmc",
]

RAD_FEATURES = [
    "rad_k_bmc",
    "rad_th_bmc",
    "rad_u_bmc",
    "rad_k_th_bmc",
    "rad_u_th_bmc",
    "rad_th_k_bmc",
    "rad_u_k_bmc",
]

GEOCHEM_IDW_FEATURES = [
    "geochem_ag_ppm_idw",
    "geochem_as_ppm_idw",
    "geochem_ba_ppm_idw",
    "geochem_bi_ppm_idw",
    "geochem_cd_ppm_idw",
    "geochem_co_ppm_idw",
    "geochem_cu_ppm_idw",
    "geochem_fe_ppm_idw",
    "geochem_in_ppm_idw",
    "geochem_mn_ppm_idw",
    "geochem_mo_ppm_idw",
    "geochem_ni_ppm_idw",
    "geochem_pb_ppm_idw",
    "geochem_sb_ppm_idw",
    "geochem_sn_ppm_idw",
    "geochem_tl_ppm_idw",
    "geochem_zn_ppm_idw",
]

GEOCHEM_MV_FEATURES = [
    "geochem_pca_pc1_idw",
    "geochem_pca_pc2_idw",
    "geochem_pca_pc3_idw",
    "geochem_pca_pc4_idw",
    "geochem_fa_factor1_idw",
    "geochem_fa_factor2_idw",
    "geochem_fa_factor3_idw",
    "geochem_fa_factor4_idw",
]

OPTION_B_FEATURES = (
    MAG_FEATURES + GRAV_FEATURES + RAD_FEATURES + GEOCHEM_IDW_FEATURES + GEOCHEM_MV_FEATURES
)  # 42 features

# Bands where <= 0 represents uint8 survey-border padding rather than physical zero
ZERO_BORDER_COLS = {
    "gra_ggr_hgm_bmc",
    "rad_k_bmc",
    "rad_th_bmc",
    "rad_u_bmc",
    "rad_k_th_bmc",
    "rad_u_th_bmc",
    "rad_th_k_bmc",
    "rad_u_k_bmc",
}

RAD_RATIO_COLS = {"rad_k_th_bmc", "rad_u_th_bmc", "rad_th_k_bmc", "rad_u_k_bmc"}

# Option A-ZeroPadFree baseline: 34 continuous features with 0% zero-padding or ratio blowups
OPTION_A_ZEROPADFREE_FEATURES = [f for f in OPTION_B_FEATURES if f not in ZERO_BORDER_COLS]


def resolve_raster_path(feature_name: str, raster_dir: Path = REPROJECTED_DIR) -> Path:
    """Resolve feature name to its EPSG:2953 GeoTIFF across processed raster folders."""
    search_dirs = [
        raster_dir,
        PROCESSED_DIR / "mag_derivatives" / "mag_rmi_bmc_combined1",
        PROCESSED_DIR / "grav_derivatives" / "gra_ggr_bmc_combined",
        PROCESSED_DIR / "rad_derivatives" / "rad_bmc_combined",
    ]
    for d in search_dirs:
        for candidate in (d / f"{feature_name}_epsg2953.tif", d / f"{feature_name}.tif"):
            if candidate.exists():
                return candidate
    raise FileNotFoundError(f"Raster not found for '{feature_name}' in {search_dirs}")


def sanitize_raster_features(df: pd.DataFrame) -> pd.DataFrame:
    """Mask uint8 border zeros and radiometric ratio division-by-zero blowups as NaN."""
    out = df.copy()
    for col in ZERO_BORDER_COLS:
        if col in out.columns:
            out.loc[out[col] <= 0, col] = np.nan
    for col in RAD_RATIO_COLS:
        if col in out.columns:
            out.loc[out[col] > 1e4, col] = np.nan
    return out


def compute_sensor_coverage(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-row/pixel sensor availability and valid feature fraction."""
    cov = pd.DataFrame(index=df.index)
    cov["has_mag"] = df[[c for c in MAG_FEATURES if c in df.columns]].notna().all(axis=1)
    cov["has_grav"] = df[[c for c in GRAV_FEATURES if c in df.columns]].notna().any(axis=1)
    cov["has_rad"] = df[[c for c in RAD_FEATURES if c in df.columns]].notna().any(axis=1)
    cov["has_geochem"] = df[[c for c in GEOCHEM_IDW_FEATURES if c in df.columns]].notna().all(axis=1)
    cov["n_sensors_valid"] = (
        cov["has_mag"].astype(np.int8)
        + cov["has_grav"].astype(np.int8)
        + cov["has_rad"].astype(np.int8)
        + cov["has_geochem"].astype(np.int8)
    )
    cols = [c for c in OPTION_B_FEATURES if c in df.columns]
    cov["valid_feature_frac"] = df[cols].notna().mean(axis=1).astype(np.float32)
    return cov


def compute_valid_footprint_mask(
    df: pd.DataFrame,
    feature_cols: list[str] = OPTION_B_FEATURES,
    min_valid_fraction: float = MIN_VALID_FEATURE_FRACTION,
) -> np.ndarray:
    """Boolean mask of rows meeting Option B >=80% valid sanitized feature threshold."""
    cols = [c for c in feature_cols if c in df.columns]
    return (df[cols].notna().mean(axis=1).values) >= min_valid_fraction


def sample_rasters_at_points(
    coords: list[tuple[float, float]],
    feature_cols: list[str] = OPTION_B_FEATURES,
) -> pd.DataFrame:
    """Sample and sanitize continuous raster features at point (x, y) coordinates."""
    data = {}
    for col in feature_cols:
        rpath = resolve_raster_path(col)
        with rasterio.open(rpath) as src:
            nd = src.nodata if src.nodata is not None else NODATA_VALUE
            raw = np.array([v[0] for v in sample_gen(src, coords)], dtype=np.float32)
            raw[(~np.isfinite(raw)) | (raw == nd) | (raw <= -9990)] = np.nan
            data[col] = raw
    return sanitize_raster_features(pd.DataFrame(data))


def reproject_rasters_to_grid(
    shape: tuple[int, int],
    transform,
    feature_cols: list[str] = OPTION_B_FEATURES,
) -> pd.DataFrame:
    """Resample and sanitize all continuous raster features onto the 100 m master grid."""
    height, width = shape
    data = {}
    for col in feature_cols:
        rpath = resolve_raster_path(col)
        dest = np.full((height, width), np.nan, dtype=np.float32)
        with rasterio.open(rpath) as src:
            src_nd = src.nodata if src.nodata is not None else NODATA_VALUE
            reproject(
                source=rasterio.band(src, 1),
                destination=dest,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=transform,
                dst_crs=CRS_TARGET,
                resampling=Resampling.bilinear,
                src_nodata=src_nd,
                dst_nodata=np.nan,
            )
        flat = dest.ravel()
        flat[(~np.isfinite(flat)) | (flat <= -9990)] = np.nan
        data[col] = flat
    return sanitize_raster_features(pd.DataFrame(data))
