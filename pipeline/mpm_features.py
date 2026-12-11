"""
mpm_features.py — Shared continuous raster feature schema and sanitization
for the Bathurst Mining Camp (BMC) VMS Mineral Prospectivity Mapping workflow.

Ensures 100% feature parity between training point extraction, full-extent
100 m raster prediction, and SHAP explainability, while masking uint8 border
zeros and radiometric ratio division-by-zero blowups consistently as NaN.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from rasterio.sample import sample_gen
from rasterio.warp import reproject, Resampling

from config import CRS_TARGET, NODATA_VALUE, PROCESSED_DIR

REPROJECTED_DIR = PROCESSED_DIR / "rasters_reprojected"

# 43 continuous geophysical, geochemical IDW, and multivariate (CLR PCA/FA) bands
CONTINUOUS_RASTER_FEATURES = [
    # Magnetics (5)
    "mag_rmi_bmc_combined1",
    "mag_rmi_fvd_bmc",
    "mag_rmi_thg_bmc",
    "mag_rmi_as_bmc",
    "mag_rmi_tdr_bmc",
    # Gravity (6)
    "gra_ggr_hgm_bmc",
    "gra_ggr_tdr_bmc",
    "gra_ggr_fvd_bmc",
    "gra_ggr_as_bmc",
    "gra_ggr_uc500_bmc",
    "gra_ggr_res_bmc",
    # Radiometrics (7)
    "rad_k_bmc",
    "rad_th_bmc",
    "rad_u_bmc",
    "rad_k_th_bmc",
    "rad_u_th_bmc",
    "rad_th_k_bmc",
    "rad_u_k_bmc",
    # Till Geochemistry IDW surfaces (17)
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
    # CLR-transformed PCA & Factor Analysis surfaces (8)
    "geochem_pca_pc1_idw",
    "geochem_pca_pc2_idw",
    "geochem_pca_pc3_idw",
    "geochem_pca_pc4_idw",
    "geochem_fa_factor1_idw",
    "geochem_fa_factor2_idw",
    "geochem_fa_factor3_idw",
    "geochem_fa_factor4_idw",
]

# Columns where 0 represents uint8 survey-border padding rather than true zero
ZERO_BORDER_COLS = [
    "mag_rmi_bmc_combined1",
    "gra_ggr_hgm_bmc",
    "rad_k_bmc",
    "rad_th_bmc",
    "rad_u_bmc",
    "rad_k_th_bmc",
    "rad_u_th_bmc",
    "rad_th_k_bmc",
    "rad_u_k_bmc",
]

RAD_RATIO_COLS = ["rad_k_th_bmc", "rad_u_th_bmc", "rad_th_k_bmc", "rad_u_k_bmc"]
MIN_VALID_FRACTION = 0.80


def resolve_raster_path(feature_name: str, raster_dir: Path = REPROJECTED_DIR) -> Path:
    """Resolve feature name to its exact EPSG:2953 GeoTIFF in rasters_reprojected/."""
    for candidate in (
        raster_dir / f"{feature_name}_epsg2953.tif",
        raster_dir / f"{feature_name}.tif",
    ):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Raster not found for feature '{feature_name}' in {raster_dir}")


def sanitize_raster_features(df: pd.DataFrame) -> pd.DataFrame:
    """Mask uint8 survey-border zeros and radiometric ratio division-by-zero blowups."""
    out = df.copy()
    for col in ZERO_BORDER_COLS:
        if col in out.columns:
            out.loc[out[col] <= 0, col] = np.nan
    for col in RAD_RATIO_COLS:
        if col in out.columns:
            out.loc[out[col] > 1e4, col] = np.nan
    return out


def compute_valid_footprint_mask(
    df: pd.DataFrame,
    feature_cols: list[str] = CONTINUOUS_RASTER_FEATURES,
    min_valid_fraction: float = MIN_VALID_FRACTION,
) -> np.ndarray:
    """Return boolean mask of rows inside the active multi-sensor survey footprint."""
    cols = [c for c in feature_cols if c in df.columns]
    valid_frac = df[cols].notna().mean(axis=1).values
    return valid_frac >= min_valid_fraction


def sample_continuous_rasters_at_points(
    coords: list[tuple[float, float]],
    feature_cols: list[str] = CONTINUOUS_RASTER_FEATURES,
    raster_dir: Path = REPROJECTED_DIR,
) -> pd.DataFrame:
    """Sample and sanitize all continuous raster features at point (x, y) coordinates."""
    data = {}
    for col in feature_cols:
        rpath = resolve_raster_path(col, raster_dir)
        with rasterio.open(rpath) as src:
            nd = src.nodata if src.nodata is not None else NODATA_VALUE
            raw = np.array([v[0] for v in sample_gen(src, coords)], dtype=np.float32)
            raw[(~np.isfinite(raw)) | (raw == nd) | (raw <= -9990)] = np.nan
            data[col] = raw
    return sanitize_raster_features(pd.DataFrame(data))


def reproject_continuous_rasters_to_grid(
    shape: tuple[int, int],
    transform,
    feature_cols: list[str] = CONTINUOUS_RASTER_FEATURES,
    raster_dir: Path = REPROJECTED_DIR,
) -> pd.DataFrame:
    """Resample and sanitize all continuous raster features onto a target 2D grid."""
    height, width = shape
    data = {}
    for col in feature_cols:
        rpath = resolve_raster_path(col, raster_dir)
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
