"""
build_dataset.py
----------------
Assembles the leak-free, raster-aligned training dataset from:
  - 45 known VMS deposits (vms_deposit_label.gpkg)
  - 83 clean GeoNB drillholes with unique rept_no (no_VMS_labels.gpkg)
  - 51 continuous/binary 100 m predictor rasters across geophysics, geology,
    structure, and compositional till geochemistry.

Preserves NaNs (no pre-CV imputation) and raw class counts (no pre-CV SMOTE),
and assigns 5-fold balanced geographic CV blocks with 5 km buffer diagnostics.
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.sample import sample_gen

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))
sys.path.insert(0, str(PIPELINE_DIR / "02_geology"))

from config import (
    ALIGNED_100M_DIR,
    DERIVATIVES_DIR,
    GEOLOGY_FEATURES_DIR,
    GEOCHEM_FEATURES_DIR,
    VMS_LABELS_GPKG, VMS_LABELS_LAYER,
    NO_VMS_LABELS_GPKG, NO_VMS_LABELS_LAYER,
    GEOLOGIC_MAP_GPKG, GEOLOGIC_MAP_LAYER,
    DATASET_DIR,
    TARGET_CRS, N_OUTER_FOLDS, SPATIAL_CV_BUFFER_M, RANDOM_STATE,
)
from spatial_cv import (
    assign_cluster_grouped_spatial_folds,
    compute_morans_i_lags,
    spatial_fold_diagnostics,
)
from build_geology_features import assign_geologic_unit

# 51 canonical predictor rasters (excludes duplicate gra_rtz_bmc_fvd,
# integer-coded geol_unit_id, and QC raster geochem_nearest_sample_m)
FEATURE_RASTERS: list[tuple[str, Path]] = [
    # Gravity (7)
    ("gra_rtz_bmc", ALIGNED_100M_DIR / "gra_rtz_bmc.tif"),
    ("gra_txz_bmc", ALIGNED_100M_DIR / "gra_txz_bmc.tif"),
    ("gra_tyz_bmc", ALIGNED_100M_DIR / "gra_tyz_bmc.tif"),
    ("gra_tzz_bmc", ALIGNED_100M_DIR / "gra_tzz_bmc.tif"),
    ("gra_rtz_bmc_thg", DERIVATIVES_DIR / "gra_rtz_bmc_thg.tif"),
    ("gra_rtz_bmc_tdr_radians", DERIVATIVES_DIR / "gra_rtz_bmc_tdr_radians.tif"),
    ("gra_rtz_bmc_analytical_signal", DERIVATIVES_DIR / "gra_rtz_bmc_analytical_signal.tif"),
    # Magnetics (5)
    ("mag_rmi_bmc", ALIGNED_100M_DIR / "mag_rmi_bmc.tif"),
    ("mag_fvd", DERIVATIVES_DIR / "mag_fvd.tif"),
    ("mag_thg", DERIVATIVES_DIR / "mag_thg.tif"),
    ("mag_tdr_radians", DERIVATIVES_DIR / "mag_tdr_radians.tif"),
    ("mag_analytical_signal", DERIVATIVES_DIR / "mag_analytical_signal.tif"),
    # Radiometrics (6)
    ("rad_k_bmc", ALIGNED_100M_DIR / "rad_k_bmc.tif"),
    ("rad_th_bmc", ALIGNED_100M_DIR / "rad_th_bmc.tif"),
    ("rad_u_bmc", ALIGNED_100M_DIR / "rad_u_bmc.tif"),
    ("rad_thk_bmc", ALIGNED_100M_DIR / "rad_thk_bmc.tif"),
    ("rad_uk_bmc", ALIGNED_100M_DIR / "rad_uk_bmc.tif"),
    ("rad_uth_bmc", ALIGNED_100M_DIR / "rad_uth_bmc.tif"),
    # Bedrock Geology & Structure (8)
    ("geol_is_tetagouche", GEOLOGY_FEATURES_DIR / "geol_is_tetagouche.tif"),
    ("geol_is_california_lake", GEOLOGY_FEATURES_DIR / "geol_is_california_lake.tif"),
    ("geol_is_vms_host_group", GEOLOGY_FEATURES_DIR / "geol_is_vms_host_group.tif"),
    ("geol_is_cover_or_intrusive", GEOLOGY_FEATURES_DIR / "geol_is_cover_or_intrusive.tif"),
    ("dist_faults_m", GEOLOGY_FEATURES_DIR / "dist_faults_m.tif"),
    ("fault_density_2km", GEOLOGY_FEATURES_DIR / "fault_density_2km.tif"),
    ("dist_contacts_m", GEOLOGY_FEATURES_DIR / "dist_contacts_m.tif"),
    ("dist_vms_host_contact_m", GEOLOGY_FEATURES_DIR / "dist_vms_host_contact_m.tif"),
    # Till Geochemistry Core-11 log10-IDW (11)
    ("geochem_ag_ppm_log10_idw", GEOCHEM_FEATURES_DIR / "geochem_ag_ppm_log10_idw.tif"),
    ("geochem_as_ppm_log10_idw", GEOCHEM_FEATURES_DIR / "geochem_as_ppm_log10_idw.tif"),
    ("geochem_ba_ppm_log10_idw", GEOCHEM_FEATURES_DIR / "geochem_ba_ppm_log10_idw.tif"),
    ("geochem_co_ppm_log10_idw", GEOCHEM_FEATURES_DIR / "geochem_co_ppm_log10_idw.tif"),
    ("geochem_cu_ppm_log10_idw", GEOCHEM_FEATURES_DIR / "geochem_cu_ppm_log10_idw.tif"),
    ("geochem_fe_ppm_log10_idw", GEOCHEM_FEATURES_DIR / "geochem_fe_ppm_log10_idw.tif"),
    ("geochem_mo_ppm_log10_idw", GEOCHEM_FEATURES_DIR / "geochem_mo_ppm_log10_idw.tif"),
    ("geochem_ni_ppm_log10_idw", GEOCHEM_FEATURES_DIR / "geochem_ni_ppm_log10_idw.tif"),
    ("geochem_pb_ppm_log10_idw", GEOCHEM_FEATURES_DIR / "geochem_pb_ppm_log10_idw.tif"),
    ("geochem_sb_ppm_log10_idw", GEOCHEM_FEATURES_DIR / "geochem_sb_ppm_log10_idw.tif"),
    ("geochem_zn_ppm_log10_idw", GEOCHEM_FEATURES_DIR / "geochem_zn_ppm_log10_idw.tif"),
    # Till Geochemistry Sparse-6 bounded log10-IDW (6)
    ("geochem_bi_ppm_log10_idw", GEOCHEM_FEATURES_DIR / "geochem_bi_ppm_log10_idw.tif"),
    ("geochem_cd_ppm_log10_idw", GEOCHEM_FEATURES_DIR / "geochem_cd_ppm_log10_idw.tif"),
    ("geochem_in_ppm_log10_idw", GEOCHEM_FEATURES_DIR / "geochem_in_ppm_log10_idw.tif"),
    ("geochem_mn_ppm_log10_idw", GEOCHEM_FEATURES_DIR / "geochem_mn_ppm_log10_idw.tif"),
    ("geochem_sn_ppm_log10_idw", GEOCHEM_FEATURES_DIR / "geochem_sn_ppm_log10_idw.tif"),
    ("geochem_tl_ppm_log10_idw", GEOCHEM_FEATURES_DIR / "geochem_tl_ppm_log10_idw.tif"),
    # Till Geochemistry Core-11 CLR-PCA & CLR-FA (8)
    ("geochem_pca_pc1", GEOCHEM_FEATURES_DIR / "geochem_pca_pc1.tif"),
    ("geochem_pca_pc2", GEOCHEM_FEATURES_DIR / "geochem_pca_pc2.tif"),
    ("geochem_pca_pc3", GEOCHEM_FEATURES_DIR / "geochem_pca_pc3.tif"),
    ("geochem_pca_pc4", GEOCHEM_FEATURES_DIR / "geochem_pca_pc4.tif"),
    ("geochem_fa_factor1", GEOCHEM_FEATURES_DIR / "geochem_fa_factor1.tif"),
    ("geochem_fa_factor2", GEOCHEM_FEATURES_DIR / "geochem_fa_factor2.tif"),
    ("geochem_fa_factor3", GEOCHEM_FEATURES_DIR / "geochem_fa_factor3.tif"),
    ("geochem_fa_factor4", GEOCHEM_FEATURES_DIR / "geochem_fa_factor4.tif"),
]


def sample_rasters(coords: list[tuple[float, float]], specs: list[tuple[str, Path]]) -> pd.DataFrame:
    data = {}
    for col, path in specs:
        if not path.exists():
            raise FileNotFoundError(f"Missing feature raster: {path}")
        with rasterio.open(path) as src:
            nd = src.nodata
            vals = np.array([v[0] for v in sample_gen(src, coords)], dtype=np.float32)
            bad = ~np.isfinite(vals)
            if nd is not None and not np.isnan(nd):
                bad |= vals == nd
            vals[bad] = np.nan
            data[col] = vals
    return pd.DataFrame(data)


def main() -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    vms = gpd.read_file(VMS_LABELS_GPKG, layer=VMS_LABELS_LAYER)
    novms = gpd.read_file(NO_VMS_LABELS_GPKG, layer=NO_VMS_LABELS_LAYER)
    if str(vms.crs) != TARGET_CRS:
        vms = vms.to_crs(TARGET_CRS)
    if str(novms.crs) != TARGET_CRS:
        novms = novms.to_crs(TARGET_CRS)

    pts_gdf = gpd.GeoDataFrame(
        pd.concat([
            pd.DataFrame({
                "point_id": [f"VMS_{i}" for i in range(len(vms))],
                "name": vms["deposit_name"].astype(str),
                "rept_no": "",
                "label": 1,
                "source": "vms_deposit",
                "x": vms.geometry.x.values,
                "y": vms.geometry.y.values,
                "geometry": vms.geometry.values,
            }),
            pd.DataFrame({
                "point_id": [f"NEG_{i}" for i in range(len(novms))],
                "name": novms["label"].astype(str),
                "rept_no": novms["rept_no"].astype(str),
                "label": 0,
                "source": "no_VMS_drillhole",
                "x": novms.geometry.x.values,
                "y": novms.geometry.y.values,
                "geometry": novms.geometry.values,
            }),
        ], ignore_index=True),
        crs=TARGET_CRS,
    )

    # Two-step geologic unit metadata (within -> nearest<=200m)
    gm = gpd.read_file(GEOLOGIC_MAP_GPKG, layer=GEOLOGIC_MAP_LAYER)
    geol_meta = assign_geologic_unit(pts_gdf, gm, max_distance=200.0)

    # Sample 51 predictor rasters + nearest till sample QC distance
    coords = list(zip(pts_gdf["x"].values, pts_gdf["y"].values))
    feat_df = sample_rasters(coords, FEATURE_RASTERS)
    qc_df = sample_rasters(coords, [("geochem_nearest_sample_m", GEOCHEM_FEATURES_DIR / "geochem_nearest_sample_m.tif")])

    feature_names = [name for name, _ in FEATURE_RASTERS]
    X = feat_df[feature_names].values.astype(np.float32)
    y = pts_gdf["label"].values.astype(int)
    xy = pts_gdf[["x", "y"]].values.astype(np.float64)

    folds, spatial_comp_id = assign_cluster_grouped_spatial_folds(
        xy, link_distance_m=SPATIAL_CV_BUFFER_M, n_folds=N_OUTER_FOLDS, random_state=RANDOM_STATE
    )
    diag = spatial_fold_diagnostics(xy, y, folds, SPATIAL_CV_BUFFER_M)
    diag.to_csv(DATASET_DIR / "spatial_cv_diagnostics.csv", index=False)

    moran_cols = [
        "gra_rtz_bmc", "mag_rmi_bmc", "rad_k_bmc", "rad_th_bmc",
        "geol_is_vms_host_group", "dist_faults_m", "dist_vms_host_contact_m",
        "geochem_cu_ppm_log10_idw", "geochem_zn_ppm_log10_idw", "geochem_pb_ppm_log10_idw",
        "geochem_pca_pc1", "geochem_pca_pc2",
    ]
    moran_df = compute_morans_i_lags(xy, feat_df, moran_cols)
    moran_df.to_csv(DATASET_DIR / "spatial_autocorrelation_morans_i.csv", index=False)

    # Feature missingness & manifest
    manifest_rows = []
    for col, path in FEATURE_RASTERS:
        manifest_rows.append({
            "feature": col,
            "path": str(path.relative_to(PIPELINE_DIR.parent)).replace("\\", "/"),
            "pos_valid_pct": round(100.0 * feat_df.loc[y == 1, col].notna().mean(), 2),
            "neg_valid_pct": round(100.0 * feat_df.loc[y == 0, col].notna().mean(), 2),
            "total_valid_pct": round(100.0 * feat_df[col].notna().mean(), 2),
        })
    pd.DataFrame(manifest_rows).to_csv(DATASET_DIR / "feature_manifest.csv", index=False)

    np.savez_compressed(
        DATASET_DIR / "training_data.npz",
        X=X,
        y=y,
        coords=xy,
        spatial_folds=folds,
    )
    np.save(DATASET_DIR / "spatial_folds.npy", folds)
    pd.Series(feature_names).to_csv(DATASET_DIR / "feature_names.csv", index=False, header=False)

    full_df = pd.concat([
        pts_gdf.drop(columns="geometry"),
        pd.Series(spatial_comp_id, name="spatial_cluster_5km"),
        pd.Series(folds, name="spatial_fold"),
        geol_meta,
        qc_df,
        feat_df[feature_names],
    ], axis=1)
    full_df.to_parquet(DATASET_DIR / "labelled_feature_matrix.parquet", index=False)
    full_df.to_csv(DATASET_DIR / "labelled_feature_matrix.csv", index=False)

    print(f"Assembled training dataset: X={X.shape} (pos={(y==1).sum()}, neg={(y==0).sum()})")
    print(f"Saved to: {DATASET_DIR}")
    print("\n=== Spatial CV Fold Diagnostics (buffer=5000 m) ===")
    print(diag.to_string(index=False))


if __name__ == "__main__":
    main()
