"""
build_dataset.py — Assembles the leak-free, raster-aligned training dataset
for Option B (>=80% valid, 42 continuous features, 45 VMS + 476 declustered GeoNB (>= 1,000 m).
Preserves NaNs and raw class counts (no pre-CV imputation or SMOTE).
"""

import sys
import logging
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
PIPELINE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PIPELINE_DIR))

from config import (
    VMS_LABELS_GPKG, BARREN_LABELS_GPKG, LABELS_DIR, DATASET_DIR,
    CRS_TARGET, N_OUTER_FOLDS, SPATIAL_CV_BUFFER_M, RANDOM_STATE,
    SPATIAL_FOLDS_GPKG,
)
from spatial_cv import (
    assign_balanced_spatial_folds,
    spatial_fold_diagnostics,
    spatial_fold_buffer_zones,
)
from mpm_features import (
    OPTION_B_FEATURES,
    OPTION_A_ZEROPADFREE_FEATURES,
    sample_rasters_at_points,
    compute_valid_footprint_mask,
    compute_sensor_coverage,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def main():
    log.info("=== Stage 3a: Building Leak-Free MPM Dataset (Option B >= 80%) ===")
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    vms = gpd.read_file(VMS_LABELS_GPKG, layer="vms_deposits")
    bar = gpd.read_file(BARREN_LABELS_GPKG, layer="barren_holes")
    if vms.crs != CRS_TARGET:
        vms = vms.to_crs(CRS_TARGET)
    if bar.crs != CRS_TARGET:
        bar = bar.to_crs(CRS_TARGET)

    meta = pd.concat([
        pd.DataFrame({
            "point_id": [f"VMS_{i}" for i in range(len(vms))],
            "name": vms["deposit_name"].astype(str),
            "label": 1,
            "source": "vms_deposit",
            "x": vms.geometry.x.values,
            "y": vms.geometry.y.values,
        }),
        pd.DataFrame({
            "point_id": [f"NEG_{i}" for i in range(len(bar))],
            "name": bar["hole_id"].astype(str),
            "label": 0,
            "source": bar["source"].astype(str),
            "x": bar.geometry.x.values,
            "y": bar.geometry.y.values,
        }),
    ], ignore_index=True)

    coords = list(zip(meta["x"].values, meta["y"].values))
    feat_df = sample_rasters_at_points(coords, OPTION_B_FEATURES)
    cov_df = compute_sensor_coverage(feat_df)

    ok = compute_valid_footprint_mask(feat_df, OPTION_B_FEATURES)
    if not ok.all():
        log.warning(f"Dropping {(~ok).sum()} points outside >=80% footprint")
        meta = meta.iloc[ok].reset_index(drop=True)
        feat_df = feat_df.iloc[ok].reset_index(drop=True)
        cov_df = cov_df.iloc[ok].reset_index(drop=True)

    X = feat_df[OPTION_B_FEATURES].values.astype(np.float32)
    y = meta["label"].values.astype(int)
    xy = meta[["x", "y"]].values.astype(np.float64)
    folds = assign_balanced_spatial_folds(xy, y, N_OUTER_FOLDS, RANDOM_STATE)
    fold_diagnostics = spatial_fold_diagnostics(xy, y, folds, SPATIAL_CV_BUFFER_M)
    fold_diagnostics.to_csv(DATASET_DIR / "spatial_cv_diagnostics.csv", index=False)
    fold_gdf = gpd.GeoDataFrame(
        meta.assign(spatial_fold=folds),
        geometry=gpd.points_from_xy(meta["x"], meta["y"]),
        crs=CRS_TARGET,
    )
    fold_buffers = spatial_fold_buffer_zones(
        xy,
        folds,
        SPATIAL_CV_BUFFER_M,
        CRS_TARGET,
    )
    with tempfile.TemporaryDirectory(dir=DATASET_DIR) as temp_dir:
        temp_gpkg = Path(temp_dir) / SPATIAL_FOLDS_GPKG.name
        fold_gdf.to_file(temp_gpkg, driver="GPKG", layer="spatial_folds")
        fold_buffers.to_file(
            temp_gpkg,
            driver="GPKG",
            layer="spatial_fold_buffers",
        )
        temp_gpkg.replace(SPATIAL_FOLDS_GPKG)
    for row in fold_diagnostics.itertuples(index=False):
        log.info(
            "  Spatial Fold %d: total=%3d (pos=%2d, neg=%3d), "
            "training=%3d, removed_by_buffer=%3d, min_distance=%.0f m",
            row.spatial_fold,
            row.n_samples,
            row.n_positives,
            row.n_negatives,
            row.n_training_samples,
            row.n_training_removed_by_buffer,
            row.min_training_validation_distance_m,
        )

    np.savez_compressed(DATASET_DIR / "training_data.npz", X=X, y=y, coords=xy, spatial_folds=folds)
    np.save(DATASET_DIR / "spatial_folds.npy", folds)
    pd.Series(OPTION_B_FEATURES).to_csv(DATASET_DIR / "feature_names.csv", index=False, header=False)
    pd.Series(OPTION_A_ZEROPADFREE_FEATURES).to_csv(DATASET_DIR / "option_a_zeropadfree_features.csv", index=False, header=False)

    full_df = pd.concat([meta, pd.Series(folds, name="spatial_fold"), cov_df, feat_df], axis=1)
    dissimilarity = pd.read_csv(LABELS_DIR / "negative_label_dissimilarity.csv")
    if len(dissimilarity) != len(bar):
        raise RuntimeError("Negative dissimilarity diagnostics do not match the negative label file")
    full_df.loc[full_df["label"] == 0, "feature_dissimilarity"] = (
        dissimilarity["feature_dissimilarity"].to_numpy()
    )
    full_df.loc[full_df["label"] == 0, "dissimilarity_stratum"] = (
        dissimilarity["dissimilarity_stratum"].to_numpy()
    )
    full_df.to_parquet(DATASET_DIR / "labelled_feature_matrix.parquet", index=False)

    neg_diag = full_df.loc[full_df["label"] == 0].groupby(
        ["spatial_fold", "dissimilarity_stratum"],
        observed=True,
    ).agg(
        n_negatives=("point_id", "size"),
        mean_dissimilarity=("feature_dissimilarity", "mean"),
        median_dissimilarity=("feature_dissimilarity", "median"),
    ).reset_index()
    neg_diag.to_csv(DATASET_DIR / "negative_label_diagnostics.csv", index=False)

    n_strict_pos = int(((cov_df["valid_feature_frac"] >= 1.0) & (y == 1)).sum())
    n_strict_neg = int(((cov_df["valid_feature_frac"] >= 1.0) & (y == 0)).sum())
    log.info(f"Saved Option B dataset: X={X.shape}, pos={(y==1).sum()}, neg={(y==0).sum()}")
    log.info(f"Option A-Strict complete-case subset available: pos={n_strict_pos}, neg={n_strict_neg}")


if __name__ == "__main__":
    main()
