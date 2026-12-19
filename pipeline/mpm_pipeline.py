from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine, from_origin
from rasterio.warp import reproject
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed" / "rasters_reprojected"
RAW = ROOT / "data" / "raw" / "rasters"
POSITIVES = ROOT / "data" / "processed" / "labels" / "vms_positive_labels.gpkg"
OUTPUTS = ROOT / "outputs"
MODELS = ROOT / "models"
TRAINING = ROOT / "data" / "processed" / "training_dataset"

PROCESSED_NAMES = [
    "geochem_ag_ppm_idw.tif", "geochem_as_ppm_idw.tif", "geochem_ba_ppm_idw.tif",
    "geochem_bi_ppm_idw.tif", "geochem_cd_ppm_idw.tif", "geochem_co_ppm_idw.tif",
    "geochem_cu_ppm_idw.tif", "geochem_fa_factor1_idw.tif", "geochem_fa_factor2_idw.tif",
    "geochem_fa_factor3_idw.tif", "geochem_fa_factor4_idw.tif", "geochem_fe_ppm_idw.tif",
    "geochem_in_ppm_idw.tif", "geochem_mn_ppm_idw.tif", "geochem_mo_ppm_idw.tif",
    "geochem_ni_ppm_idw.tif", "geochem_pb_ppm_idw.tif", "geochem_pca_pc1_idw.tif",
    "geochem_pca_pc2_idw.tif", "geochem_pca_pc3_idw.tif", "geochem_pca_pc4_idw.tif",
    "geochem_sb_ppm_idw.tif", "geochem_sn_ppm_idw.tif", "geochem_tl_ppm_idw.tif",
    "geochem_zn_ppm_idw.tif",
]
RAW_NAMES = [
    "gra_rtz_bmc.tiff", "gra_txz_bmc.tiff", "gra_tyz_bmc.tiff", "gra_tzz_bmc.tiff",
    "mag_rmi_bmc.tiff", "rad_k_bmc.tiff", "rad_th_bmc.tiff", "rad_thk_bmc.tiff",
    "rad_u_bmc.tiff", "rad_uk_bmc.tiff", "rad_uth_bmc.tiff",
]


def feature_paths() -> dict[str, Path]:
    features = {name.removesuffix(".tif"): PROCESSED / name for name in PROCESSED_NAMES}
    features.update({name.removesuffix(".tiff"): RAW / name for name in RAW_NAMES})
    return features


def bilinear_sample(dataset: rasterio.io.DatasetReader, x: float, y: float) -> float:
    if not dataset.bounds.left <= x <= dataset.bounds.right or not dataset.bounds.bottom <= y <= dataset.bounds.top:
        return float("nan")
    row_f, col_f = dataset.index(x, y)
    row0 = int(np.floor(row_f))
    col0 = int(np.floor(col_f))
    if row0 < 0 or col0 < 0 or row0 + 1 >= dataset.height or col0 + 1 >= dataset.width:
        row = min(max(row0, 0), dataset.height - 1)
        col = min(max(col0, 0), dataset.width - 1)
        value = float(dataset.read(1, window=((row, row + 1), (col, col + 1)))[0, 0])
    else:
        block = dataset.read(1, window=((row0, row0 + 2), (col0, col0 + 2))).astype("float64")
        nodata = dataset.nodata
        if nodata is not None:
            block[block == nodata] = np.nan
        if str(dataset.files[0]).endswith(".tiff"):
            block[block == 0] = np.nan
        if np.isnan(block).all():
            return float("nan")
        block[np.isnan(block)] = np.nanmean(block)
        sy = row_f - row0
        sx = col_f - col0
        value = (
            block[0, 0] * (1 - sx) * (1 - sy)
            + block[0, 1] * sx * (1 - sy)
            + block[1, 0] * (1 - sx) * sy
            + block[1, 1] * sx * sy
        )
    return float(value)


def master_grid() -> tuple[Affine, int, int, object]:
    with rasterio.open(PROCESSED / PROCESSED_NAMES[0]) as src:
        bounds = src.bounds
        crs = src.crs
    left = np.floor(bounds.left / 100.0) * 100.0
    top = np.ceil(bounds.top / 100.0) * 100.0
    right = np.ceil(bounds.right / 100.0) * 100.0
    bottom = np.floor(bounds.bottom / 100.0) * 100.0
    return from_origin(left, top, 100.0, 100.0), int((right - left) / 100), int((top - bottom) / 100), crs


def make_positive_training_data() -> pd.DataFrame:
    positives = gpd.read_file(POSITIVES, layer="vms_deposits").to_crs("EPSG:2953")
    features = feature_paths()
    datasets = [rasterio.open(path) for path in features.values()]
    rows = []
    for point in positives.geometry:
        values = np.array([bilinear_sample(src, point.x, point.y) for src in datasets])
        if np.isfinite(values).sum() >= len(values) * 0.8:
            rows.append([point.x, point.y, 1, *values])
    for src in datasets:
        src.close()
    frame = pd.DataFrame(rows, columns=["easting", "northing", "label", *features.keys()])
    frame = frame.replace([np.inf, -np.inf], np.nan)
    return frame


def spatial_folds(frame: pd.DataFrame, n_splits: int = 5) -> np.ndarray:
    coordinates = frame[["easting", "northing"]].to_numpy()
    model = KMeans(n_clusters=n_splits, n_init=30, random_state=2026)
    folds = model.fit_predict(coordinates)
    if len(np.unique(folds)) != n_splits:
        raise RuntimeError("Spatial fold assignment did not produce five folds.")
    return folds


def reproject_feature(path: Path, transform: Affine, width: int, height: int, crs) -> np.ndarray:
    destination = np.full((height, width), np.nan, dtype="float32")
    with rasterio.open(path) as source:
        reproject(
            source.read(1),
            destination,
            src_transform=source.transform,
            src_crs=source.crs,
            src_nodata=source.nodata,
            dst_transform=transform,
            dst_crs=crs,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
        if str(path).endswith(".tiff"):
            destination[destination == 0] = np.nan
        if "rad_" in path.name:
            destination[np.abs(destination) > 1e4] = np.nan
    return destination


def predict_positive_similarity(rf_unused, xgb_unused, feature_names: list[str]) -> None:
    # This function is implemented below in run(), which owns the fitted positive model.
    pass


def run(args: argparse.Namespace) -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    TRAINING.mkdir(parents=True, exist_ok=True)

    frame = make_positive_training_data()
    if len(frame) < 10:
        raise RuntimeError("Fewer than 10 positive points have sufficient evidence coverage.")
    folds = spatial_folds(frame)
    frame["spatial_fold"] = folds
    training_csv = TRAINING / "mpm_positive_training_data.csv"
    frame.to_csv(training_csv, index=False)

    feature_names = [c for c in frame.columns if c not in ("easting", "northing", "label", "spatial_fold")]
    X = frame[feature_names].to_numpy(dtype="float32")
    X = np.where(np.isfinite(X), X, np.nan)
    if np.isnan(X).any():
        from sklearn.impute import SimpleImputer
        X = SimpleImputer(strategy="median").fit_transform(X)

    fold_summaries = []
    for fold in sorted(np.unique(folds)):
        test = folds == fold
        train = ~test
        scaler = StandardScaler()
        train_scaled = scaler.fit_transform(X[train])
        test_scaled = scaler.transform(X[test])
        center = train_scaled.mean(axis=0)
        covariance = np.cov(train_scaled.T) + np.eye(train_scaled.shape[1]) * 1e-6
        inverse = np.linalg.pinv(covariance)
        delta = test_scaled - center
        distance = np.sqrt(np.einsum("ij,jk,ik->i", delta, inverse, delta))
        fold_summaries.append({
            "fold": int(fold),
            "heldout_positives": int(test.sum()),
            "mean_mahalanobis_distance": float(distance.mean()),
            "median_mahalanobis_distance": float(np.median(distance)),
        })
    pd.DataFrame(fold_summaries).to_csv(OUTPUTS / "mpm_positive_spatial_cv.csv", index=False)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(X)
    center = scaled.mean(axis=0)
    covariance = np.cov(scaled.T) + np.eye(scaled.shape[1]) * 1e-6
    inverse = np.linalg.pinv(covariance)
    delta = scaled - center
    positive_distance = np.sqrt(np.einsum("ij,jk,ik->i", delta, inverse, delta))
    scale = max(float(np.median(positive_distance)), 1e-6)

    model = {
        "scaler": scaler,
        "center": center,
        "inverse_covariance": inverse,
        "positive_distance_scale": scale,
    }
    joblib.dump(model, MODELS / "mpm_positive_similarity.joblib")
    (MODELS / "mpm_feature_names.json").write_text(json.dumps(feature_names, indent=2))

    transform, width, height, crs = master_grid()
    features = feature_paths()
    paths = [features[name] for name in feature_names]
    profile = {
        "driver": "GTiff", "height": height, "width": width, "count": 1,
        "dtype": "float32", "crs": crs, "transform": transform,
        "nodata": -9999.0, "compress": "DEFLATE",
    }
    output_path = OUTPUTS / "mpm_positive_similarity.tif"
    with rasterio.open(output_path, "w", **profile) as dst:
        row = 0
        while row < height:
            rows = min(args.chunk_rows, height - row)
            chunk_transform = from_origin(
                transform.c,
                transform.f - row * abs(transform.e),
                abs(transform.a),
                abs(transform.e),
            )
            arrays = [reproject_feature(path, chunk_transform, width, rows, crs) for path in paths]
            matrix = np.stack(arrays, axis=-1)
            flat = matrix.reshape(-1, len(paths))
            valid = np.isfinite(flat).all(axis=1)
            result = np.full(flat.shape[0], -9999.0, dtype="float32")
            if valid.any():
                scaled_flat = scaler.transform(flat[valid])
                delta_flat = scaled_flat - center
                distance = np.sqrt(np.einsum("ij,jk,ik->i", delta_flat, inverse, delta_flat))
                probability = np.exp(-0.5 * (distance / scale) ** 2)
                result[valid] = probability
            result = result.reshape(rows, width)
            dst.write(result.astype("float32"), 1, window=rasterio.windows.Window(0, row, width, rows))
            row += rows
            print(f"Mapped rows {row}/{height}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Positive-only retained-data MPM pipeline")
    parser.add_argument("--chunk-rows", type=int, default=128)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
