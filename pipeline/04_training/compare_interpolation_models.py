"""Exploratory downstream sensitivity to an anisotropic IDW alternative."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol, xy
from sklearn.metrics import average_precision_score, roc_auc_score

from compare_predictor_groups import predictor_groups
from nested_spatial_tuning import PARAMETERS, inner_splits, tune_parameters, tuned_model
from withheld_region_geochemistry import build_fold_geochemistry

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))
sys.path.insert(0, str(PIPELINE_DIR / "03_geochemistry"))

from benchmark_bounded_interpolation import interpolate_anisotropic
from config import (
    DATASET_DIR, RANDOM_STATE, ROOT, SPATIAL_CV_BUFFER_M, STUDY_MASK_100M,
    TARGET_CRS, TILL_GEOCHEM_GPKG, TILL_GEOCHEM_LAYER,
)
from spatial_cv import buffered_training_mask


def aniso_75(
    sample_xy: np.ndarray, values: np.ndarray, points: np.ndarray,
    k: int, power: float, max_distance: float,
) -> np.ndarray:
    if power != 2.0:
        raise ValueError("The anisotropic comparison supports IDW power 2 only.")
    return interpolate_anisotropic(sample_xy, values, points, 75.0, max_distance, k)


def main() -> None:
    frame = pd.read_parquet(DATASET_DIR / "labelled_feature_matrix.parquet")
    names = pd.read_csv(DATASET_DIR / "feature_names.csv", header=None)[0].tolist()
    groups = predictor_groups(names)
    geo_names = groups["geochemistry"]
    coords = frame[["x", "y"]].to_numpy(dtype=float)
    labels = frame["label"].to_numpy()
    folds = frame["spatial_fold"].to_numpy()
    if (frame["point_id"].duplicated().any() or set(labels) != {0, 1}
            or set(folds) != set(range(5)) or not np.isfinite(coords).all()
            or np.isinf(frame[names].to_numpy(dtype=float)).any()):
        raise ValueError("Invalid point IDs, labels, folds, coordinates, or predictor values.")

    stations = gpd.read_file(TILL_GEOCHEM_GPKG, layer=TILL_GEOCHEM_LAYER)
    if stations.crs is None or str(stations.crs) != TARGET_CRS:
        raise ValueError(f"Till stations must use {TARGET_CRS}.")
    with rasterio.open(STUDY_MASK_100M) as src:
        rr, cc = rowcol(src.transform, coords[:, 0], coords[:, 1])
        rr, cc = np.asarray(rr), np.asarray(cc)
        if ((rr < 0) | (rr >= src.height) | (cc < 0) | (cc >= src.width)).any():
            raise ValueError("A label lies outside the study grid.")
        if not (src.read(1)[rr, cc] == 1).all():
            raise ValueError("A label lies outside the study mask.")
        xx, yy = xy(src.transform, rr, cc)
        points = np.column_stack([xx, yy])

    baseline = build_fold_geochemistry(stations, points)
    if set(baseline.columns) != set(geo_names):
        raise ValueError("Rebuilt geochemical columns do not match the dataset.")
    if not np.allclose(baseline[geo_names].to_numpy(), frame[geo_names].to_numpy(),
                       rtol=1e-5, atol=1e-5, equal_nan=True):
        raise ValueError("Current geochemical dataset differs from a full-survey baseline rebuild.")
    alternative = build_fold_geochemistry(stations, points, interpolator=aniso_75)
    if set(alternative.columns) != set(geo_names):
        raise ValueError("Alternative geochemical columns do not match the dataset.")
    if not np.array_equal(baseline[geo_names].isna().to_numpy(), alternative[geo_names].isna().to_numpy()):
        raise ValueError("Interpolation methods produced different geochemical coverage.")
    variant = frame.copy()
    variant[geo_names] = alternative[geo_names].to_numpy()
    coverage = []
    for label in (0, 1):
        subset = labels == label
        for method, data in (("isotropic", frame), ("anisotropic_75", variant)):
            coverage.append({
                "method": method, "label": label, "locations_n": int(subset.sum()),
                "missing_geochemical_values": int(data.loc[subset, geo_names].isna().sum().sum()),
                "locations_with_missing_geochemistry": int(data.loc[subset, geo_names].isna().any(axis=1).sum()),
            })

    metrics, predictions, tuning = [], [], []
    for outer in range(5):
        val = folds == outer
        train = buffered_training_mask(coords, folds, outer, SPATIAL_CV_BUFFER_M)
        if set(labels[val]) != {0, 1} or set(labels[train]) != {0, 1} or np.any(~val & ~train):
            raise ValueError(f"Outer fold {outer} requires both classes and 5 km separation.")
        train_y = labels[train]
        _, splits = inner_splits(coords[train], train_y)
        for method, data in (("isotropic", frame), ("anisotropic_75", variant)):
            for group in ("geochemistry", "integrated"):
                features = data[groups[group]].to_numpy(dtype=float)
                for name, grid in PARAMETERS.items():
                    best, best_score, records = tune_parameters(name, features[train], train_y, splits, RANDOM_STATE + outer)
                    tuning.extend({"outer_fold": outer, "method": method, "model": name,
                                   "predictor_group": group, **r} for r in records)
                    params = grid[best]
                    model = tuned_model(name, params, RANDOM_STATE + outer, train_y)
                    model.fit(features[train], train_y)
                    score = model.predict_proba(features[val])[:, 1]
                    metrics.append({
                        "outer_fold": outer, "method": method, "model": name, "predictor_group": group,
                        "best_parameter_id": best, "parameters": json.dumps(params, sort_keys=True),
                        "mean_inner_roc_auc": best_score, "validation_positive_n": int((labels[val] == 1).sum()),
                        "validation_negative_n": int((labels[val] == 0).sum()),
                        "roc_auc": roc_auc_score(labels[val], score),
                        "average_precision": average_precision_score(labels[val], score),
                    })
                    for index, value in zip(np.flatnonzero(val), score):
                        predictions.append({
                            "outer_fold": outer, "method": method, "model": name, "predictor_group": group,
                            "point_id": frame.iloc[index]["point_id"], "label": labels[index], "score": value,
                        })
        print(f"Completed outer fold {outer}", flush=True)

    result = pd.DataFrame(metrics)
    summary = result.groupby(["method", "model", "predictor_group"], as_index=False).agg(
        mean_fold_roc_auc=("roc_auc", "mean"), min_fold_roc_auc=("roc_auc", "min"),
        max_fold_roc_auc=("roc_auc", "max"), mean_fold_average_precision=("average_precision", "mean"),
    )
    out = ROOT / "outputs" / "interpolation_model_sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / "outer_fold_metrics.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(predictions).to_csv(out / "outer_predictions.csv", index=False)
    pd.DataFrame(tuning).to_csv(out / "inner_tuning_metrics.csv", index=False)
    pd.DataFrame(coverage).to_csv(out / "geochemical_coverage.csv", index=False)
    alternative.insert(0, "point_id", frame["point_id"].to_numpy())
    alternative.to_parquet(out / "anisotropic_point_features.parquet", index=False)
    print(summary.round(4).to_string(index=False))
    print(f"\nSaved interpolation-model sensitivity to {out}")


if __name__ == "__main__":
    main()
