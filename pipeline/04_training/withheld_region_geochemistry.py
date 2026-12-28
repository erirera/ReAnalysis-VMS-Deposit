"""Exploratory spatial validation with validation-region till stations withheld."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol, xy
from scipy.spatial import cKDTree
from sklearn.decomposition import FactorAnalysis, PCA
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))
sys.path.insert(0, str(PIPELINE_DIR / "03_geochemistry"))

from build_till_geochem_features import (
    CORE_11_ELEMENTS,
    SPARSE_6_ELEMENTS,
    clr_transform,
    idw_interpolate_to_grid,
)
from compare_predictor_groups import predictor_groups
from config import (
    DATASET_DIR, RANDOM_STATE, ROOT, SPATIAL_CV_BUFFER_M, STUDY_MASK_100M,
    TARGET_CRS, TILL_GEOCHEM_GPKG, TILL_GEOCHEM_LAYER,
)
from negative_label_sensitivity import make_model
from spatial_cv import buffered_training_mask


def build_fold_geochemistry(
    stations: gpd.GeoDataFrame,
    points: np.ndarray,
    *,
    interpolator: Callable[[np.ndarray, np.ndarray, np.ndarray, int, float, float], np.ndarray] | None = None,
    core_only: bool = False,
) -> pd.DataFrame:
    """Rebuild point predictors using only the supplied stations."""
    station_xy = np.column_stack([stations.geometry.x, stations.geometry.y])
    if not np.isfinite(station_xy).all() or not np.isfinite(points).all():
        raise ValueError("Station and prediction coordinates must be finite.")
    cleaned = stations.copy()
    result: dict[str, np.ndarray] = {}
    core_values: dict[str, np.ndarray] = {}
    elements = CORE_11_ELEMENTS if core_only else CORE_11_ELEMENTS + SPARSE_6_ELEMENTS
    for element in elements:
        raw = stations[element].to_numpy(dtype=float)
        if np.isinf(raw).any():
            raise ValueError(f"Infinite till values in {element}.")
        positive = raw[np.isfinite(raw) & (raw > 0)]
        if not len(positive):
            raise ValueError(f"No positive training-region values for {element}.")
        cleaned[element] = np.where(raw <= 0, 0.5 * positive.min(), raw)
        valid = np.isfinite(cleaned[element].to_numpy(dtype=float))
        limit = 5000.0 if element in CORE_11_ELEMENTS else 3500.0
        sample_xy = station_xy[valid]
        sample_values = np.log10(cleaned.loc[valid, element].to_numpy(dtype=float))
        if interpolator is None:
            interpolated, _ = idw_interpolate_to_grid(
                sample_xy, sample_values, points, k=12, power=2.0, max_distance=limit,
            )
        else:
            interpolated = interpolator(sample_xy, sample_values, points, 12, 2.0, limit)
            if interpolated.shape != (len(points),) or np.isinf(interpolated).any():
                raise ValueError(f"Invalid interpolation output for {element}.")
        result[f"geochem_{element}_log10_idw"] = interpolated
        if element in CORE_11_ELEMENTS:
            core_values[element] = interpolated

    complete = cleaned[CORE_11_ELEMENTS].dropna().to_numpy(dtype=float)
    if len(complete) < 5:
        raise ValueError("At least five complete training-region core compositions are required.")
    compositions = clr_transform(complete)
    scaler = StandardScaler().fit(compositions)
    scaled = scaler.transform(compositions)
    pca = PCA(n_components=4, random_state=RANDOM_STATE).fit(scaled)
    fa = FactorAnalysis(n_components=4, random_state=RANDOM_STATE).fit(scaled)
    grid_pos = np.column_stack([10.0 ** core_values[element] for element in CORE_11_ELEMENTS])
    valid_grid = np.isfinite(grid_pos).all(axis=1)
    if valid_grid.any():
        grid_scaled = scaler.transform(clr_transform(grid_pos[valid_grid]))
        for prefix, transformed in (("pca_pc", pca.transform(grid_scaled)),
                                    ("fa_factor", fa.transform(grid_scaled))):
            for i in range(4):
                feature = np.full(len(points), np.nan)
                feature[valid_grid] = transformed[:, i]
                result[f"geochem_{prefix}{i + 1}"] = feature
    else:
        for prefix in ("pca_pc", "fa_factor"):
            for i in range(4):
                result[f"geochem_{prefix}{i + 1}"] = np.full(len(points), np.nan)
    return pd.DataFrame(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core11", action="store_true", help="Use only the 11 core geochemical elements.")
    args = parser.parse_args()
    frame = pd.read_parquet(DATASET_DIR / "labelled_feature_matrix.parquet")
    names = pd.read_csv(DATASET_DIR / "feature_names.csv", header=None)[0].tolist()
    if args.core11:
        from build_dataset import FEATURE_RASTERS
        from build_preliminary_maps import select_features

        if names != [name for name, _ in FEATURE_RASTERS]:
            raise ValueError("Feature manifest does not match canonical raster order.")
        names = [name for name, _ in select_features(FEATURE_RASTERS, "core11")]
    groups = predictor_groups(names)
    geo_names = groups["geochemistry"]
    labels = frame["label"].to_numpy()
    folds = frame["spatial_fold"].to_numpy()
    label_xy = frame[["x", "y"]].to_numpy(dtype=float)
    if (frame["point_id"].duplicated().any() or set(labels) != {0, 1}
            or pd.isna(folds).any() or not np.isfinite(label_xy).all()):
        raise ValueError("Expected unique points, binary labels, finite coordinates, and valid folds.")

    stations = gpd.read_file(TILL_GEOCHEM_GPKG, layer=TILL_GEOCHEM_LAYER)
    if stations.crs is None or str(stations.crs) != TARGET_CRS:
        raise ValueError(f"Till stations must use {TARGET_CRS}.")
    station_xy = np.column_stack([stations.geometry.x, stations.geometry.y])
    if not np.isfinite(station_xy).all():
        raise ValueError("Till station coordinates must be finite.")
    station_fold = folds[cKDTree(label_xy).query(station_xy)[1]]
    with rasterio.open(STUDY_MASK_100M) as src:
        rr, cc = rowcol(src.transform, label_xy[:, 0], label_xy[:, 1])
        rr, cc = np.asarray(rr), np.asarray(cc)
        if ((rr < 0) | (rr >= src.height) | (cc < 0) | (cc >= src.width)).any():
            raise ValueError("A label lies outside the study grid.")
        if not (src.read(1)[rr, cc] == 1).all():
            raise ValueError("A label lies outside the study mask.")
        xx, yy = xy(src.transform, rr, cc)
        sample_xy = np.column_stack([xx, yy])

    metrics, predictions, coverage, features = [], [], [], []
    for fold in sorted(np.unique(folds)):
        validation = folds == fold
        training = buffered_training_mask(label_xy, folds, int(fold), SPATIAL_CV_BUFFER_M)
        if set(labels[training]) != {0, 1} or set(labels[validation]) != {0, 1}:
            raise ValueError(f"Fold {fold} requires both classes in training and validation.")
        permitted = station_fold != fold
        geochem = build_fold_geochemistry(stations.loc[permitted], sample_xy, core_only=args.core11)
        if set(geochem.columns) != set(geo_names):
            raise ValueError("Fold-specific geochemical columns do not match the dataset.")
        fold_frame = frame.copy()
        fold_frame[geo_names] = geochem[geo_names].to_numpy()
        feature_table = geochem[geo_names].copy()
        feature_table.insert(0, "point_id", frame["point_id"].to_numpy())
        feature_table.insert(0, "validation_fold", fold)
        features.append(feature_table)
        core_names = [f"geochem_{element}_log10_idw" for element in CORE_11_ELEMENTS]
        for split, mask in (("train", training), ("validation", validation)):
            for label in (0, 1):
                subset = mask & (labels == label)
                observed = geochem.loc[subset, geo_names].notna()
                coverage.append({
                    "fold": fold, "split": split, "label": label,
                    "location_n": int(subset.sum()),
                    "permitted_station_n": int(permitted.sum()),
                    "withheld_station_n": int((~permitted).sum()),
                    "any_geochem_n": int(observed.any(axis=1).sum()),
                    "all_core_n": int(geochem.loc[subset, core_names].notna().all(axis=1).sum()),
                    "no_geochem_n": int((~observed.any(axis=1)).sum()),
                })
        n_neg, n_pos = int((labels[training] == 0).sum()), int((labels[training] == 1).sum())
        for scenario, scenario_frame in (("full_survey", frame), ("withheld", fold_frame)):
            for group, group_features in groups.items():
                values = scenario_frame[group_features].to_numpy(dtype=float)
                for name in ("random_forest", "xgboost"):
                    model = make_model(name, RANDOM_STATE + int(fold), n_neg, n_pos)
                    model.fit(values[training], labels[training])
                    score = model.predict_proba(values[validation])[:, 1]
                    metrics.append({
                        "scenario": scenario, "model": name, "predictor_group": group, "fold": fold,
                        "validation_positive_n": int((labels[validation] == 1).sum()),
                        "validation_negative_n": int((labels[validation] == 0).sum()),
                        "roc_auc": roc_auc_score(labels[validation], score),
                        "average_precision": average_precision_score(labels[validation], score),
                    })
                    for index, value in zip(np.flatnonzero(validation), score):
                        predictions.append({
                            "scenario": scenario, "model": name, "predictor_group": group, "fold": fold,
                            "point_id": frame.iloc[index]["point_id"], "label": labels[index], "score": value,
                        })

    result = pd.DataFrame(metrics)
    full = result[result["scenario"] == "full_survey"]
    withheld = result[result["scenario"] == "withheld"].drop(columns="scenario")
    compared = withheld.merge(
        full[["model", "predictor_group", "fold", "roc_auc", "average_precision"]],
        on=["model", "predictor_group", "fold"], validate="one_to_one",
        suffixes=("_withheld", "_full_survey"),
    )
    if len(compared) != len(withheld) or len(full) != len(withheld):
        raise ValueError("Full-survey baseline does not match the withheld-region scenarios.")
    out = ROOT / "outputs" / ("withheld_region_geochemistry_core11" if args.core11 else "withheld_region_geochemistry")
    out.mkdir(parents=True, exist_ok=True)
    compared.to_csv(out / "fold_comparison.csv", index=False)
    pd.DataFrame(predictions).to_csv(out / "validation_predictions.csv", index=False)
    pd.DataFrame(coverage).to_csv(out / "fold_coverage.csv", index=False)
    pd.concat(features, ignore_index=True).to_parquet(out / "fold_geochemical_features.parquet", index=False)
    pd.DataFrame({"station_index": np.arange(len(stations)), "nearest_label_fold": station_fold}).to_csv(
        out / "station_fold_assignment.csv", index=False
    )
    if args.core11:
        pd.DataFrame([{"predictor_group": group, "feature": feature}
                      for group, members in groups.items() for feature in members]).to_csv(
                          out / "feature_groups.csv", index=False
                      )
        summary = result.groupby(["scenario", "model", "predictor_group"], as_index=False).agg(
            mean_fold_roc_auc=("roc_auc", "mean"),
            min_fold_roc_auc=("roc_auc", "min"),
            max_fold_roc_auc=("roc_auc", "max"),
            mean_fold_average_precision=("average_precision", "mean"),
        )
        summary.to_csv(out / "summary.csv", index=False)
        print(summary.round(4).to_string(index=False))
    print(pd.DataFrame(coverage).query("split == 'validation'").to_string(index=False))
    print(f"\nSaved withheld-region geochemistry results to {out}")


if __name__ == "__main__":
    main()
