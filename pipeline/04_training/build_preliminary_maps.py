"""Fit full-data exploratory models and map integrated prospectivity scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol
from sklearn.metrics import average_precision_score, roc_auc_score

from build_dataset import FEATURE_RASTERS, sample_rasters
from nested_spatial_tuning import PARAMETERS, inner_splits, tune_parameters, tuned_model

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))
sys.path.insert(0, str(PIPELINE_DIR / "03_geochemistry"))
from build_till_geochem_features import SPARSE_6_ELEMENTS
from config import DATASET_DIR, NODATA_VALUE, RANDOM_STATE, ROOT, STUDY_MASK_100M
from spatial_cv import buffered_training_mask
from config import SPATIAL_CV_BUFFER_M


def select_features(specs: list[tuple[str, Path]], geochemistry: str) -> list[tuple[str, Path]]:
    if geochemistry == "all17":
        return specs.copy()
    if geochemistry != "core11":
        raise ValueError(f"Unknown geochemistry selection: {geochemistry}")
    excluded = {f"geochem_{element}_log10_idw" for element in SPARSE_6_ELEMENTS}
    if not excluded.issubset({name for name, _ in specs}):
        raise ValueError("The raster manifest does not contain all six sparse-element predictors.")
    return [(name, path) for name, path in specs if name not in excluded]


def evaluate_primary_folds(
    training: np.ndarray, labels: np.ndarray, coords: np.ndarray, folds: np.ndarray, point_ids: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if set(folds) != set(range(5)):
        raise ValueError("Expected the five primary spatial folds.")
    metrics, predictions, tuning = [], [], []
    for outer in range(5):
        val = folds == outer
        train = buffered_training_mask(coords, folds, outer, SPATIAL_CV_BUFFER_M)
        if (set(labels[val]) != {0, 1} or set(labels[train]) != {0, 1}
                or np.any(~val & ~train)):
            raise ValueError(f"Primary fold {outer} requires both classes and 5 km separation.")
        _, splits = inner_splits(coords[train], labels[train])
        for name, grid in PARAMETERS.items():
            best, best_score, records = tune_parameters(name, training[train], labels[train], splits,
                                                        RANDOM_STATE + outer)
            tuning.extend({"outer_fold": outer, "model": name, **record} for record in records)
            model = tuned_model(name, grid[best], RANDOM_STATE + outer, labels[train])
            model.fit(training[train], labels[train])
            scores = model.predict_proba(training[val])[:, 1]
            metrics.append({
                "model": name, "outer_fold": outer, "feature_count": training.shape[1],
                "best_parameter_id": best, "parameters": json.dumps(grid[best], sort_keys=True),
                "mean_inner_roc_auc": best_score, "validation_positive_n": int((labels[val] == 1).sum()),
                "validation_negative_n": int((labels[val] == 0).sum()),
                "roc_auc": roc_auc_score(labels[val], scores),
                "average_precision": average_precision_score(labels[val], scores),
            })
            predictions.extend({
                "model": name, "outer_fold": outer, "point_id": point_ids[index],
                "label": labels[index], "score": score,
            } for index, score in zip(np.flatnonzero(val), scores))
        print(f"Completed primary validation fold {outer}", flush=True)
    return pd.DataFrame(metrics), pd.DataFrame(predictions), pd.DataFrame(tuning)


def read_predictors(
    specs: list[tuple[str, Path]], study: np.ndarray, reference: dict
) -> np.ndarray:
    """Read feature values in manifest order for study cells, retaining missing values."""
    data = np.empty((int(study.sum()), len(specs)), dtype=np.float32)
    for column, (name, path) in enumerate(specs):
        with rasterio.open(path) as src:
            if (src.count != 1 or src.shape != study.shape or src.crs != reference["crs"]
                    or src.transform != reference["transform"]):
                raise ValueError(f"Raster grid does not match study mask: {name}")
            values = src.read(1).astype(np.float32)[study]
            invalid = ~np.isfinite(values)
            if src.nodata is not None and np.isfinite(src.nodata):
                invalid |= values == src.nodata
            values[invalid] = np.nan
            data[:, column] = values
    return data


def score_grid(scores: np.ndarray, study: np.ndarray) -> np.ndarray:
    if scores.shape != (int(study.sum()),) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per study cell.")
    if ((scores < 0) | (scores > 1)).any():
        raise ValueError("Model scores must be within [0, 1].")
    grid = np.full(study.shape, NODATA_VALUE, dtype=np.float32)
    grid[study] = scores
    return grid


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geochemistry", choices=("all17", "core11"), default="all17")
    args = parser.parse_args()
    frame = pd.read_parquet(DATASET_DIR / "labelled_feature_matrix.parquet")
    all_names = pd.read_csv(DATASET_DIR / "feature_names.csv", header=None)[0].tolist()
    if all_names != [name for name, _ in FEATURE_RASTERS] or len(all_names) != len(set(all_names)):
        raise ValueError("Training feature order differs from the canonical raster manifest.")
    specs = select_features(FEATURE_RASTERS, args.geochemistry)
    names = [name for name, _ in specs]
    coords = frame[["x", "y"]].to_numpy(dtype=float)
    labels = frame["label"].to_numpy()
    training = frame[names].to_numpy(dtype=np.float32)
    if (frame["point_id"].duplicated().any() or set(labels) != {0, 1}
            or not np.isfinite(coords).all() or np.isinf(training).any()):
        raise ValueError("Invalid training labels, coordinates, feature values, or point IDs.")
    if np.isnan(training).all(axis=0).any():
        raise ValueError("A training predictor has no observed values.")

    with rasterio.open(STUDY_MASK_100M) as src:
        mask_values = src.read(1)
        if not np.isin(mask_values, [0, 1]).all():
            raise ValueError("Study mask must consist only of zeros and ones.")
        study = mask_values == 1
        reference = src.profile.copy()
        bounds = src.bounds
        rr, cc = rowcol(src.transform, coords[:, 0], coords[:, 1])
        rr, cc = np.asarray(rr), np.asarray(cc)
    if not study.any() or ((rr < 0) | (rr >= study.shape[0]) | (cc < 0) | (cc >= study.shape[1])).any():
        raise ValueError("Empty study mask or label outside the grid.")
    if not study[rr, cc].all():
        raise ValueError("A training point lies outside the study mask.")

    sampled = sample_rasters(list(map(tuple, coords)), specs)[names].to_numpy(dtype=np.float32)
    if not np.array_equal(sampled, training, equal_nan=True):
        raise ValueError("Training predictors differ from the current input rasters; rebuild the dataset.")
    grid_features = read_predictors(specs, study, reference)
    cells = np.flatnonzero(study)
    indices = np.searchsorted(cells, np.ravel_multi_index((rr, cc), study.shape))
    if not np.array_equal(grid_features[indices], training, equal_nan=True):
        raise ValueError("Study-grid predictors do not reproduce the training samples.")

    inner, splits = inner_splits(coords, labels)
    tuned, models, model_info = [], {}, {}
    for name, grid in PARAMETERS.items():
        best, score, records = tune_parameters(name, training, labels, splits, RANDOM_STATE)
        tuned.extend({"model": name, **record} for record in records)
        model = tuned_model(name, grid[best], RANDOM_STATE, labels)
        model.fit(training, labels)
        models[name] = model
        model_info[name] = {
            "best_parameter_id": best, "parameters": grid[best],
            "mean_tuning_fold_roc_auc": score,
        }

    if args.geochemistry == "core11":
        primary_metrics, primary_predictions, primary_tuning = evaluate_primary_folds(
            training, labels, coords, frame["spatial_fold"].to_numpy(), frame["point_id"].to_numpy()
        )
    out_name = "preliminary_prospectivity_maps_core11" if args.geochemistry == "core11" else "preliminary_prospectivity_maps"
    out = ROOT / "outputs" / out_name
    out.mkdir(parents=True, exist_ok=True)
    profile = reference.copy()
    profile.update(driver="GTiff", count=1, dtype="float32", nodata=NODATA_VALUE, compress="deflate")
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), constrained_layout=True)
    map_summary = []
    for ax, (name, model) in zip(axes, models.items()):
        scores = model.predict_proba(grid_features)[:, 1]
        if not np.allclose(scores[indices], model.predict_proba(training)[:, 1], rtol=0, atol=1e-7):
            raise ValueError(f"Training-cell predictions do not match mapped values for {name}.")
        mapped = score_grid(scores, study)
        with rasterio.open(out / f"{name}_score.tif", "w", **profile) as dst:
            dst.write(mapped, 1)
            dst.update_tags(
                description="Exploratory relative model score, not a calibrated deposit probability",
                training="Full labelled dataset; known deposits and proxy-negative drillholes",
                geochemistry="Full-survey isotropic IDW; missing values imputed",
            )
        joblib.dump(model, out / f"{name}_model.joblib")
        image = ax.imshow(
            np.ma.masked_where(~study, mapped), extent=(bounds.left, bounds.right, bounds.bottom, bounds.top),
            origin="upper", cmap="viridis", vmin=0, vmax=1, interpolation="nearest",
        )
        ax.scatter(coords[labels == 1, 0], coords[labels == 1, 1], s=18, marker="*",
                   facecolors="white", edgecolors="black", linewidths=0.4, label="Known VMS (training)")
        ax.set_title("Random Forest" if name == "random_forest" else "XGBoost")
        ax.set_xlabel("Easting (m)")
        ax.set_ylabel("Northing (m)")
        ax.ticklabel_format(useOffset=False, style="plain")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(axis="x", labelsize=8, labelrotation=20)
        ax.legend(loc="lower left", fontsize=8)
        fig.colorbar(image, ax=ax, shrink=0.75, label="Relative model score (not probability)")
        map_summary.append({
            "model": name, "study_cells": int(study.sum()), "min_score": float(scores.min()),
            "median_score": float(np.median(scores)), "max_score": float(scores.max()),
        })
    element_label = "11 core elements" if args.geochemistry == "core11" else "17 elements"
    fig.suptitle(f"Preliminary {element_label} prospectivity scores — not independent validation")
    fig.savefig(out / "preliminary_maps.png", dpi=180)
    plt.close(fig)

    geo_cols = [i for i, name in enumerate(names) if name.startswith("geochem_")]
    missing = np.isnan(grid_features[:, geo_cols]).sum(axis=1)
    missing_grid = np.full(study.shape, 255, dtype=np.uint8)
    missing_grid[study] = missing
    coverage_profile = reference.copy()
    coverage_profile.update(driver="GTiff", count=1, dtype="uint8", nodata=255, compress="deflate")
    with rasterio.open(out / "missing_geochemistry_count.tif", "w", **coverage_profile) as dst:
        dst.write(missing_grid, 1)
        dst.update_tags(description=f"Count of {len(geo_cols)} missing geochemical predictors imputed by the model")
    if args.geochemistry == "core11":
        primary_metrics.to_csv(out / "primary_fold_metrics.csv", index=False)
        primary_predictions.to_csv(out / "primary_fold_predictions.csv", index=False)
        primary_tuning.to_csv(out / "primary_fold_inner_tuning.csv", index=False)
    pd.DataFrame(tuned).to_csv(out / "tuning_fold_metrics.csv", index=False)
    pd.DataFrame({"point_id": frame["point_id"], "tuning_fold": inner}).to_csv(
        out / "tuning_fold_assignments.csv", index=False
    )
    pd.DataFrame(map_summary).to_csv(out / "map_summary.csv", index=False)
    metadata = {
        "status": "preliminary exploratory map; not an independent validation",
        "score_interpretation": "relative model score, not calibrated deposit probability",
        "training_positives": int((labels == 1).sum()),
        "training_proxy_negatives": int((labels == 0).sum()),
        "features": names, "seed": RANDOM_STATE, "models": model_info,
        "geochemistry_selection": args.geochemistry, "geochemical_feature_count": len(geo_cols),
        "tuning": "mean ROC-AUC over four coordinate-only, 5 km cluster-preserving folds",
        "geochemistry": "full-survey isotropic IDW and globally fitted CLR-PCA/FA; median imputation",
        "study_cells": int(study.sum()),
        "cells_with_any_missing_geochemistry": int((missing > 0).sum()),
        "cells_with_no_geochemistry": int((missing == len(geo_cols)).sum()),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    print(f"\nSaved preliminary maps to {out}")


if __name__ == "__main__":
    main()
