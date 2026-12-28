"""Compare apparent and spatially held-out core-model deposit capture."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol
from sklearn.metrics import average_precision_score, roc_auc_score

from build_dataset import FEATURE_RASTERS
from build_preliminary_maps import read_predictors, select_features
from nested_spatial_tuning import PARAMETERS, tuned_model

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))
from config import DATASET_DIR, RANDOM_STATE, ROOT, SPATIAL_CV_BUFFER_M, STUDY_MASK_100M
from spatial_cv import buffered_training_mask


def area_capture(
    grid_scores: np.ndarray, point_scores: np.ndarray, labels: np.ndarray, percentages: np.ndarray,
) -> pd.DataFrame:
    """Evaluate point labels against quantile thresholds over all study cells."""
    if (grid_scores.ndim != 1 or point_scores.ndim != 1 or labels.ndim != 1
            or len(point_scores) != len(labels) or not len(grid_scores) or not len(labels)
            or not np.isfinite(grid_scores).all() or not np.isfinite(point_scores).all()
            or not set(labels).issubset({0, 1}) or not np.isfinite(percentages).all()
            or (percentages <= 0).any() or (percentages > 100).any()):
        raise ValueError("Expected finite scores, binary labels, and area percentages in (0, 100].")
    cuts = np.quantile(grid_scores, 1 - percentages / 100)
    sorted_scores = np.sort(grid_scores)
    selected_cells = len(grid_scores) - np.searchsorted(sorted_scores, cuts, side="left")
    rows = []
    for pct, cut, count in zip(percentages, cuts, selected_cells):
        selected = point_scores >= cut
        tp = int(((labels == 1) & selected).sum())
        fn = int(((labels == 1) & ~selected).sum())
        fp = int(((labels == 0) & selected).sum())
        tn = int(((labels == 0) & ~selected).sum())
        rows.append({
            "nominal_area_pct": int(pct), "score_cutoff": float(cut),
            "selected_cells": int(count), "actual_area_pct": 100 * count / len(grid_scores),
            "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
            "specificity": tn / (tn + fp) if tn + fp else np.nan,
            "precision": tp / (tp + fp) if tp + fp else np.nan,
        })
    return pd.DataFrame(rows)


def main() -> None:
    model_dir = ROOT / "outputs" / "preliminary_prospectivity_maps_core11"
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    specs = select_features(FEATURE_RASTERS, "core11")
    names = [name for name, _ in specs]
    if metadata.get("geochemistry_selection") != "core11" or metadata["features"] != names:
        raise ValueError("Saved model metadata does not match the core feature manifest.")
    frame = pd.read_parquet(DATASET_DIR / "labelled_feature_matrix.parquet")
    labels = frame["label"].to_numpy()
    folds = frame["spatial_fold"].to_numpy()
    coords = frame[["x", "y"]].to_numpy(dtype=float)
    X = frame[names].to_numpy(dtype=float)
    if (frame["point_id"].duplicated().any() or set(labels) != {0, 1}
            or set(folds) != set(range(5)) or not np.isfinite(coords).all() or np.isinf(X).any()):
        raise ValueError("Invalid labels, folds, coordinates, feature values, or point IDs.")
    with rasterio.open(STUDY_MASK_100M) as src:
        study = src.read(1) == 1
        profile = src.profile.copy()
        rr, cc = rowcol(src.transform, coords[:, 0], coords[:, 1])
        rr, cc = np.asarray(rr), np.asarray(cc)
    if ((rr < 0) | (rr >= study.shape[0]) | (cc < 0) | (cc >= study.shape[1])).any() or not study[rr, cc].all():
        raise ValueError("A label lies outside the study mask.")
    grid_X = read_predictors(specs, study, profile)
    indices = np.searchsorted(np.flatnonzero(study), np.ravel_multi_index((rr, cc), study.shape))
    if not np.array_equal(grid_X[indices], X, equal_nan=True):
        raise ValueError("The current rasters do not reproduce the training features.")
    previous_metrics = pd.read_csv(model_dir / "primary_fold_metrics.csv")
    previous_predictions = pd.read_csv(model_dir / "primary_fold_predictions.csv")
    percentages = np.arange(1, 101)
    curve_parts, point_parts, auc_rows = [], [], []

    for name in PARAMETERS:
        with rasterio.open(model_dir / f"{name}_score.tif") as src:
            if (src.shape != study.shape or src.transform != profile["transform"] or src.crs != profile["crs"]):
                raise ValueError(f"{name} map does not match the study grid.")
            raster = src.read(1)
            if src.nodata is None or (raster[~study] != src.nodata).any() or (raster[study] == src.nodata).any():
                raise ValueError(f"{name} map does not match the study mask.")
            grid_scores = raster[study]
        model = joblib.load(model_dir / f"{name}_model.joblib")
        apparent = model.predict_proba(X)[:, 1]
        if not np.allclose(grid_scores[indices], apparent, rtol=0, atol=1e-7):
            raise ValueError(f"{name} map and saved model disagree at training points.")
        table = area_capture(grid_scores, grid_scores[indices], labels, percentages)
        table.insert(0, "fold", -1)
        table.insert(0, "model", name)
        table.insert(0, "assessment", "apparent")
        curve_parts.append(table)
        auc_rows.append({
            "assessment": "apparent", "model": name, "fold": -1,
            "positives": int((labels == 1).sum()), "proxy_negatives": int((labels == 0).sum()),
            "roc_auc": roc_auc_score(labels, apparent),
            "average_precision": average_precision_score(labels, apparent),
        })

        for fold in range(5):
            val = folds == fold
            train = buffered_training_mask(coords, folds, fold, SPATIAL_CV_BUFFER_M)
            if set(labels[train]) != {0, 1} or set(labels[val]) != {0, 1} or np.any(~val & ~train):
                raise ValueError(f"Invalid spatial split for fold {fold}.")
            row = previous_metrics[(previous_metrics["model"] == name) & (previous_metrics["outer_fold"] == fold)]
            if len(row) != 1:
                raise ValueError(f"Missing or duplicate saved tuning result: {name}, {fold}.")
            params = json.loads(row.iloc[0]["parameters"])
            param_id = int(row.iloc[0]["best_parameter_id"])
            if not 0 <= param_id < len(PARAMETERS[name]) or params != PARAMETERS[name][param_id]:
                raise ValueError(f"Saved tuning parameters disagree with the tuning grid: {name}, {fold}.")
            model = tuned_model(name, params, RANDOM_STATE + fold, labels[train])
            model.fit(X[train], labels[train])
            predictions = model.predict_proba(X[val])[:, 1]
            prior = previous_predictions[
                (previous_predictions["model"] == name) & (previous_predictions["outer_fold"] == fold)
            ].set_index("point_id")
            if len(prior) != int(val.sum()) or prior.index.duplicated().any():
                raise ValueError(f"Saved held-out predictions are invalid: {name}, {fold}.")
            prior = prior.loc[frame.loc[val, "point_id"]]
            if (not np.array_equal(prior["label"].to_numpy(), labels[val])
                    or not np.allclose(predictions, prior["score"], rtol=0, atol=1e-7)):
                raise ValueError(f"Rebuilt held-out predictions do not match previous results: {name}, {fold}.")
            grid_scores = model.predict_proba(grid_X)[:, 1].astype(np.float32)
            if not np.allclose(grid_scores[indices[val]], predictions, rtol=0, atol=1e-7):
                raise ValueError(f"Mapped and held-out predictions disagree: {name}, {fold}.")
            table = area_capture(grid_scores, grid_scores[indices[val]], labels[val], percentages)
            table.insert(0, "fold", fold)
            table.insert(0, "model", name)
            table.insert(0, "assessment", "spatial_held_out")
            curve_parts.append(table)
            auc_rows.append({
                "assessment": "spatial_held_out", "model": name, "fold": fold,
                "positives": int((labels[val] == 1).sum()), "proxy_negatives": int((labels[val] == 0).sum()),
                "roc_auc": roc_auc_score(labels[val], predictions),
                "average_precision": average_precision_score(labels[val], predictions),
            })
            points = frame.loc[val, ["point_id", "label"]].copy()
            points.insert(0, "fold", fold)
            points.insert(0, "model", name)
            points["score"] = grid_scores[indices[val]]
            point_parts.append(points)
            print(f"Completed {name} spatial fold {fold}", flush=True)

    curves = pd.concat(curve_parts, ignore_index=True)
    apparent_curves = curves[curves["assessment"] == "apparent"].copy()
    heldout = curves[curves["assessment"] == "spatial_held_out"]
    pooled = heldout.groupby(["model", "nominal_area_pct"], as_index=False).agg(
        actual_area_pct=("actual_area_pct", "mean"), tp=("tp", "sum"), fn=("fn", "sum"),
        fp=("fp", "sum"), tn=("tn", "sum"),
    )
    pooled["sensitivity"] = pooled["tp"] / (pooled["tp"] + pooled["fn"])
    pooled["specificity"] = pooled["tn"] / (pooled["tn"] + pooled["fp"])
    pooled["precision"] = pooled["tp"] / (pooled["tp"] + pooled["fp"]).replace(0, np.nan)
    auc = pd.DataFrame(auc_rows)
    out = ROOT / "outputs" / "core11_success_assessment"
    out.mkdir(parents=True, exist_ok=True)
    curves.to_csv(out / "capture_by_fold.csv", index=False)
    apparent_curves.to_csv(out / "apparent_capture_curve.csv", index=False)
    pooled.to_csv(out / "held_out_capture_curve.csv", index=False)
    pd.concat(point_parts, ignore_index=True).to_csv(out / "held_out_point_scores.csv", index=False)
    auc.to_csv(out / "auc_by_fold.csv", index=False)
    comparison = pd.concat([
        apparent_curves[apparent_curves.nominal_area_pct.isin([10, 20, 30])][
            ["assessment", "model", "nominal_area_pct", "actual_area_pct", "tp", "fn", "fp", "tn",
             "sensitivity", "specificity", "precision"]],
        pooled[pooled.nominal_area_pct.isin([10, 20, 30])].assign(assessment="spatial_held_out"),
    ], ignore_index=True)
    comparison.to_csv(out / "classification_at_area_cutoffs.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True, constrained_layout=True)
    for ax, name in zip(axes, PARAMETERS):
        a = apparent_curves[apparent_curves.model == name]
        h = pooled[pooled.model == name]
        ax.plot(a.actual_area_pct, 100 * a.sensitivity, label="Apparent: training deposits")
        ax.plot(h.actual_area_pct, 100 * h.sensitivity, label="Spatially held out")
        ax.plot([0, 100], [0, 100], color="grey", linestyle="--", label="Area reference")
        ax.set_title("Random Forest" if name == "random_forest" else "XGBoost")
        ax.set_xlabel("Study area selected (%)")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Known deposits captured (%)")
    fig.suptitle("Core-feature deposit capture: apparent versus spatially held out")
    fig.savefig(out / "capture_curves.png", dpi=180)
    plt.close(fig)
    details = {
        "study": "45 known VMS deposits and 83 proxy-negative drillholes; 45 core-based predictors",
        "apparent": "All labels trained the final model; performance is resubstitution, not validation.",
        "held_out": "Five existing outer folds; each fold model was tuned on the other folds and ranks the entire study grid.",
        "threshold": "Each model's whole-study grid quantile; ties included. Spatial folds use five distinct model-specific cutoffs.",
        "aggregation": "Held-out counts summed across disjoint labelled folds; actual area is the mean of five full-grid area fractions, not area of one combined map.",
        "precision": "Proportion of selected labelled locations that are known deposits; not regional predictive value.",
        "caveats": "Previously inspected folds, proxy negatives, full-survey geochemical interpolation and globally fitted PCA/FA; no external validation.",
    }
    (out / "metadata.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    print(comparison.round(4).to_string(index=False))
    print("\nROC-AUC and average precision:")
    print(auc.groupby(["assessment", "model"])[["roc_auc", "average_precision"]].mean().round(4).to_string())
    print(f"\nSaved success assessment to {out}")


if __name__ == "__main__":
    main()
