"""Build fixed-model full-data maps for reviewed and Mahalanobis negatives."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol, xy

from build_dataset import FEATURE_RASTERS
from build_preliminary_maps import read_predictors, score_grid, select_features
from compare_negative_strategies import eligible_cells, mahalanobis_candidates, sample_candidates
from negative_label_sensitivity import make_model

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))
from config import DATASET_DIR, NODATA_VALUE, RANDOM_STATE, ROOT, SPATIAL_CV_BUFFER_M, STUDY_MASK_100M


def main() -> None:
    specs = select_features(FEATURE_RASTERS, "core11")
    names = [name for name, _ in specs]
    manifest = pd.read_csv(DATASET_DIR / "feature_names.csv", header=None)[0].tolist()
    if manifest != [name for name, _ in FEATURE_RASTERS]:
        raise ValueError("Feature manifest does not match canonical raster order.")
    frame = pd.read_parquet(DATASET_DIR / "labelled_feature_matrix.parquet")
    coords = frame[["x", "y"]].to_numpy(dtype=float)
    labels = frame["label"].to_numpy()
    training = frame[names].to_numpy(dtype=np.float32)
    if (frame["point_id"].duplicated().any() or set(labels) != {0, 1}
            or not np.isfinite(coords).all() or np.isinf(training).any()):
        raise ValueError("Invalid training labels, coordinates, feature values, or point IDs.")

    with rasterio.open(STUDY_MASK_100M) as src:
        mask_values = src.read(1)
        if not np.isin(mask_values, [0, 1]).all():
            raise ValueError("Study mask must consist only of zeros and ones.")
        study = mask_values == 1
        profile = src.profile.copy()
        bounds = src.bounds
        rr, cc = rowcol(src.transform, coords[:, 0], coords[:, 1])
        rr, cc = np.asarray(rr), np.asarray(cc)
    if (not study.any() or ((rr < 0) | (rr >= study.shape[0])
                            | (cc < 0) | (cc >= study.shape[1])).any()
            or not study[rr, cc].all()):
        raise ValueError("Empty study mask or label outside the study mask.")
    grid = read_predictors(specs, study, profile)
    flat = np.flatnonzero(study)
    label_indices = np.searchsorted(flat, np.ravel_multi_index((rr, cc), study.shape))
    if not np.array_equal(grid[label_indices], training, equal_nan=True):
        raise ValueError("Current rasters do not reproduce the labelled features.")

    rows, cols = np.nonzero(study)
    xs, ys = xy(profile["transform"], rows, cols, offset="center")
    grid_coords = np.column_stack((xs, ys))
    eligible, _ = eligible_cells(grid_coords, label_indices, np.empty((0, 2)), SPATIAL_CV_BUFFER_M)
    candidates, distances, selection_info = mahalanobis_candidates(grid, eligible, training[labels == 1])
    n_positive = int((labels == 1).sum())
    n_negative = int((labels == 0).sum())
    chosen = sample_candidates(candidates, n_negative, RANDOM_STATE)
    if not np.isfinite(grid[chosen]).all():
        raise ValueError("Mahalanobis-selected cells must have complete predictors.")

    out = ROOT / "outputs" / "scenario1_scenario3_fixed_maps_core11"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "row": rows[chosen], "col": cols[chosen], "x": grid_coords[chosen, 0],
        "y": grid_coords[chosen, 1], "mahalanobis_distance": distances[chosen],
    }).to_csv(out / "scenario3_selected_cells.csv", index=False)
    sets = {
        "scenario1": (training, labels),
        "scenario3": (
            np.concatenate((training[labels == 1], grid[chosen])),
            np.concatenate((np.ones(n_positive, dtype=int), np.zeros(n_negative, dtype=int))),
        ),
    }
    profile.update(driver="GTiff", count=1, dtype="float32", nodata=NODATA_VALUE, compress="deflate")
    summaries = []
    for scenario, (train_X, train_y) in sets.items():
        for model_name, model_label in (("random_forest", "Random Forest"), ("xgboost", "XGBoost")):
            model = make_model(model_name, RANDOM_STATE, n_negative, n_positive)
            model.fit(train_X, train_y)
            scores = model.predict_proba(grid)[:, 1]
            if not np.allclose(scores[label_indices], model.predict_proba(training)[:, 1], rtol=0, atol=1e-7):
                raise ValueError(f"Label and grid predictions disagree for {scenario} {model_name}.")
            mapped = score_grid(scores, study)
            stem = f"{scenario}_{model_name}"
            with rasterio.open(out / f"{stem}.tif", "w", **profile) as dst:
                dst.write(mapped, 1)
                dst.update_tags(
                    description="Exploratory relative model score; not a calibrated deposit probability",
                    scenario=scenario, model=model_name,
                    training=(f"{n_positive} deposits and {n_negative} reviewed drillholes"
                              if scenario == "scenario1" else
                              f"{n_positive} deposits and {n_negative} complete-case Mahalanobis-selected grid cells"),
                    validation="Full-data fit; not independently validated; fold assignment does not define this map",
                )
            fig, ax = plt.subplots(figsize=(8, 8), constrained_layout=True)
            image = ax.imshow(
                np.ma.masked_where(~study, mapped),
                extent=(bounds.left, bounds.right, bounds.bottom, bounds.top),
                origin="upper", cmap="viridis", vmin=0, vmax=1, interpolation="nearest",
            )
            ax.scatter(coords[labels == 1, 0], coords[labels == 1, 1], s=18, marker="*",
                       facecolors="white", edgecolors="black", linewidths=0.4,
                       label="Known deposits (training)")
            scenario_label = scenario.replace("scenario", "Scenario ")
            ax.set_title(f"{scenario_label} - {model_label}\nFull-data fixed model; not independent validation")
            ax.set_xlabel("Easting (m)")
            ax.set_ylabel("Northing (m)")
            ax.ticklabel_format(useOffset=False, style="plain")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.tick_params(axis="x", labelsize=8, labelrotation=20)
            ax.legend(loc="lower left", fontsize=8)
            fig.colorbar(image, ax=ax, shrink=0.75, label="Relative score (not calibrated probability)")
            fig.savefig(out / f"{stem}.png", dpi=180)
            plt.close(fig)
            summaries.append({
                "scenario": scenario, "model": model_name, "study_cells": int(study.sum()),
                "min_score": float(scores.min()), "median_score": float(np.median(scores)),
                "max_score": float(scores.max()),
            })
            print(f"Saved {stem}", flush=True)

    pd.DataFrame(summaries).to_csv(out / "map_summary.csv", index=False)
    metadata = {
        "description": "Exploratory full-data fixed-model maps for Scenarios 1 and 3",
        "validation": "Not independent validation; easting-quantile folds evaluate models but do not define full-data maps.",
        "score_interpretation": "Relative uncalibrated model scores; do not treat as deposit probabilities.",
        "models": "Fixed untuned models from negative_label_sensitivity.make_model; training-only median imputation.",
        "features": names, "seed": RANDOM_STATE, "training_positives": n_positive,
        "scenario1_negatives": f"{n_negative} reviewed drillholes",
        "scenario3_negatives": f"{n_negative} complete-case Mahalanobis-selected grid cells",
        "scenario3_selection": selection_info,
        "scenario3_selection_method": (
            "All labelled cells excluded; standardize complete eligible study cells; Ledoit-Wolf centre "
            "and covariance fitted to complete deposits; sample from highest-distance 10%, ties included."
        ),
        "limitations": (
            "One generated-negative sample, not the ten fold-specific selections. "
            "Complete-case selection excludes some study cells. Geochemistry uses the full survey. "
            "Training deposits on maps are not independent validation."
        ),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved fixed-model maps to {out}")


if __name__ == "__main__":
    main()
