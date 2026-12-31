"""Compare held-out deposit capture for nested scenario models."""

from __future__ import annotations

import json
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol, xy

from build_dataset import FEATURE_RASTERS
from build_preliminary_maps import read_predictors, select_features
from compare_negative_strategies import easting_quantile_folds
from nested_negative_scenario_tuning import (
    EASTING_OUT_DIR,
    PRIMARY_OUT_DIR,
    scenario_training_data,
)
from nested_spatial_tuning import PARAMETERS, tuned_model
from assess_success_rates import area_capture

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))
from config import DATASET_DIR, RANDOM_STATE, ROOT, SPATIAL_CV_BUFFER_M, STUDY_MASK_100M
from spatial_cv import buffered_training_mask


PRIMARY_DIR = ROOT / "outputs" / "preliminary_prospectivity_maps_core11"
CAPTURE_DIR = ROOT / "outputs" / "nested_model_comparison" / "success_rates"
ADDITIONAL_DIRS = {
    "spatial": ROOT / "outputs" / "nested_scenarios_2_4_spatial_core11",
    "easting": ROOT / "outputs" / "nested_scenarios_2_4_easting_core11",
}
AREA_CUTOFFS = np.array([10, 20, 30])
ALL_CUTOFFS = np.arange(1, 101)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-scenarios", action="store_true")
    args = parser.parse_args()
    capture_dir = (
        CAPTURE_DIR.parent / "success_rates_all_scenarios"
        if args.all_scenarios else CAPTURE_DIR
    )
    specs = select_features(FEATURE_RASTERS, "core11")
    names = [name for name, _ in specs]
    frame = pd.read_parquet(DATASET_DIR / "labelled_feature_matrix.parquet")
    coords = frame[["x", "y"]].to_numpy(dtype=float)
    labels = frame["label"].to_numpy(dtype=int)
    features = frame[names].to_numpy(dtype=np.float32)
    if (frame["point_id"].duplicated().any() or set(labels) != {0, 1}
            or not np.isfinite(coords).all() or np.isinf(features).any()):
        raise ValueError("Invalid labelled dataset for held-out capture assessment.")

    with rasterio.open(STUDY_MASK_100M) as src:
        mask_values = src.read(1)
        if not np.isin(mask_values, [0, 1]).all():
            raise ValueError("Study mask must consist only of zeros and ones.")
        study = mask_values == 1
        profile = src.profile.copy()
        rr, cc = rowcol(src.transform, coords[:, 0], coords[:, 1])
        rr, cc = np.asarray(rr), np.asarray(cc)
    if (not study.any() or ((rr < 0) | (rr >= study.shape[0])
                            | (cc < 0) | (cc >= study.shape[1])).any()
            or not study[rr, cc].all()):
        raise ValueError("A labelled location lies outside the study mask.")
    grid = read_predictors(specs, study, profile)
    flat = np.flatnonzero(study)
    label_indices = np.searchsorted(flat, np.ravel_multi_index((rr, cc), study.shape))
    if not np.array_equal(grid[label_indices], features, equal_nan=True):
        raise ValueError("Study-grid predictors do not reproduce the labelled features.")

    rows, cols = np.nonzero(study)
    grid_x, grid_y = xy(profile["transform"], rows, cols, offset="center")
    grid_coords = np.column_stack((grid_x, grid_y))
    easting_folds, boundaries = easting_quantile_folds(coords[:, 0])
    grid_folds = np.searchsorted(boundaries, grid_coords[:, 0], side="left")

    records = []
    cases = (
        [("primary", "spatial", None, PRIMARY_DIR),
         ("scenario3_spatial", "spatial", "scenario3", PRIMARY_OUT_DIR)]
        + [(f"scenario{n}_{scheme}", scheme, f"scenario{n}",
            (EASTING_OUT_DIR if n in (1, 3) else ADDITIONAL_DIRS[scheme]))
           for scheme in ("spatial", "easting") for n in (1, 2, 3, 4)
           if (scheme, n) not in (("spatial", 1), ("spatial", 3))]
        if args.all_scenarios else
        [("primary", "spatial", None, PRIMARY_DIR),
         ("scenario1_easting", "easting", "scenario1", EASTING_OUT_DIR),
         ("scenario3_easting", "easting", "scenario3", EASTING_OUT_DIR)]
    )
    for case, scheme, scenario, source_dir in cases:
        is_primary = scenario is None
        is_spatial = scheme == "spatial"
        folds = frame["spatial_fold"].to_numpy() if is_spatial else easting_folds
        metric_source = pd.read_csv(source_dir / (
            "primary_fold_metrics.csv" if is_primary else "outer_fold_metrics.csv"
        ))
        prediction_source = pd.read_csv(source_dir / (
            "primary_fold_predictions.csv" if is_primary else "outer_predictions.csv"
        ))

        for model_name in PARAMETERS:
            for fold in range(5):
                validation = folds == fold
                training = (
                    buffered_training_mask(coords, folds, fold, SPATIAL_CV_BUFFER_M)
                    if is_spatial else ~validation
                )
                if (set(labels[validation]) != {0, 1}
                        or set(labels[training]) != {0, 1}
                        or (is_spatial and np.any(~validation & ~training))):
                    raise ValueError(f"Invalid outer fold {case} {fold}.")

                metric_mask = (
                    (metric_source.model == model_name)
                    & (metric_source.outer_fold == fold)
                )
                if not is_primary:
                    metric_mask &= metric_source.scenario == scenario
                metric_rows = metric_source.loc[metric_mask]
                if len(metric_rows) != 1:
                    raise ValueError(f"Missing or duplicate tuned model record for {case} {model_name} fold {fold}.")
                params = json.loads(metric_rows.iloc[0]["parameters"])
                parameter_id = int(metric_rows.iloc[0]["best_parameter_id"])
                if not 0 <= parameter_id < len(PARAMETERS[model_name]) \
                        or params != PARAMETERS[model_name][parameter_id]:
                    raise ValueError(f"Saved tuning settings are invalid for {case} {model_name} fold {fold}.")

                if is_primary:
                    train_x, train_y = features[training], labels[training]
                else:
                    train_x, train_y, _, _ = scenario_training_data(
                        scenario, features, labels, training, grid, grid_coords,
                        label_indices, coords[validation], RANDOM_STATE + fold,
                        grid_folds != fold if not is_spatial else None,
                    )
                model = tuned_model(model_name, params, RANDOM_STATE + fold, train_y)
                model.fit(train_x, train_y)
                grid_scores = model.predict_proba(grid)[:, 1].astype(np.float32)
                point_scores = model.predict_proba(features[validation])[:, 1]
                point_grid_scores = grid_scores[label_indices[validation]]
                if not np.allclose(point_scores, point_grid_scores, rtol=0, atol=1e-7):
                    raise ValueError(f"Grid and held-out predictions disagree for {case} {model_name} fold {fold}.")

                prior_mask = (
                    (prediction_source.model == model_name)
                    & (prediction_source.outer_fold == fold)
                )
                if not is_primary:
                    prior_mask &= prediction_source.scenario == scenario
                prior = prediction_source.loc[prior_mask].set_index("point_id")
                point_ids = frame.loc[validation, "point_id"]
                if len(prior) != int(validation.sum()) or prior.index.duplicated().any():
                    raise ValueError(f"Saved outer predictions are invalid for {case} {model_name} fold {fold}.")
                prior = prior.loc[point_ids]
                if (not np.array_equal(prior.label.to_numpy(), labels[validation])
                        or not np.allclose(prior.score.to_numpy(), point_scores, rtol=0, atol=1e-7)):
                    raise ValueError(f"Rebuilt held-out predictions disagree for {case} {model_name} fold {fold}.")

                capture = area_capture(
                    grid_scores, point_grid_scores, labels[validation], ALL_CUTOFFS,
                )
                capture.insert(0, "fold", fold)
                capture.insert(0, "case", case)
                capture.insert(0, "model", model_name)
                records.append(capture)
            print(f"Completed capture assessment {case} {model_name}", flush=True)

    by_fold = pd.concat(records, ignore_index=True)
    summary = by_fold.groupby(["case", "model", "nominal_area_pct"], as_index=False).agg(
        actual_area_pct=("actual_area_pct", "mean"),
        deposits_captured=("tp", "sum"),
        deposits_missed=("fn", "sum"),
        fold_capture_min=("sensitivity", "min"),
        fold_capture_max=("sensitivity", "max"),
    )
    summary["deposits_total"] = summary["deposits_captured"] + summary["deposits_missed"]
    summary["capture_pct"] = (
        100 * summary["deposits_captured"] / summary["deposits_total"]
    )
    summary["fold_capture_min_pct"] = 100 * summary["fold_capture_min"]
    summary["fold_capture_max_pct"] = 100 * summary["fold_capture_max"]
    at_cutoffs = summary[summary.nominal_area_pct.isin(AREA_CUTOFFS)].copy()

    existing_primary = pd.read_csv(
        ROOT / "outputs" / "core11_success_assessment" / "held_out_capture_curve.csv",
    )
    for model_name in PARAMETERS:
        for percentage in AREA_CUTOFFS:
            row = at_cutoffs[
                (at_cutoffs.case == "primary")
                & (at_cutoffs.model == model_name)
                & (at_cutoffs.nominal_area_pct == percentage)
            ]
            expected = existing_primary[
                (existing_primary.model == model_name)
                & (existing_primary.nominal_area_pct == percentage)
            ]
            if (len(row) != 1 or len(expected) != 1
                    or int(row.iloc[0].deposits_captured) != int(expected.iloc[0].tp)
                    or int(row.iloc[0].deposits_missed) != int(expected.iloc[0].fn)):
                raise ValueError(f"Primary capture does not reproduce the saved assessment: {model_name}, {percentage}%.")

    metadata = {
        "assessment": "Held-out deposit capture for nested scenario models",
        "thresholds": "Per outer-fold model, quantiles are computed over all study-grid cells; ties are included.",
        "aggregation": "Deposit counts are summed across the five disjoint validation folds; capture is pooled TP divided by 45 deposits.",
        "case_naming": "The primary case is Scenario 1 under primary spatial folds.",
        "area": "Actual selected area is averaged across five fold-specific whole-grid models.",
        "interpretation": "These are internal fold-specific ranking/capture estimates, not independent discovery rates.",
        "easting_caveat": "The easting outer folds do not enforce a 5 km separation between reviewed training and validation labels.",
        "generated_negatives": "Generated negatives are reselected using training deposits only; candidates exclude validation buffers and, for easting folds, the held-out band.",
    }
    capture_dir.mkdir(parents=True, exist_ok=True)
    by_fold.to_csv(capture_dir / "held_out_capture_by_fold.csv", index=False)
    summary.to_csv(capture_dir / "held_out_capture_summary.csv", index=False)
    at_cutoffs.to_csv(capture_dir / "held_out_capture_at_10_20_30.csv", index=False)
    (capture_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8",
    )
    print(at_cutoffs[[
        "case", "model", "nominal_area_pct", "actual_area_pct",
        "deposits_captured", "deposits_total", "capture_pct",
        "fold_capture_min_pct", "fold_capture_max_pct",
    ]].round(3).to_string(index=False))
    print(f"\nSaved held-out capture comparison to {capture_dir}")


if __name__ == "__main__":
    main()
