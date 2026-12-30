"""Compare reviewed drillholes with dissimilarity-based proxy negatives."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol, xy
from scipy.spatial import cKDTree
from sklearn.covariance import LedoitWolf
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from assess_success_rates import area_capture
from build_dataset import FEATURE_RASTERS
from build_preliminary_maps import read_predictors, score_grid, select_features
from negative_label_sensitivity import make_model

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))
from config import (
    DATASET_DIR, GEOLOGY_FEATURES_DIR, NODATA_VALUE, RANDOM_STATE, ROOT,
    SPATIAL_CV_BUFFER_M, STUDY_MASK_100M,
)
from spatial_cv import buffered_training_mask


N_REPEATS = 10
LOWER_QUANTILE = 0.10
AREA_CUTOFFS = np.array([10, 20, 30])
OUT_DIR = ROOT / "outputs" / "negative_strategy_scenario2_core11"
SCENARIO3_OUT_DIR = ROOT / "outputs" / "negative_strategy_scenario3_core11"
SCENARIO4_OUT_DIR = ROOT / "outputs" / "negative_strategy_scenario4_core11"


def easting_quantile_folds(eastings: np.ndarray, n_folds: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Assign easting quantile bands without splitting tied coordinates."""
    eastings = np.asarray(eastings, dtype=float)
    if eastings.ndim != 1 or len(eastings) < n_folds or n_folds < 2 or not np.isfinite(eastings).all():
        raise ValueError("Need finite easting coordinates for at least two nonempty folds.")
    boundaries = np.quantile(eastings, np.arange(1, n_folds) / n_folds)
    folds = np.searchsorted(boundaries, eastings, side="left")
    if len(np.unique(boundaries)) != n_folds - 1 or len(np.unique(folds)) != n_folds:
        raise ValueError("Easting quantiles cannot produce the requested nonempty folds without splitting ties.")
    return folds, boundaries


def eligible_cells(
    grid_coords: np.ndarray,
    label_indices: np.ndarray,
    validation_coords: np.ndarray,
    buffer_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exclude labelled cells and the validation-point buffer."""
    if (grid_coords.ndim != 2 or grid_coords.shape[1] != 2
            or validation_coords.ndim != 2 or validation_coords.shape[1] != 2
            or not np.isfinite(grid_coords).all() or not np.isfinite(validation_coords).all()
            or (label_indices < 0).any() or (label_indices >= len(grid_coords)).any()
            or buffer_m < 0):
        raise ValueError("Invalid grid, labelled-cell indices, validation coordinates or buffer.")
    if len(validation_coords):
        distances = cKDTree(validation_coords).query(grid_coords)[0]
        eligible = distances > buffer_m
    else:
        distances = np.full(len(grid_coords), np.inf)
        eligible = np.ones(len(grid_coords), dtype=bool)
    eligible[label_indices] = False
    return eligible, distances


def dissimilar_candidates(
    grid: np.ndarray,
    eligible: np.ndarray,
    positive: np.ndarray,
    quantile: float = LOWER_QUANTILE,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fit preprocessing on eligible grid cells and find the lowest-similarity cells."""
    if (grid.ndim != 2 or positive.ndim != 2 or grid.shape[1] != positive.shape[1]
            or eligible.shape != (len(grid),) or eligible.dtype != bool or not eligible.any()
            or not len(positive) or not 0 < quantile < 1
            or np.isinf(grid).any() or np.isinf(positive).any()):
        raise ValueError("Invalid grid, eligibility, positive features or quantile.")
    eligible_grid = grid[eligible]
    if np.isnan(eligible_grid).all(axis=0).any():
        raise ValueError("An eligible-grid predictor has no observed values.")
    imputer = SimpleImputer(strategy="median")
    scaler = MinMaxScaler()
    scaled_grid = scaler.fit_transform(imputer.fit_transform(eligible_grid))
    scaled_positive = scaler.transform(imputer.transform(positive))
    positive_norms = np.linalg.norm(scaled_positive, axis=1)
    if (positive_norms == 0).any():
        raise ValueError("A training deposit has an undefined cosine similarity (zero vector).")
    grid_norms = np.linalg.norm(scaled_grid, axis=1)
    nonzero = grid_norms > 0
    if not nonzero.any():
        raise ValueError("No eligible cells have a defined cosine similarity.")
    mean_unit_deposit = (scaled_positive / positive_norms[:, None]).mean(axis=0)
    similarity = np.full(len(grid), np.nan, dtype=np.float64)
    eligible_indices = np.flatnonzero(eligible)
    valid_indices = eligible_indices[nonzero]
    similarity[valid_indices] = (
        scaled_grid[nonzero] @ mean_unit_deposit / grid_norms[nonzero]
    )
    threshold = float(np.quantile(similarity[valid_indices], quantile))
    candidates = valid_indices[similarity[valid_indices] <= threshold]
    diagnostics = {
        "eligible_cells": int(eligible.sum()),
        "eligible_missing_any_pct": float(100 * np.isnan(eligible_grid).any(axis=1).mean()),
        "zero_vector_cells": int((~nonzero).sum()),
        "valid_similarity_cells": int(nonzero.sum()),
        "similarity_threshold": threshold,
        "candidate_cells": len(candidates),
        "candidate_fraction": len(candidates) / int(nonzero.sum()),
        "candidate_missing_any_pct": float(100 * np.isnan(grid[candidates]).any(axis=1).mean()),
    }
    return candidates, similarity, diagnostics


def sample_candidates(candidates: np.ndarray, count: int, seed: int) -> np.ndarray:
    if count <= 0 or len(candidates) < count or len(np.unique(candidates)) != len(candidates):
        raise ValueError("Need enough unique candidate cells for the requested sample.")
    return np.random.default_rng(seed).choice(candidates, size=count, replace=False)


def combine_negative_sources(
    reviewed_X: np.ndarray, reviewed_y: np.ndarray, generated_X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if (reviewed_X.ndim != 2 or generated_X.ndim != 2
            or reviewed_X.shape[1] != generated_X.shape[1]
            or reviewed_y.shape != (len(reviewed_X),) or set(reviewed_y) != {0, 1}
            or not len(generated_X) or np.isinf(reviewed_X).any()
            or not np.isfinite(generated_X).all()):
        raise ValueError("Invalid reviewed labels or complete generated negatives.")
    return (
        np.concatenate((reviewed_X, generated_X)),
        np.concatenate((reviewed_y, np.zeros(len(generated_X), dtype=int))),
    )


def mahalanobis_candidates(
    grid: np.ndarray,
    eligible: np.ndarray,
    positive: np.ndarray,
    quantile: float = 0.90,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Find complete cells with the greatest regularized distance to complete deposits."""
    if (grid.ndim != 2 or positive.ndim != 2 or grid.shape[1] != positive.shape[1]
            or eligible.shape != (len(grid),) or eligible.dtype != bool or not eligible.any()
            or not 0 < quantile < 1 or np.isinf(grid).any() or np.isinf(positive).any()):
        raise ValueError("Invalid grid, eligibility, positive features or quantile.")
    complete_grid = eligible & np.isfinite(grid).all(axis=1)
    complete_positive = positive[np.isfinite(positive).all(axis=1)]
    if complete_grid.sum() < 2 or len(complete_positive) < 2:
        raise ValueError("Need at least two complete eligible cells and complete training deposits.")
    scaler = StandardScaler().fit(grid[complete_grid].astype(np.float64))
    scaled_positive = scaler.transform(complete_positive.astype(np.float64))
    covariance = LedoitWolf().fit(scaled_positive)
    if np.linalg.eigvalsh(covariance.covariance_).min() <= 0:
        raise ValueError("Regularized deposit covariance is not positive definite.")
    scaled_grid = scaler.transform(grid[complete_grid].astype(np.float64))
    squared = covariance.mahalanobis(scaled_grid)
    if not np.isfinite(squared).all() or (squared < -1e-8).any():
        raise ValueError("Mahalanobis distances must be finite and nonnegative.")
    distances = np.full(len(grid), np.nan, dtype=np.float64)
    indices = np.flatnonzero(complete_grid)
    distances[indices] = np.sqrt(np.maximum(squared, 0))
    threshold = float(np.quantile(distances[indices], quantile))
    candidates = indices[distances[indices] >= threshold]
    diagnostics = {
        "eligible_cells": int(eligible.sum()),
        "complete_eligible_cells": int(complete_grid.sum()),
        "eligible_missing_any_pct": float(100 * (eligible & ~complete_grid).sum() / eligible.sum()),
        "training_deposits": len(positive),
        "complete_training_deposits": len(complete_positive),
        "covariance_shrinkage": float(covariance.shrinkage_),
        "distance_threshold": threshold,
        "candidate_cells": len(candidates),
        "candidate_fraction": len(candidates) / int(complete_grid.sum()),
    }
    return candidates, distances, diagnostics


def geological_coverage(
    codes: np.ndarray, complete: np.ndarray, eligible: np.ndarray,
    chosen: np.ndarray, lookup: pd.DataFrame,
) -> pd.DataFrame:
    if (codes.ndim != 1 or complete.shape != codes.shape or eligible.shape != codes.shape
            or complete.dtype != bool or eligible.dtype != bool
            or len(np.unique(chosen)) != len(chosen)
            or (chosen < 0).any() or (chosen >= len(codes)).any()
            or not (eligible[chosen] & complete[chosen]).all()
            or lookup["unit_id"].duplicated().any() or (lookup["unit_id"] == 0).any()):
        raise ValueError("Invalid geology codes, masks, selection or lookup.")
    units = pd.concat([
        pd.DataFrame({"unit_id": [0], "geologic_unit": ["Unmapped"]}),
        lookup[["unit_id", "geologic_unit"]],
    ], ignore_index=True)
    if not np.isin(codes, units["unit_id"]).all():
        raise ValueError("Geology raster contains IDs absent from the unit lookup.")
    selected = np.zeros(len(codes), dtype=bool)
    selected[chosen] = True
    counts = pd.DataFrame({
        "unit_id": codes, "study_cells": 1, "complete_cells": complete,
        "eligible_complete_cells": eligible & complete, "selected_cells": selected,
    }).groupby("unit_id", as_index=False).sum()
    result = units.merge(counts, on="unit_id", how="left").fillna(0)
    result["complete_pct"] = 100 * result["complete_cells"] / result["study_cells"].replace(0, np.nan)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("2", "3", "4"), default="2")
    parser.add_argument("--fold-scheme", choices=("spatial", "easting-quantile"), default="spatial")
    args = parser.parse_args()
    scenario_name = f"scenario{args.scenario}"
    out_dir = {"2": OUT_DIR, "3": SCENARIO3_OUT_DIR, "4": SCENARIO4_OUT_DIR}[args.scenario]
    if args.fold_scheme == "easting-quantile":
        out_dir = ROOT / "outputs" / f"negative_strategy_scenario{args.scenario}_easting_quantile_core11"
    selector = dissimilar_candidates if args.scenario == "2" else mahalanobis_candidates
    score_column = "mean_cosine_similarity" if args.scenario == "2" else "mahalanobis_distance"
    specs = select_features(FEATURE_RASTERS, "core11")
    names = [name for name, _ in specs]
    manifest = pd.read_csv(DATASET_DIR / "feature_names.csv", header=None)[0].tolist()
    if manifest != [name for name, _ in FEATURE_RASTERS]:
        raise ValueError("Feature manifest does not match canonical raster order.")
    frame = pd.read_parquet(DATASET_DIR / "labelled_feature_matrix.parquet")
    coords = frame[["x", "y"]].to_numpy(dtype=float)
    labels = frame["label"].to_numpy()
    boundaries = None
    if args.fold_scheme == "easting-quantile":
        folds, boundaries = easting_quantile_folds(coords[:, 0])
    else:
        folds = frame["spatial_fold"].to_numpy()
    X = frame[names].to_numpy(dtype=np.float32)
    if (frame["point_id"].duplicated().any() or set(labels) != {0, 1}
            or set(folds) != set(range(5)) or not np.isfinite(coords).all() or np.isinf(X).any()):
        raise ValueError("Invalid labels, folds, coordinates, feature values or point IDs.")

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
        raise ValueError("Empty study mask or label outside the study mask.")
    grid = read_predictors(specs, study, profile)
    flat = np.flatnonzero(study)
    label_indices = np.searchsorted(flat, np.ravel_multi_index((rr, cc), study.shape))
    if not np.array_equal(grid[label_indices], X, equal_nan=True):
        raise ValueError("Current rasters do not reproduce the labelled features.")
    rows, cols = np.nonzero(study)
    xs, ys = xy(profile["transform"], rows, cols, offset="center")
    grid_coords = np.column_stack((xs, ys))
    grid_folds = np.searchsorted(boundaries, grid_coords[:, 0], side="left") if boundaries is not None else None

    out_dir.mkdir(parents=True, exist_ok=True)
    if boundaries is not None:
        frame[["point_id", "label", "x", "y", "spatial_fold", "spatial_cluster_5km"]].assign(
            easting_quantile_fold=folds
        ).to_csv(out_dir / "fold_assignments.csv", index=False)
        fold_diagnostics = []
        for fold in range(5):
            val = folds == fold
            train = ~val
            nearest = cKDTree(coords[val]).query(coords[train])[0]
            fold_diagnostics.append({
                "fold": fold, "validation_total": int(val.sum()),
                "validation_positive": int((val & (labels == 1)).sum()),
                "validation_negative": int((val & (labels == 0)).sum()),
                "training_total": int(train.sum()),
                "training_positive": int((train & (labels == 1)).sum()),
                "training_negative": int((train & (labels == 0)).sum()),
                "min_train_validation_distance_m": float(nearest.min()),
                "training_labels_within_5km": int((nearest <= SPATIAL_CV_BUFFER_M).sum()),
            })
        pd.DataFrame(fold_diagnostics).to_csv(out_dir / "fold_diagnostics.csv", index=False)
    metrics, captures, point_scores, selections, diagnostics = [], [], [], [], []
    for fold in range(5):
        val = folds == fold
        train = (~val if boundaries is not None else
                 buffered_training_mask(coords, folds, fold, SPATIAL_CV_BUFFER_M))
        if set(labels[train]) != {0, 1} or set(labels[val]) != {0, 1}:
            raise ValueError(f"Fold {fold} requires both classes in training and validation.")
        positive = train & (labels == 1)
        n_pos = int(positive.sum())
        n_neg = int((train & (labels == 0)).sum())
        eligible, val_distance = eligible_cells(grid_coords, label_indices, coords[val], SPATIAL_CV_BUFFER_M)
        if grid_folds is not None:
            eligible &= grid_folds != fold
        candidates, selection_scores, info = selector(grid, eligible, X[positive])
        diagnostics.append({"fold": fold, **info})
        baseline = {}
        for repeat in range(N_REPEATS):
            seed = RANDOM_STATE + fold * N_REPEATS + repeat
            chosen = sample_candidates(candidates, n_neg, seed)
            for index in chosen:
                selections.append({
                    "fold": fold, "repeat": repeat, "seed": seed,
                    "row": int(rows[index]), "col": int(cols[index]),
                    "x": grid_coords[index, 0], "y": grid_coords[index, 1],
                    score_column: selection_scores[index],
                    "missing_predictors": int(np.isnan(grid[index]).sum()),
                    "nearest_validation_m": val_distance[index],
                })
            for scenario in ("scenario1", scenario_name):
                for model_name in ("random_forest", "xgboost"):
                    if scenario == "scenario1" and repeat:
                        metric, capture, scores = baseline[model_name]
                    else:
                        if scenario == "scenario1":
                            train_X, train_y = X[train], labels[train]
                        elif scenario == "scenario4":
                            train_X, train_y = combine_negative_sources(X[train], labels[train], grid[chosen])
                        else:
                            train_X = np.concatenate((X[positive], grid[chosen]))
                            train_y = np.concatenate((np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)))
                        actual_n_neg = int((train_y == 0).sum())
                        model = make_model(model_name, RANDOM_STATE + fold, actual_n_neg, n_pos)
                        model.fit(train_X, train_y)
                        scores = model.predict_proba(X[val])[:, 1]
                        grid_scores = model.predict_proba(grid)[:, 1]
                        if not np.allclose(scores, grid_scores[label_indices[val]], rtol=0, atol=1e-7):
                            raise ValueError("Label and grid predictions disagree.")
                        metric = {
                            "model": model_name, "fold": fold, "train_positive_n": n_pos,
                            "train_negative_n": actual_n_neg, "validation_positive_n": int((labels[val] == 1).sum()),
                            "validation_negative_n": int((labels[val] == 0).sum()),
                            "roc_auc": roc_auc_score(labels[val], scores),
                            "average_precision": average_precision_score(labels[val], scores),
                        }
                        if args.scenario == "4":
                            metric["train_reviewed_negative_n"] = n_neg
                            metric["train_generated_negative_n"] = n_neg if scenario == "scenario4" else 0
                        capture = area_capture(grid_scores, scores, labels[val], AREA_CUTOFFS)
                        if scenario == "scenario1":
                            baseline[model_name] = (metric, capture, scores)
                    metrics.append({"scenario": scenario, "repeat": repeat, **metric})
                    for record in capture.to_dict("records"):
                        captures.append({"scenario": scenario, "repeat": repeat, "fold": fold,
                                         "model": model_name, **record})
                    for point_id, label, score in zip(frame.loc[val, "point_id"], labels[val], scores):
                        point_scores.append({"scenario": scenario, "repeat": repeat, "fold": fold,
                                             "model": model_name, "point_id": point_id,
                                             "label": int(label), "score": float(score)})
        print(f"Completed scenario comparison fold {fold}", flush=True)

    eligible, _ = eligible_cells(grid_coords, label_indices, np.empty((0, 2)), SPATIAL_CV_BUFFER_M)
    candidates, selection_scores, info = selector(grid, eligible, X[labels == 1])
    diagnostics.append({"fold": "full", **info})
    chosen = sample_candidates(candidates, int((labels == 0).sum()), RANDOM_STATE)
    for index in chosen:
        selections.append({
            "fold": "full", "repeat": 0, "seed": RANDOM_STATE,
            "row": int(rows[index]), "col": int(cols[index]),
            "x": grid_coords[index, 0], "y": grid_coords[index, 1],
            score_column: selection_scores[index],
            "missing_predictors": int(np.isnan(grid[index]).sum()),
            "nearest_validation_m": np.nan,
        })
    if args.scenario in ("3", "4"):
        with rasterio.open(GEOLOGY_FEATURES_DIR / "geol_unit_id.tif") as src:
            if (src.count != 1 or src.shape != study.shape or src.crs != profile["crs"]
                    or src.transform != profile["transform"]):
                raise ValueError("Geology raster grid does not match study mask.")
            geology = src.read(1, masked=True).filled(0)[study]
        coverage = geological_coverage(
            geology, np.isfinite(grid).all(axis=1), eligible, chosen,
            pd.read_csv(GEOLOGY_FEATURES_DIR / "geol_unit_lookup.csv"),
        )
        coverage.to_csv(out_dir / "full_geological_coverage.csv", index=False)
    if args.scenario == "4":
        train_X, train_y = combine_negative_sources(X, labels, grid[chosen])
    else:
        train_X = np.concatenate((X[labels == 1], grid[chosen]))
        train_y = np.concatenate((np.ones(int((labels == 1).sum()), dtype=int),
                                  np.zeros(len(chosen), dtype=int)))
    output_profile = profile.copy()
    output_profile.update(driver="GTiff", count=1, dtype="float32", nodata=NODATA_VALUE, compress="deflate")
    for model_name in ("random_forest", "xgboost"):
        model = make_model(model_name, RANDOM_STATE, int((train_y == 0).sum()), int((labels == 1).sum()))
        model.fit(train_X, train_y)
        score = model.predict_proba(grid)[:, 1]
        with rasterio.open(out_dir / f"{model_name}_full_data_score.tif", "w", **output_profile) as dst:
            dst.write(score_grid(score, study), 1)
            training = ("All known deposits, reviewed drillholes, and Mahalanobis-selected proxy negatives"
                        if args.scenario == "4" else
                        "All known deposits and sampled dissimilarity-based proxy negatives")
            dst.update_tags(description=f"Scenario {args.scenario} relative score; not a calibrated probability",
                            training=training)

    metric_df = pd.DataFrame(metrics)
    baseline_df = metric_df[metric_df.scenario == "scenario1"][
        ["model", "fold", "repeat", "roc_auc", "average_precision"]
    ].rename(columns={"roc_auc": "baseline_roc_auc", "average_precision": "baseline_average_precision"})
    paired = metric_df.merge(baseline_df, on=["model", "fold", "repeat"], validate="many_to_one")
    for metric in ("roc_auc", "average_precision"):
        paired[f"{metric}_change"] = paired[metric] - paired[f"baseline_{metric}"]
    repeat_metrics = paired.groupby(["scenario", "model", "repeat"], as_index=False)[
        ["roc_auc", "average_precision", "roc_auc_change", "average_precision_change"]
    ].mean()
    summary = repeat_metrics.groupby(["scenario", "model"])[
        ["roc_auc", "average_precision", "roc_auc_change", "average_precision_change"]
    ].agg(["mean", "min", "max"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    capture_df = pd.DataFrame(captures)
    capture_repeat = capture_df.groupby(["scenario", "model", "repeat", "nominal_area_pct"], as_index=False).agg(
        actual_area_pct=("actual_area_pct", "mean"), tp=("tp", "sum"), fn=("fn", "sum"),
        fp=("fp", "sum"), tn=("tn", "sum"),
    )
    capture_repeat["deposit_capture"] = capture_repeat["tp"] / (capture_repeat["tp"] + capture_repeat["fn"])
    capture_summary = capture_repeat.groupby(["scenario", "model", "nominal_area_pct"])[
        ["actual_area_pct", "deposit_capture"]
    ].agg(["mean", "min", "max"])
    capture_summary.columns = [f"{metric}_{stat}" for metric, stat in capture_summary.columns]
    paired.to_csv(out_dir / "fold_metrics.csv", index=False)
    repeat_metrics.to_csv(out_dir / "repeat_metrics.csv", index=False)
    summary.reset_index().to_csv(out_dir / "summary.csv", index=False)
    capture_df.to_csv(out_dir / "capture_by_fold.csv", index=False)
    capture_repeat.to_csv(out_dir / "capture_by_repeat.csv", index=False)
    capture_summary.reset_index().to_csv(out_dir / "capture_summary.csv", index=False)
    pd.DataFrame(point_scores).to_csv(out_dir / "validation_predictions.csv", index=False)
    pd.DataFrame(selections).to_csv(out_dir / "selected_cells.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(out_dir / "selection_diagnostics.csv", index=False)
    metadata = {
        "description": "Scenario 2 dissimilarity-based proxy negatives versus scenario 1 reviewed drillholes",
        "selection": "Min-max scaled features; mean cosine similarity to training deposits; uniform random sampling from the lowest 10%, ties included.",
        "selection_imputation": "Medians fitted on eligible study cells beyond validation buffers; full study cells for full-data fit.",
        "eligibility": "All labelled cells excluded; spatial-CV training candidates must be more than 5 km from every held-out label.",
        "sample_counts": "Matched to scenario 1 training-negative count per fold; 83 in the full-data fit.",
        "repeats": N_REPEATS, "seed": RANDOM_STATE, "features": names,
        "model": "Fixed untuned models as in negative_label_sensitivity; training-only median imputation.",
        "validation": "Identical existing held-out deposits and reviewed proxy negatives in both scenarios.",
        "capture": "Each fold's whole-study model scores define area cutoffs; ties included; held-out counts summed across folds.",
        "limitations": "Exploratory previously inspected folds; small sample; pseudo-negatives do not establish absence; full-survey geochemistry and globally fitted transformations; full-data maps are not independent validation or calibrated probabilities.",
        "reference": "Parsa and Cumani (2025), https://doi.org/10.1007/s11053-025-10468-z",
    }
    if boundaries is not None:
        metadata["fold_scheme"] = "Five sample-easting quantile bands; boundary ties assigned to the lower band."
        metadata["easting_boundaries"] = boundaries.tolist()
        metadata["eligibility"] = (
            "All labelled cells, the entire held-out easting band, and cells within 5 km of a held-out "
            "label are excluded from generated training candidates."
        )
        metadata["validation"] = (
            "Identical held-out deposits and reviewed proxy negatives in the easting-quantile folds "
            "for all scenarios; all labelled locations in the other four bands are retained for training."
        )
        metadata["limitations"] += (
            " Adjacent bands do not enforce a minimum training-to-validation distance; "
            "5 km spatial clusters can be split. Candidate regions also differ from the original fold scheme."
        )
    if args.scenario in ("3", "4"):
        metadata["description"] = f"Scenario {args.scenario} Mahalanobis-based proxy negatives versus scenario 1 reviewed drillholes"
        metadata["selection"] = (
            "Standardize using complete eligible grid cells; fit Ledoit-Wolf shrinkage covariance and mean "
            "on complete training deposits; uniform random sampling from the highest 10% of Mahalanobis distances, ties included."
        )
        metadata["selection_imputation"] = (
            "None: incomplete candidate cells and reference deposits are excluded from distance selection. "
            "All training deposits remain in the classifier, with training-only median imputation."
        )
        metadata["limitations"] += (
            " Complete-case selection excludes portions of the grid and incomplete reference deposits; "
            "changes relative to scenario 2 confound missingness handling and distance method."
        )
        metadata["geological_coverage"] = (
            "Full-data study, complete-case, eligible-complete and selected cell counts by rasterized geological unit."
        )
        del metadata["reference"]
    if args.scenario == "4":
        metadata["sample_counts"] = (
            "All eligible reviewed training negatives plus an equal number of generated negatives per fold; "
            "83 reviewed and 83 generated negatives in the full-data fit."
        )
        metadata["model"] = (
            "Fixed untuned models as in negative_label_sensitivity; training-only median imputation; "
            "RF balanced class weights and XGBoost scale_pos_weight use the combined class counts."
        )
        metadata["limitations"] += (
            " Combined training changes both label composition and total negative count relative to scenarios 1 and 3."
        )
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(summary.round(4).to_string())
    print(f"\nSaved scenario {args.scenario} comparison to {out_dir}")


if __name__ == "__main__":
    main()
