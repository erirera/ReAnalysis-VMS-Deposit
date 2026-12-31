"""Nested spatial tuning for alternative negative-label strategies."""

from __future__ import annotations

import json
import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol, xy
from sklearn.metrics import average_precision_score, roc_auc_score

from build_dataset import FEATURE_RASTERS
from build_preliminary_maps import read_predictors, score_grid, select_features
from compare_negative_strategies import (
    combine_negative_sources, dissimilar_candidates, easting_quantile_folds,
    eligible_cells, mahalanobis_candidates, sample_candidates,
)
from nested_spatial_tuning import PARAMETERS, inner_splits, tuned_model

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))
from config import DATASET_DIR, NODATA_VALUE, RANDOM_STATE, ROOT, SPATIAL_CV_BUFFER_M, STUDY_MASK_100M
from spatial_cv import buffered_training_mask


SCENARIOS = ("scenario1", "scenario3")
PRIMARY_OUT_DIR = ROOT / "outputs" / "nested_negative_scenarios_core11"
EASTING_OUT_DIR = ROOT / "outputs" / "nested_negative_scenarios_easting_core11"


def scenario_training_data(
    scenario: str,
    features: np.ndarray,
    labels: np.ndarray,
    train_mask: np.ndarray,
    grid: np.ndarray,
    grid_coords: np.ndarray,
    label_indices: np.ndarray,
    validation_coords: np.ndarray,
    seed: int,
    eligible_grid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build one scenario's training set without selecting negatives near validation."""
    if scenario == "scenario1":
        return features[train_mask], labels[train_mask], np.empty(0, dtype=int), np.empty(0)
    if scenario not in ("scenario2", "scenario3", "scenario4"):
        raise ValueError(f"Unknown negative strategy: {scenario}")
    if (train_mask.shape != labels.shape or grid_coords.shape != (len(grid), 2)
            or validation_coords.ndim != 2 or validation_coords.shape[1] != 2):
        raise ValueError("Invalid training mask, grid coordinates, or validation coordinates.")

    positive = train_mask & (labels == 1)
    negative_count = int((train_mask & (labels == 0)).sum())
    if not positive.any() or negative_count <= 0:
        raise ValueError(f"{scenario} needs training deposits and reviewed negatives to set its sample size.")
    eligible, _ = eligible_cells(
        grid_coords, label_indices, validation_coords, SPATIAL_CV_BUFFER_M,
    )
    if eligible_grid_mask is not None:
        if eligible_grid_mask.shape != eligible.shape or eligible_grid_mask.dtype != bool:
            raise ValueError("Invalid geographic candidate-cell mask.")
        eligible &= eligible_grid_mask
    if scenario == "scenario2":
        candidates, scores, _ = dissimilar_candidates(grid, eligible, features[positive])
    else:
        candidates, scores, _ = mahalanobis_candidates(grid, eligible, features[positive])
    chosen = sample_candidates(candidates, negative_count, seed)
    if scenario == "scenario4":
        training_x, training_y = combine_negative_sources(
            features[train_mask], labels[train_mask], grid[chosen],
        )
        return training_x, training_y, chosen, scores
    training_x = np.concatenate((features[positive], grid[chosen]))
    training_y = np.concatenate((
        np.ones(int(positive.sum()), dtype=int),
        np.zeros(negative_count, dtype=int),
    ))
    return training_x, training_y, chosen, scores


def selection_rows(
    scenario: str,
    stage: str,
    outer_fold: int | str,
    inner_fold: int | str,
    seed: int,
    chosen: np.ndarray,
    distances: np.ndarray,
    grid_coords: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
) -> list[dict]:
    return [
        {
            "scenario": scenario,
            "stage": stage,
            "outer_fold": outer_fold,
            "inner_fold": inner_fold,
            "seed": seed,
            "row": int(rows[index]),
            "col": int(cols[index]),
            "x": float(grid_coords[index, 0]),
            "y": float(grid_coords[index, 1]),
            "mahalanobis_distance": float(distances[index]) if scenario != "scenario2" else np.nan,
            "cosine_similarity": float(distances[index]) if scenario == "scenario2" else np.nan,
        }
        for index in chosen
    ]


def prepare_inner_datasets(
    scenario: str,
    features: np.ndarray,
    labels: np.ndarray,
    coords: np.ndarray,
    grid: np.ndarray,
    grid_coords: np.ndarray,
    label_indices: np.ndarray,
    outer_train: np.ndarray,
    outer_validation: np.ndarray,
    outer_fold: int | str,
    rows: np.ndarray,
    cols: np.ndarray,
    point_ids: np.ndarray,
    eligible_grid_mask: np.ndarray | None = None,
) -> tuple[list[dict], list[dict], list[dict]]:
    train_indices = np.flatnonzero(outer_train)
    inner, splits = inner_splits(coords[outer_train], labels[outer_train])
    prepared, selections = [], []
    for inner_fold, (inner_fit, inner_valid) in enumerate(splits):
        fit_mask = np.zeros(len(labels), dtype=bool)
        valid_mask = np.zeros(len(labels), dtype=bool)
        fit_mask[train_indices[inner_fit]] = True
        valid_mask[train_indices[inner_valid]] = True
        validation_coords = coords[outer_validation | valid_mask]
        if isinstance(outer_fold, int):
            seed = RANDOM_STATE + (outer_fold + 1) * 1000 + inner_fold
        else:
            seed = RANDOM_STATE + inner_fold
        train_x, train_y, chosen, distances = scenario_training_data(
            scenario, features, labels, fit_mask, grid, grid_coords, label_indices,
            validation_coords, seed, eligible_grid_mask,
        )
        if len(chosen):
            selections.extend(selection_rows(
                scenario, "inner_tuning", outer_fold, inner_fold, seed, chosen,
                distances, grid_coords, rows, cols,
            ))
        prepared.append({
            "inner_fold": inner_fold,
            "train_x": train_x,
            "train_y": train_y,
            "valid_x": features[valid_mask],
            "valid_y": labels[valid_mask],
        })
    if set(inner) != set(range(len(splits))):
        raise ValueError("Inner spatial assignment did not produce the configured folds.")
    memberships = [
        {
            "scenario": scenario,
            "outer_fold": outer_fold,
            "point_id": point_ids[index],
            "inner_validation_fold": int(inner[position]),
        }
        for position, index in enumerate(train_indices)
    ]
    return prepared, selections, memberships


def tune_scenario_parameters(
    name: str,
    scenario: str,
    prepared: list[dict],
    seed: int,
    outer_fold: int | str,
) -> tuple[int, float, list[dict]]:
    grid = PARAMETERS[name]
    means, records = [], []
    for parameter_id, params in enumerate(grid):
        fold_auc = []
        for split in prepared:
            model = tuned_model(name, params, seed, split["train_y"])
            model.fit(split["train_x"], split["train_y"])
            scores = model.predict_proba(split["valid_x"])[:, 1]
            auc = float(roc_auc_score(split["valid_y"], scores))
            fold_auc.append(auc)
            records.append({
                "scenario": scenario,
                "outer_fold": outer_fold,
                "model": name,
                "parameter_id": parameter_id,
                "parameters": json.dumps(params, sort_keys=True),
                "inner_fold": split["inner_fold"],
                "train_positive_n": int((split["train_y"] == 1).sum()),
                "train_negative_n": int((split["train_y"] == 0).sum()),
                "validation_positive_n": int((split["valid_y"] == 1).sum()),
                "validation_negative_n": int((split["valid_y"] == 0).sum()),
                "roc_auc": auc,
            })
        means.append(float(np.mean(fold_auc)))
    best = int(np.argmax(means))
    return best, means[best], records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fold-scheme", choices=("spatial", "easting-quantile"), default="spatial",
    )
    parser.add_argument(
        "--scenarios", nargs="+", choices=("scenario1", "scenario2", "scenario3", "scenario4"),
        default=list(SCENARIOS),
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if len(set(args.scenarios)) != len(args.scenarios):
        parser.error("Each scenario must be listed only once.")
    if args.output_dir is None and tuple(args.scenarios) != SCENARIOS:
        parser.error("Specify --output-dir for a different scenario set to preserve existing outputs.")
    out_dir = args.output_dir or (
        EASTING_OUT_DIR if args.fold_scheme == "easting-quantile" else PRIMARY_OUT_DIR
    )
    specs = select_features(FEATURE_RASTERS, "core11")
    names = [name for name, _ in specs]
    manifest = pd.read_csv(DATASET_DIR / "feature_names.csv", header=None)[0].tolist()
    if manifest != [name for name, _ in FEATURE_RASTERS]:
        raise ValueError("Feature manifest does not match canonical raster order.")
    frame = pd.read_parquet(DATASET_DIR / "labelled_feature_matrix.parquet")
    coords = frame[["x", "y"]].to_numpy(dtype=float)
    labels = frame["label"].to_numpy()
    features = frame[names].to_numpy(dtype=np.float32)
    folds = (
        easting_quantile_folds(coords[:, 0])[0]
        if args.fold_scheme == "easting-quantile"
        else frame["spatial_fold"].to_numpy()
    )
    if (frame["point_id"].duplicated().any() or set(labels) != {0, 1}
            or set(folds) != set(range(5)) or not np.isfinite(coords).all()
            or np.isinf(features).any() or np.isnan(features).all(axis=0).any()):
        raise ValueError("Invalid labels, folds, coordinates, feature values, or point IDs.")

    with rasterio.open(STUDY_MASK_100M) as src:
        study_values = src.read(1)
        if not np.isin(study_values, [0, 1]).all():
            raise ValueError("Study mask must consist only of zeros and ones.")
        study = study_values == 1
        profile = src.profile.copy()
        rr, cc = rowcol(src.transform, coords[:, 0], coords[:, 1])
        rr, cc = np.asarray(rr), np.asarray(cc)
        grid_rows, grid_cols = np.nonzero(study)
        grid_x, grid_y = xy(src.transform, grid_rows, grid_cols, offset="center")
    if (not study.any() or ((rr < 0) | (rr >= study.shape[0])
                            | (cc < 0) | (cc >= study.shape[1])).any()
            or not study[rr, cc].all()):
        raise ValueError("Empty study mask or label outside study mask.")
    grid = read_predictors(specs, study, profile)
    flat = np.flatnonzero(study)
    label_indices = np.searchsorted(flat, np.ravel_multi_index((rr, cc), study.shape))
    grid_coords = np.column_stack((grid_x, grid_y))
    grid_folds = (
        np.searchsorted(easting_quantile_folds(coords[:, 0])[1], grid_coords[:, 0], side="left")
        if args.fold_scheme == "easting-quantile" else None
    )

    outer_metrics, outer_predictions, tuning_records, generated, memberships = [], [], [], [], []
    for scenario in args.scenarios:
        for outer_fold in range(5):
            outer_validation = folds == outer_fold
            outer_train = (
                ~outer_validation if grid_folds is not None else
                buffered_training_mask(coords, folds, outer_fold, SPATIAL_CV_BUFFER_M)
            )
            if (set(labels[outer_validation]) != {0, 1}
                    or set(labels[outer_train]) != {0, 1}
                    or np.any(~outer_validation & ~outer_train)):
                raise ValueError(f"{scenario} outer fold {outer_fold} requires both classes and 5 km separation.")

            prepared, inner_selections, inner_memberships = prepare_inner_datasets(
                scenario, features, labels, coords, grid, grid_coords, label_indices,
                outer_train, outer_validation, outer_fold, grid_rows, grid_cols,
                frame["point_id"].to_numpy(),
                None if grid_folds is None else grid_folds != outer_fold,
            )
            generated.extend(inner_selections)
            memberships.extend(inner_memberships)
            seed = RANDOM_STATE + outer_fold
            train_x, train_y, chosen, distances = scenario_training_data(
                scenario, features, labels, outer_train, grid, grid_coords,
                label_indices, coords[outer_validation], seed,
                None if grid_folds is None else grid_folds != outer_fold,
            )
            if len(chosen):
                generated.extend(selection_rows(
                    scenario, "outer_fit", outer_fold, "outer", seed, chosen,
                    distances, grid_coords, grid_rows, grid_cols,
                ))
            for name, parameter_grid in PARAMETERS.items():
                best, inner_auc, records = tune_scenario_parameters(
                    name, scenario, prepared, RANDOM_STATE + outer_fold, outer_fold,
                )
                tuning_records.extend(records)
                model = tuned_model(name, parameter_grid[best], seed, train_y)
                model.fit(train_x, train_y)
                scores = model.predict_proba(features[outer_validation])[:, 1]
                outer_metrics.append({
                    "scenario": scenario,
                    "model": name,
                    "outer_fold": outer_fold,
                    "best_parameter_id": best,
                    "parameters": json.dumps(parameter_grid[best], sort_keys=True),
                    "mean_inner_roc_auc": inner_auc,
                    "train_positive_n": int((train_y == 1).sum()),
                    "train_negative_n": int((train_y == 0).sum()),
                    "validation_positive_n": int((labels[outer_validation] == 1).sum()),
                    "validation_negative_n": int((labels[outer_validation] == 0).sum()),
                    "roc_auc": roc_auc_score(labels[outer_validation], scores),
                    "average_precision": average_precision_score(labels[outer_validation], scores),
                })
                outer_predictions.extend({
                    "scenario": scenario,
                    "model": name,
                    "outer_fold": outer_fold,
                    "point_id": frame.iloc[index]["point_id"],
                    "label": int(labels[index]),
                    "score": float(score),
                } for index, score in zip(np.flatnonzero(outer_validation), scores))
            print(f"Completed {scenario} outer fold {outer_fold}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_frame = pd.DataFrame(outer_metrics)
    metrics_frame.to_csv(out_dir / "outer_fold_metrics.csv", index=False)
    pd.DataFrame(outer_predictions).to_csv(out_dir / "outer_predictions.csv", index=False)
    pd.DataFrame(tuning_records).to_csv(out_dir / "inner_tuning_metrics.csv", index=False)
    pd.DataFrame(memberships).to_csv(out_dir / "inner_fold_membership.csv", index=False)
    generated.extend(write_full_data_models(
        out_dir, features, labels, coords, grid, grid_coords, label_indices,
        grid_rows, grid_cols, study, profile, names, frame["point_id"].to_numpy(),
        args.fold_scheme, args.scenarios,
    ))
    pd.DataFrame(generated, columns=[
        "scenario", "stage", "outer_fold", "inner_fold", "seed", "row", "col",
        "x", "y", "mahalanobis_distance", "cosine_similarity",
    ]).to_csv(out_dir / "generated_negative_selections.csv", index=False)
    summary = metrics_frame.groupby(["scenario", "model"], as_index=False).agg(
        mean_fold_roc_auc=("roc_auc", "mean"),
        min_fold_roc_auc=("roc_auc", "min"),
        max_fold_roc_auc=("roc_auc", "max"),
        mean_fold_average_precision=("average_precision", "mean"),
    )
    summary.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "run_metadata.json").write_text(json.dumps({
        "fold_scheme": args.fold_scheme,
        "outer_folds": 5,
        "inner_folds": 4,
        "generated_negative_size": "matched to reviewed negatives available in the corresponding fit split",
        "scenarios": args.scenarios,
        "easting_validation": (
            "Five geographic easting-quantile bands; training labels retained in other bands. "
            "Generated-negative candidates exclude the held-out easting band and 5 km around held-out labels."
            if args.fold_scheme == "easting-quantile" else
            "Five coordinate-derived primary spatial folds with 5 km buffered training."
        ),
    }, indent=2) + "\n", encoding="utf-8")
    print(summary.round(4).to_string(index=False))
    print(f"\nSaved nested scenario tuning to {out_dir}")


def write_full_data_models(
    out_dir: Path,
    features: np.ndarray,
    labels: np.ndarray,
    coords: np.ndarray,
    grid: np.ndarray,
    grid_coords: np.ndarray,
    label_indices: np.ndarray,
    grid_rows: np.ndarray,
    grid_cols: np.ndarray,
    study: np.ndarray,
    profile: dict,
    names: list[str],
    point_ids: np.ndarray,
    fold_scheme: str,
    scenarios: list[str],
) -> list[dict]:
    all_training = np.ones(len(labels), dtype=bool)
    no_outer_validation = np.zeros(len(labels), dtype=bool)
    selections = []
    full_tuning = []
    full_tuning_dir = out_dir / "final_models"
    full_tuning_dir.mkdir(parents=True, exist_ok=True)
    for scenario in scenarios:
        prepared, inner_selections, inner_memberships = prepare_inner_datasets(
            scenario, features, labels, coords, grid, grid_coords, label_indices,
            all_training, no_outer_validation, "full_data", grid_rows, grid_cols,
            point_ids,
        )
        selections.extend(inner_selections)
        pd.DataFrame(inner_memberships).to_csv(
            out_dir / f"{scenario}_final_inner_fold_membership.csv", index=False,
        )
        scenario_dir = full_tuning_dir / scenario
        scenario_dir.mkdir(parents=True, exist_ok=True)
        model_info = {}
        train_x, train_y, chosen, distances = scenario_training_data(
            scenario, features, labels, all_training, grid, grid_coords,
            label_indices, np.empty((0, 2)), RANDOM_STATE,
        )
        if len(chosen):
            selections.extend(selection_rows(
                scenario, "final_map_fit", "full_data", "final", RANDOM_STATE,
                chosen, distances, grid_coords, grid_rows, grid_cols,
            ))
        for name, parameter_grid in PARAMETERS.items():
            best, inner_auc, records = tune_scenario_parameters(
                name, scenario, prepared, RANDOM_STATE, "full_data",
            )
            full_tuning.extend(records)
            params = parameter_grid[best]
            model = tuned_model(name, params, RANDOM_STATE, train_y)
            model.fit(train_x, train_y)
            scores = model.predict_proba(grid)[:, 1]
            raster = score_grid(scores, study)
            map_profile = profile.copy()
            map_profile.update(
                driver="GTiff", count=1, dtype="float32",
                nodata=NODATA_VALUE, compress="deflate",
            )
            with rasterio.open(scenario_dir / f"{name}_score.tif", "w", **map_profile) as dst:
                dst.write(raster, 1)
                dst.update_tags(
                    description="Nested-tuned relative model score; not a calibrated deposit probability",
                    scenario=scenario,
                    model=name,
                    validation=f"Five-fold {fold_scheme} outer evaluation; map refit on all scenario training data",
                )
            joblib.dump(model, scenario_dir / f"{name}_model.joblib")
            model_info[name] = {
                "parameters": params,
                "mean_inner_roc_auc": inner_auc,
                "training_positive_n": int((train_y == 1).sum()),
                "training_negative_n": int((train_y == 0).sum()),
            }
        metadata = {
            "scenario": scenario,
            "model_status": "Full-data refit after scenario-specific four-fold spatial tuning",
            "score_interpretation": "Relative uncalibrated model score, not a deposit probability",
            "features": names,
            "fold_scheme": fold_scheme,
            "models": model_info,
        }
        if scenario in ("scenario3", "scenario4"):
            metadata["negative_selection"] = (
                "Complete-case cells from the highest Mahalanobis-distance decile, selected using all "
                "training deposits; all labelled cells excluded; seed 42."
            )
            if scenario == "scenario4":
                metadata["negative_selection"] += " Reviewed drillhole negatives are also retained."
        elif scenario == "scenario2":
            metadata["negative_selection"] = (
                "Cells from the lowest mean cosine-similarity decile, selected using all "
                "training deposits; all labelled cells excluded; seed 42."
            )
        (scenario_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8",
        )
    pd.DataFrame(full_tuning).to_csv(out_dir / "final_tuning_metrics.csv", index=False)
    return selections


if __name__ == "__main__":
    main()
