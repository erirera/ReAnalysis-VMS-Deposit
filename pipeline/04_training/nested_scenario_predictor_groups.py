"""Compare five predictor groups for all negative strategies and fold schemes."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol, xy
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, roc_auc_score

from build_dataset import FEATURE_RASTERS
from build_preliminary_maps import read_predictors, select_features
from compare_negative_strategies import easting_quantile_folds
from compare_predictor_groups import predictor_groups
from nested_negative_scenario_tuning import tune_scenario_parameters
from nested_spatial_tuning import PARAMETERS, inner_splits, tuned_model

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))
from config import DATASET_DIR, RANDOM_STATE, ROOT, SPATIAL_CV_BUFFER_M, STUDY_MASK_100M
from spatial_cv import buffered_training_mask


def build_training(
    scenario: str, features: np.ndarray, labels: np.ndarray,
    fit: np.ndarray, generated: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct a split using its existing full-predictor negative sample."""
    if (scenario not in ("scenario1", "scenario2", "scenario3", "scenario4")
            or features.ndim != 2 or labels.shape != (len(features),)
            or fit.shape != labels.shape or fit.dtype != bool
            or generated.ndim != 2 or generated.shape[1] != features.shape[1]
            or np.isinf(features).any() or np.isinf(generated).any()
            or set(labels[fit]) != {0, 1}):
        raise ValueError("Invalid scenario training inputs.")
    if scenario == "scenario1":
        if len(generated):
            raise ValueError("Scenario 1 must not have generated negatives.")
        return features[fit], labels[fit]
    if len(generated) != int((fit & (labels == 0)).sum()):
        raise ValueError("Saved generated-negative count does not match the reviewed training negatives.")
    if scenario in ("scenario3", "scenario4") and not np.isfinite(generated).all():
        raise ValueError("Mahalanobis-selected cells must have complete predictors.")
    keep = fit if scenario == "scenario4" else fit & (labels == 1)
    return (np.concatenate((features[keep], generated)),
            np.concatenate((labels[keep], np.zeros(len(generated), dtype=labels.dtype))))


def selected_values(
    rows: pd.DataFrame, expected_seed: int, grid: np.ndarray, study: np.ndarray,
    transform, label_cells: np.ndarray, validation_coords: np.ndarray,
    grid_folds: np.ndarray | None, outer: int,
) -> np.ndarray:
    if rows.empty or not (rows["seed"] == expected_seed).all():
        raise ValueError("Saved generated-negative selection has missing rows or an unexpected seed.")
    rc = rows[["row", "col"]].to_numpy(dtype=float)
    if not np.isfinite(rc).all() or not np.equal(rc, np.floor(rc)).all():
        raise ValueError("Selected cells must have integer row and column coordinates.")
    rc = rc.astype(int)
    if ((rc < 0).any() or (rc[:, 0] >= study.shape[0]).any()
            or (rc[:, 1] >= study.shape[1]).any() or not study[rc[:, 0], rc[:, 1]].all()
            or len(np.unique(rc, axis=0)) != len(rc)):
        raise ValueError("Selected cells must be distinct cells inside the study mask.")
    flat = np.ravel_multi_index(rc.T, study.shape)
    if np.isin(flat, label_cells).any():
        raise ValueError("Saved generated negatives include labelled cells.")
    xs, ys = xy(transform, rc[:, 0], rc[:, 1], offset="center")
    coords = np.column_stack((xs, ys))
    if not np.allclose(coords, rows[["x", "y"]].to_numpy(dtype=float), rtol=0, atol=1e-7):
        raise ValueError("Saved generated coordinates differ from the raster cells.")
    if len(validation_coords) and (cKDTree(validation_coords).query(coords)[0] <= SPATIAL_CV_BUFFER_M).any():
        raise ValueError("Saved generated negatives fall inside a validation buffer.")
    indices = np.searchsorted(np.flatnonzero(study), flat)
    if grid_folds is not None and (grid_folds[indices] == outer).any():
        raise ValueError("Saved generated negatives fall inside the held-out easting band.")
    return grid[indices]


def run_case(case: tuple[str, str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scheme, scenario = case
    specs = select_features(FEATURE_RASTERS, "core11")
    names = [name for name, _ in specs]
    manifest = pd.read_csv(DATASET_DIR / "feature_names.csv", header=None)[0].tolist()
    if manifest != [name for name, _ in FEATURE_RASTERS]:
        raise ValueError("Feature manifest does not match canonical raster order.")
    groups = predictor_groups(names)
    frame = pd.read_parquet(DATASET_DIR / "labelled_feature_matrix.parquet")
    features = frame[names].to_numpy(dtype=np.float32)
    labels = frame["label"].to_numpy(dtype=int)
    coords = frame[["x", "y"]].to_numpy(dtype=float)
    if frame["point_id"].duplicated().any() or set(labels) != {0, 1} or not np.isfinite(coords).all():
        raise ValueError("Invalid labelled locations.")
    folds, boundaries = (easting_quantile_folds(coords[:, 0]) if scheme == "easting"
                         else (frame["spatial_fold"].to_numpy(), None))
    if set(folds) != set(range(5)):
        raise ValueError("Expected five outer folds.")

    source_name = (f"nested_negative_scenarios_{'easting_' if scheme == 'easting' else ''}core11"
                   if scenario in ("scenario1", "scenario3") else
                   f"nested_scenarios_2_4_{scheme}_core11")
    source = ROOT / "outputs" / source_name
    selections = pd.read_csv(source / "generated_negative_selections.csv",
                             dtype={"outer_fold": str, "inner_fold": str}, float_precision="round_trip")
    memberships = pd.read_csv(source / "inner_fold_membership.csv")
    existing_metrics = pd.read_csv(source / "outer_fold_metrics.csv")
    existing_predictions = pd.read_csv(source / "outer_predictions.csv")
    existing_tuning = pd.read_csv(source / "inner_tuning_metrics.csv")

    with rasterio.open(STUDY_MASK_100M) as src:
        mask = src.read(1)
        if not np.isin(mask, [0, 1]).all():
            raise ValueError("Study mask must contain only zero and one.")
        study = mask == 1
        profile = src.profile.copy()
    grid = read_predictors(specs, study, profile)
    rr, cc = rowcol(profile["transform"], coords[:, 0], coords[:, 1])
    rr, cc = np.asarray(rr), np.asarray(cc)
    if ((rr < 0) | (rr >= study.shape[0]) | (cc < 0) | (cc >= study.shape[1])).any():
        raise ValueError("Label outside raster.")
    label_cells = np.ravel_multi_index((rr, cc), study.shape)
    if not study[rr, cc].all() or not np.array_equal(
        grid[np.searchsorted(np.flatnonzero(study), label_cells)], features, equal_nan=True,
    ):
        raise ValueError("Current rasters do not reproduce the labelled predictors.")
    if boundaries is not None:
        rows, cols = np.nonzero(study)
        xs, _ = xy(profile["transform"], rows, cols, offset="center")
        grid_folds = np.searchsorted(boundaries, xs, side="left")
    else:
        grid_folds = None

    metrics, predictions, tuning = [], [], []
    for outer in range(5):
        validation = folds == outer
        training = (~validation if scheme == "easting" else
                    buffered_training_mask(coords, folds, outer, SPATIAL_CV_BUFFER_M))
        inner, splits = inner_splits(coords[training], labels[training])
        saved = memberships[(memberships["scenario"] == scenario) & (memberships["outer_fold"] == outer)]
        expected = pd.Series(inner, index=frame.loc[training, "point_id"].to_numpy()).sort_index()
        observed = saved.set_index("point_id")["inner_validation_fold"].sort_index()
        if not expected.equals(observed):
            raise ValueError(f"{case} fold {outer}: saved inner folds do not match reconstructed folds.")

        def training_for(fit: np.ndarray, stage: str, inner_id: str,
                         validation_coords: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
            if scenario == "scenario1":
                generated = np.empty((0, len(names)), dtype=np.float32)
            else:
                chosen = selections[(selections["scenario"] == scenario)
                                    & (selections["stage"] == stage)
                                    & (selections["outer_fold"] == str(outer))
                                    & (selections["inner_fold"] == inner_id)]
                generated = selected_values(chosen, seed, grid, study, profile["transform"],
                                            label_cells, validation_coords, grid_folds, outer)
            return build_training(scenario, features, labels, fit, generated)

        prepared = []
        train_indices = np.flatnonzero(training)
        for inner_fold, (inner_fit, inner_valid) in enumerate(splits):
            fit = np.zeros(len(labels), dtype=bool)
            valid = np.zeros(len(labels), dtype=bool)
            fit[train_indices[inner_fit]] = True
            valid[train_indices[inner_valid]] = True
            train_x, train_y = training_for(
                fit, "inner_tuning", str(inner_fold), coords[validation | valid],
                RANDOM_STATE + (outer + 1) * 1000 + inner_fold,
            )
            prepared.append({"inner_fold": inner_fold, "train_x": train_x, "train_y": train_y,
                             "valid_x": features[valid], "valid_y": labels[valid]})
        train_x, train_y = training_for(training, "outer_fit", "outer", coords[validation],
                                        RANDOM_STATE + outer)

        for name in PARAMETERS:
            baseline = existing_metrics[(existing_metrics["scenario"] == scenario)
                                        & (existing_metrics["outer_fold"] == outer)
                                        & (existing_metrics["model"] == name)]
            if len(baseline) != 1:
                raise ValueError(f"{case} fold {outer} {name}: expected one integrated baseline.")
            record = baseline.iloc[0]
            best = int(record["best_parameter_id"])
            if json.loads(record["parameters"]) != PARAMETERS[name][best]:
                raise ValueError("Saved model parameters do not match the current search grid.")
            model = tuned_model(name, PARAMETERS[name][best], RANDOM_STATE + outer, train_y)
            model.fit(train_x, train_y)
            scores = model.predict_proba(features[validation])[:, 1]
            saved_scores = existing_predictions[(existing_predictions["scenario"] == scenario)
                                                 & (existing_predictions["outer_fold"] == outer)
                                                 & (existing_predictions["model"] == name)]
            saved_scores = saved_scores.set_index("point_id").loc[frame.loc[validation, "point_id"]]
            if (not np.array_equal(saved_scores["label"].to_numpy(), labels[validation])
                    or not np.allclose(scores, saved_scores["score"].to_numpy(), rtol=0, atol=1e-7)):
                raise ValueError(f"{case} fold {outer} {name}: reconstructed integrated predictions differ.")
            metric = record.to_dict()
            metric.update(fold_scheme=scheme, predictor_group="integrated", feature_count=len(names),
                          source="existing integrated comparison")
            metrics.append(metric)
            for point_id, label, score in zip(frame.loc[validation, "point_id"], labels[validation], scores):
                predictions.append(dict(fold_scheme=scheme, scenario=scenario, model=name,
                                        predictor_group="integrated", outer_fold=outer,
                                        point_id=point_id, label=label, score=score))
            for item in existing_tuning[(existing_tuning["scenario"] == scenario)
                                        & (existing_tuning["outer_fold"] == outer)
                                        & (existing_tuning["model"] == name)].to_dict("records"):
                tuning.append(dict(item, fold_scheme=scheme, predictor_group="integrated"))

            for group, group_names in groups.items():
                if group == "integrated":
                    continue
                indices = np.array([names.index(feature) for feature in group_names])
                group_prepared = [dict(split, train_x=split["train_x"][:, indices],
                                       valid_x=split["valid_x"][:, indices]) for split in prepared]
                best, inner_auc, records = tune_scenario_parameters(
                    name, scenario, group_prepared, RANDOM_STATE + outer, outer,
                )
                tuning.extend(dict(item, fold_scheme=scheme, predictor_group=group) for item in records)
                model = tuned_model(name, PARAMETERS[name][best], RANDOM_STATE + outer, train_y)
                model.fit(train_x[:, indices], train_y)
                scores = model.predict_proba(features[validation][:, indices])[:, 1]
                metrics.append(dict(
                    fold_scheme=scheme, scenario=scenario, model=name, predictor_group=group,
                    outer_fold=outer, feature_count=len(indices), best_parameter_id=best,
                    parameters=json.dumps(PARAMETERS[name][best], sort_keys=True), mean_inner_roc_auc=inner_auc,
                    train_positive_n=int((train_y == 1).sum()), train_negative_n=int((train_y == 0).sum()),
                    validation_positive_n=int((labels[validation] == 1).sum()),
                    validation_negative_n=int((labels[validation] == 0).sum()),
                    roc_auc=roc_auc_score(labels[validation], scores),
                    average_precision=average_precision_score(labels[validation], scores), source="new",
                ))
                for point_id, label, score in zip(frame.loc[validation, "point_id"], labels[validation], scores):
                    predictions.append(dict(fold_scheme=scheme, scenario=scenario, model=name,
                                            predictor_group=group, outer_fold=outer,
                                            point_id=point_id, label=label, score=score))
        print(f"Completed {scheme} {scenario} outer fold {outer}", flush=True)
    return pd.DataFrame(metrics), pd.DataFrame(predictions), pd.DataFrame(tuning)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    out = ROOT / "outputs" / "nested_predictor_groups_all_scenarios_core11"
    if out.exists():
        raise FileExistsError(f"Existing output directory will not be overwritten: {out}")
    cases = [(scheme, f"scenario{n}") for scheme in ("spatial", "easting") for n in range(1, 5)
             if (scheme, n) != ("spatial", 1)]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(run_case, cases))
    metrics = pd.concat([result[0] for result in results], ignore_index=True)
    predictions = pd.concat([result[1] for result in results], ignore_index=True)
    tuning = pd.concat([result[2] for result in results], ignore_index=True)

    original = ROOT / "outputs" / "nested_predictor_groups_core11"
    original_metrics = pd.read_csv(original / "outer_fold_metrics.csv")
    original_predictions = pd.read_csv(original / "outer_predictions.csv")
    original_tuning = pd.read_csv(original / "inner_tuning_metrics.csv")
    integrated = ROOT / "outputs" / "nested_negative_scenarios_core11"
    prior_metrics = pd.read_csv(integrated / "outer_fold_metrics.csv")
    prior_predictions = pd.read_csv(integrated / "outer_predictions.csv")
    metric_keys = ["model", "outer_fold"]
    prior_metrics = prior_metrics[prior_metrics["scenario"] == "scenario1"].sort_values(metric_keys)
    original_integrated = original_metrics[original_metrics["predictor_group"] == "integrated"].sort_values(metric_keys)
    columns = metric_keys + ["best_parameter_id", "roc_auc", "average_precision"]
    if not original_integrated[columns].reset_index(drop=True).equals(
            prior_metrics[columns].reset_index(drop=True)):
        raise ValueError("Existing Scenario 1 spatial integrated metrics disagree.")
    prediction_keys = ["model", "outer_fold", "point_id"]
    prior_predictions = prior_predictions[prior_predictions["scenario"] == "scenario1"].sort_values(prediction_keys)
    original_scores = original_predictions[
        original_predictions["predictor_group"] == "integrated"].sort_values(prediction_keys)
    if (not original_scores[prediction_keys + ["label"]].reset_index(drop=True).equals(
            prior_predictions[prediction_keys + ["label"]].reset_index(drop=True))
            or not np.allclose(original_scores["score"], prior_predictions["score"], rtol=0, atol=1e-7)):
        raise ValueError("Existing Scenario 1 spatial integrated predictions disagree.")
    for table in (original_metrics, original_predictions, original_tuning):
        table["fold_scheme"] = "spatial"
        table["scenario"] = "scenario1"
    original_metrics["source"] = "existing Scenario 1 predictor comparison"
    metrics = pd.concat((original_metrics, metrics), ignore_index=True)
    predictions = pd.concat((original_predictions, predictions), ignore_index=True)
    tuning = pd.concat((original_tuning, tuning), ignore_index=True)
    keys = ["fold_scheme", "scenario", "model", "predictor_group", "outer_fold"]
    if (len(metrics) != 400 or metrics.duplicated(keys).any()
            or not np.isfinite(metrics[["roc_auc", "average_precision"]].to_numpy()).all()):
        raise ValueError("Expected one result for each of 2 schemes, 4 scenarios, 2 models, 5 groups and 5 folds.")
    if (len(predictions) != 10240 or predictions.duplicated(keys[:-1] + ["point_id"]).any()
            or not predictions["score"].between(0, 1).all()
            or not predictions.groupby(keys[:-1]).size().eq(128).all()):
        raise ValueError("Predictions must cover all 128 labels once per comparison.")
    if (len(tuning) != 6400 or tuning.duplicated(keys + ["parameter_id", "inner_fold"]).any()
            or not np.isfinite(tuning["roc_auc"]).all()):
        raise ValueError("Expected all four parameters and four inner folds for every comparison.")
    metrics["validation_positive_fraction"] = (
        metrics["validation_positive_n"] / (metrics["validation_positive_n"] + metrics["validation_negative_n"]))
    summary = metrics.groupby(keys[:-1] + ["feature_count"], as_index=False).agg(
        mean_fold_roc_auc=("roc_auc", "mean"), min_fold_roc_auc=("roc_auc", "min"),
        max_fold_roc_auc=("roc_auc", "max"), mean_fold_average_precision=("average_precision", "mean"),
        mean_fold_positive_fraction=("validation_positive_fraction", "mean"),
    )
    if len(summary) != 80:
        raise ValueError("Expected 80 model, scenario, scheme and predictor-group summaries.")
    out.mkdir(parents=True, exist_ok=False)
    metrics.to_csv(out / "outer_fold_metrics.csv", index=False)
    predictions.to_csv(out / "outer_predictions.csv", index=False)
    tuning.to_csv(out / "inner_tuning_metrics.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    groups = predictor_groups([name for name, _ in select_features(FEATURE_RASTERS, "core11")])
    pd.DataFrame([{"predictor_group": group, "feature": feature}
                  for group, features in groups.items() for feature in features]).to_csv(
                      out / "feature_groups.csv", index=False)
    metadata = {
        "analysis": "Exploratory nested predictor-group comparison across scenarios and outer-fold schemes",
        "negative_selection": "Existing split-specific selections from all 45 predictors, shared across groups.",
        "limitation": "Reduced-predictor models use generated negatives selected with all predictor groups.",
        "existing_results": "Scenario 1 spatial predictor comparison and each integrated scenario comparison reused.",
        "validation": "Integrated outer predictions reconstructed and checked against saved predictions.",
        "folds": "Previously inspected folds and shared full-survey geochemical preprocessing; not independent validation.",
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved all scenario predictor comparisons to {out}", flush=True)


if __name__ == "__main__":
    main()
