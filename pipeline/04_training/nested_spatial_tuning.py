"""Exploratory nested spatial tuning of integrated prospectivity models."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from negative_label_sensitivity import make_model
from spatial_fold_sensitivity import align_assignments

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))

from config import DATASET_DIR, N_INNER_FOLDS, RANDOM_STATE, ROOT, SPATIAL_CV_BUFFER_M
from spatial_cv import assign_cluster_grouped_spatial_folds, buffered_training_mask


PARAMETERS = {
    "random_forest": [
        {"min_samples_leaf": leaf, "max_features": features}
        for leaf in (2, 4) for features in ("sqrt", 0.5)
    ],
    "xgboost": [
        {"max_depth": depth, "learning_rate": rate}
        for depth in (2, 3) for rate in (0.05, 0.1)
    ],
}


def tuned_model(name: str, params: dict, seed: int, labels: np.ndarray):
    """Recalculate class weights on precisely the data being fitted."""
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if not n_pos or not n_neg:
        raise ValueError("Both classes are required to fit a model.")
    model = make_model(name, seed, n_neg, n_pos)
    step = "randomforestclassifier" if name == "random_forest" else "xgbclassifier"
    model.set_params(**{f"{step}__{key}": value for key, value in params.items()})
    return model


def inner_splits(coords: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Use only the outer training coordinates to form inner spatial folds."""
    inner, _ = assign_cluster_grouped_spatial_folds(
        coords, link_distance_m=SPATIAL_CV_BUFFER_M,
        n_folds=N_INNER_FOLDS, random_state=RANDOM_STATE,
    )
    splits = []
    for fold in range(N_INNER_FOLDS):
        validation = inner == fold
        training = buffered_training_mask(coords, inner, fold, SPATIAL_CV_BUFFER_M)
        if set(labels[training]) != {0, 1} or set(labels[validation]) != {0, 1}:
            raise ValueError(f"Inner fold {fold} requires both classes in training and validation.")
        if np.any(~validation & ~training):
            raise ValueError(f"Inner fold {fold} violates the 5 km separation requirement.")
        splits.append((training, validation))
    return inner, splits


def tune_parameters(name: str, features: np.ndarray, labels: np.ndarray,
                    splits: list[tuple[np.ndarray, np.ndarray]], seed: int):
    """Choose parameters using only the supplied inner folds."""
    records, means = [], []
    for param_id, params in enumerate(PARAMETERS[name]):
        aucs = []
        for inner_fold, (fit, valid) in enumerate(splits):
            model = tuned_model(name, params, seed, labels[fit])
            model.fit(features[fit], labels[fit])
            score = model.predict_proba(features[valid])[:, 1]
            auc = roc_auc_score(labels[valid], score)
            aucs.append(auc)
            records.append({
                "parameter_id": param_id, "parameters": json.dumps(params, sort_keys=True),
                "inner_fold": inner_fold, "train_positive_n": int((labels[fit] == 1).sum()),
                "train_negative_n": int((labels[fit] == 0).sum()),
                "validation_positive_n": int((labels[valid] == 1).sum()),
                "validation_negative_n": int((labels[valid] == 0).sum()),
                "roc_auc": auc,
            })
        means.append(float(np.mean(aucs)))
    best = int(np.argmax(means))
    return best, means[best], records


def main() -> None:
    frame = pd.read_parquet(DATASET_DIR / "labelled_feature_matrix.parquet")
    names = pd.read_csv(DATASET_DIR / "feature_names.csv", header=None)[0].tolist()
    assignments = pd.read_csv(
        ROOT / "outputs" / "spatial_fold_comparison" / "fold_assignments.csv",
        float_precision="round_trip",
    )
    aligned = align_assignments(frame, assignments)
    X = frame[names].to_numpy(dtype=float)
    y = frame["label"].to_numpy()
    coords = frame[["x", "y"]].to_numpy(dtype=float)
    if (not names or len(set(names)) != len(names) or set(y) != {0, 1}
            or np.isinf(X).any() or not np.isfinite(coords).all()):
        raise ValueError("Expected distinct features, binary labels, finite coordinates, and no infinite predictors.")
    metrics, predictions, tuning, memberships = [], [], [], []
    for scenario in ("existing_5", "candidate_5"):
        folds = aligned[scenario].to_numpy()
        if set(folds) != set(range(5)):
            raise ValueError(f"{scenario} must contain exactly five folds.")
        cluster_folds = pd.DataFrame({"cluster": frame["spatial_cluster_5km"], "fold": folds})
        if cluster_folds.groupby("cluster")["fold"].nunique().max() != 1:
            raise ValueError(f"{scenario} splits a spatial component.")
        for outer in range(5):
            outer_val = folds == outer
            outer_train = buffered_training_mask(coords, folds, outer, SPATIAL_CV_BUFFER_M)
            if set(y[outer_train]) != {0, 1} or set(y[outer_val]) != {0, 1}:
                raise ValueError(f"{scenario} outer fold {outer} requires both classes.")
            if np.any(~outer_val & ~outer_train):
                raise ValueError(f"{scenario} outer fold {outer} violates 5 km separation.")
            train_indices = np.flatnonzero(outer_train)
            val_indices = np.flatnonzero(outer_val)
            train_x, train_y = X[outer_train], y[outer_train]
            inner, splits = inner_splits(coords[outer_train], train_y)
            for idx, inner_fold in zip(train_indices, inner):
                memberships.append({
                    "scenario": scenario, "outer_fold": outer, "point_id": frame.iloc[idx]["point_id"],
                    "inner_validation_fold": int(inner_fold),
                })
            for name, grid in PARAMETERS.items():
                best, best_score, records = tune_parameters(name, train_x, train_y, splits, RANDOM_STATE + outer)
                tuning.extend({"scenario": scenario, "outer_fold": outer, "model": name, **r} for r in records)
                params = grid[best]
                model = tuned_model(name, params, RANDOM_STATE + outer, train_y)
                model.fit(train_x, train_y)
                scores = model.predict_proba(X[outer_val])[:, 1]
                metrics.append({
                    "scenario": scenario, "model": name, "outer_fold": outer,
                    "best_parameter_id": best, "parameters": json.dumps(params, sort_keys=True),
                    "mean_inner_roc_auc": best_score,
                    "train_positive_n": int((train_y == 1).sum()),
                    "train_negative_n": int((train_y == 0).sum()),
                    "validation_positive_n": int((y[outer_val] == 1).sum()),
                    "validation_negative_n": int((y[outer_val] == 0).sum()),
                    "validation_positive_fraction": float(y[outer_val].mean()),
                    "roc_auc": roc_auc_score(y[outer_val], scores),
                    "average_precision": average_precision_score(y[outer_val], scores),
                })
                for idx, score in zip(val_indices, scores):
                    predictions.append({
                        "scenario": scenario, "model": name, "outer_fold": outer,
                        "point_id": frame.iloc[idx]["point_id"], "label": y[idx], "score": score,
                    })
            print(f"Completed {scenario} outer fold {outer}", flush=True)

    metrics = pd.DataFrame(metrics)
    summary = metrics.groupby(["scenario", "model"], as_index=False).agg(
        mean_fold_roc_auc=("roc_auc", "mean"), min_fold_roc_auc=("roc_auc", "min"),
        max_fold_roc_auc=("roc_auc", "max"), mean_fold_average_precision=("average_precision", "mean"),
        mean_fold_positive_fraction=("validation_positive_fraction", "mean"),
    )
    out = ROOT / "outputs" / "nested_spatial_tuning"
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "outer_fold_metrics.csv", index=False)
    pd.DataFrame(predictions).to_csv(out / "outer_predictions.csv", index=False)
    pd.DataFrame(tuning).to_csv(out / "inner_tuning_metrics.csv", index=False)
    pd.DataFrame(memberships).to_csv(out / "inner_fold_membership.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.round(4).to_string(index=False))
    print(f"\nSaved exploratory nested tuning to {out}")


if __name__ == "__main__":
    main()
