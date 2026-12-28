"""Exploratory nested spatial comparison of predictor groups."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score

from build_dataset import FEATURE_RASTERS
from build_preliminary_maps import select_features
from compare_predictor_groups import predictor_groups
from nested_spatial_tuning import PARAMETERS, inner_splits, tune_parameters, tuned_model

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))

from config import DATASET_DIR, RANDOM_STATE, ROOT, SPATIAL_CV_BUFFER_M
from spatial_cv import buffered_training_mask


def held_out_importance(model, features: np.ndarray, labels: np.ndarray, names: list[str],
                        seed: int, repeats: int = 10) -> pd.DataFrame:
    """Measure held-out ROC-AUC loss after permuting one input column."""
    if features.ndim != 2 or features.shape != (len(labels), len(names)) or len(set(names)) != len(names):
        raise ValueError("Held-out feature matrix and unique feature names must match.")
    if set(labels) != {0, 1} or repeats < 1:
        raise ValueError("Held-out importance requires both classes and at least one repeat.")
    result = permutation_importance(
        model, features, labels, scoring="roc_auc", n_repeats=repeats, random_state=seed, n_jobs=1,
    )
    return pd.DataFrame({
        "feature": np.repeat(names, repeats),
        "repeat": np.tile(np.arange(repeats), len(names)),
        "roc_auc_drop": result.importances.reshape(-1),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core11", action="store_true", help="Exclude the six sparse-element rasters.")
    parser.add_argument("--permutation-importance", action="store_true",
                        help="Measure feature importance on held-out integrated-model folds.")
    args = parser.parse_args()
    if args.permutation_importance and not args.core11:
        parser.error("--permutation-importance requires --core11")
    frame = pd.read_parquet(DATASET_DIR / "labelled_feature_matrix.parquet")
    manifest_names = pd.read_csv(DATASET_DIR / "feature_names.csv", header=None)[0].tolist()
    if manifest_names != [name for name, _ in FEATURE_RASTERS]:
        raise ValueError("Feature manifest does not match canonical raster order.")
    names = [name for name, _ in select_features(FEATURE_RASTERS, "core11")] if args.core11 else manifest_names
    groups = predictor_groups(names)
    labels = frame["label"].to_numpy()
    coords = frame[["x", "y"]].to_numpy(dtype=float)
    folds = frame["spatial_fold"].to_numpy()
    if (frame["point_id"].duplicated().any() or set(labels) != {0, 1}
            or set(folds) != set(range(5)) or not np.isfinite(coords).all()
            or np.isinf(frame[names].to_numpy(dtype=float)).any()):
        raise ValueError("Invalid point IDs, labels, folds, coordinates, or predictor values.")

    metrics, predictions, tuning, memberships, importances = [], [], [], [], []
    for outer in range(5):
        validation = folds == outer
        training = buffered_training_mask(coords, folds, outer, SPATIAL_CV_BUFFER_M)
        if (set(labels[validation]) != {0, 1} or set(labels[training]) != {0, 1}
                or np.any(~validation & ~training)):
            raise ValueError(f"Outer fold {outer} requires both classes and 5 km separation.")
        training_y = labels[training]
        inner, splits = inner_splits(coords[training], training_y)
        for index, inner_fold in zip(np.flatnonzero(training), inner):
            memberships.append({
                "outer_fold": outer, "point_id": frame.iloc[index]["point_id"],
                "inner_validation_fold": int(inner_fold),
            })
        for group, group_features in groups.items():
            X = frame[group_features].to_numpy(dtype=float)
            train_x = X[training]
            for name, grid in PARAMETERS.items():
                best, best_score, records = tune_parameters(name, train_x, training_y, splits, RANDOM_STATE + outer)
                tuning.extend({"outer_fold": outer, "model": name, "predictor_group": group, **r}
                              for r in records)
                params = grid[best]
                model = tuned_model(name, params, RANDOM_STATE + outer, training_y)
                model.fit(train_x, training_y)
                scores = model.predict_proba(X[validation])[:, 1]
                if args.permutation_importance and group == "integrated":
                    importance = held_out_importance(
                        model, X[validation], labels[validation], group_features, RANDOM_STATE + outer,
                    )
                    importance.insert(0, "outer_fold", outer)
                    importance.insert(0, "model", name)
                    importance["baseline_roc_auc"] = roc_auc_score(labels[validation], scores)
                    importances.append(importance)
                metrics.append({
                    "model": name, "predictor_group": group, "outer_fold": outer,
                    "feature_count": len(group_features), "best_parameter_id": best,
                    "parameters": json.dumps(params, sort_keys=True), "mean_inner_roc_auc": best_score,
                    "train_positive_n": int((training_y == 1).sum()),
                    "train_negative_n": int((training_y == 0).sum()),
                    "validation_positive_n": int((labels[validation] == 1).sum()),
                    "validation_negative_n": int((labels[validation] == 0).sum()),
                    "validation_positive_fraction": float(labels[validation].mean()),
                    "roc_auc": roc_auc_score(labels[validation], scores),
                    "average_precision": average_precision_score(labels[validation], scores),
                })
                for index, score in zip(np.flatnonzero(validation), scores):
                    predictions.append({
                        "model": name, "predictor_group": group, "outer_fold": outer,
                        "point_id": frame.iloc[index]["point_id"], "label": labels[index], "score": score,
                    })
        print(f"Completed outer fold {outer}", flush=True)

    result = pd.DataFrame(metrics)
    summary = result.groupby(["model", "predictor_group", "feature_count"], as_index=False).agg(
        mean_fold_roc_auc=("roc_auc", "mean"), min_fold_roc_auc=("roc_auc", "min"),
        max_fold_roc_auc=("roc_auc", "max"), mean_fold_average_precision=("average_precision", "mean"),
        mean_fold_positive_fraction=("validation_positive_fraction", "mean"),
    )
    out = ROOT / "outputs" / ("nested_predictor_groups_core11" if args.core11 else "nested_predictor_groups")
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / "outer_fold_metrics.csv", index=False)
    pd.DataFrame(predictions).to_csv(out / "outer_predictions.csv", index=False)
    pd.DataFrame(tuning).to_csv(out / "inner_tuning_metrics.csv", index=False)
    pd.DataFrame(memberships).to_csv(out / "inner_fold_membership.csv", index=False)
    pd.DataFrame([{"predictor_group": group, "feature": feature}
                  for group, features in groups.items() for feature in features]).to_csv(
                      out / "feature_groups.csv", index=False
                  )
    summary.to_csv(out / "summary.csv", index=False)
    if args.permutation_importance:
        repeated = pd.concat(importances, ignore_index=True)
        fold_importance = repeated.groupby(["model", "feature", "outer_fold"], as_index=False).agg(
            mean_roc_auc_drop=("roc_auc_drop", "mean"),
            baseline_roc_auc=("baseline_roc_auc", "first"),
        )
        importance_summary = fold_importance.groupby(["model", "feature"], as_index=False).agg(
            mean_fold_roc_auc_drop=("mean_roc_auc_drop", "mean"),
            min_fold_roc_auc_drop=("mean_roc_auc_drop", "min"),
            max_fold_roc_auc_drop=("mean_roc_auc_drop", "max"),
            positive_folds=("mean_roc_auc_drop", lambda values: int((values > 0).sum())),
        ).sort_values(["model", "mean_fold_roc_auc_drop"], ascending=[True, False])
        repeated.to_csv(out / "permutation_importance_repeats.csv", index=False)
        fold_importance.to_csv(out / "permutation_importance_folds.csv", index=False)
        importance_summary.to_csv(out / "permutation_importance_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))
    print(f"\nSaved nested predictor group comparison to {out}")


if __name__ == "__main__":
    main()
