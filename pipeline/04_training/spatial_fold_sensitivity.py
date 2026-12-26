"""Compare existing and class-constrained five-fold arrangements."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from negative_label_sensitivity import make_model

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))

from config import DATASET_DIR, RANDOM_STATE, ROOT, SPATIAL_CV_BUFFER_M
from spatial_cv import buffered_training_mask


def align_assignments(frame: pd.DataFrame, assignments: pd.DataFrame) -> pd.DataFrame:
    """Reject missing, stale, or inconsistent saved assignments."""
    columns = ["point_id", "label", "x", "y", "spatial_cluster_5km", "spatial_fold"]
    if frame["point_id"].duplicated().any() or assignments["point_id"].duplicated().any():
        raise ValueError("Point IDs must be unique.")
    if set(frame["point_id"]) != set(assignments["point_id"]):
        raise ValueError("Fold assignment point IDs do not match the dataset.")
    joined = frame[columns].merge(assignments, on="point_id", validate="one_to_one",
                                  suffixes=("_dataset", "_assignment"), sort=False)
    for column in ("label", "x", "y", "spatial_cluster_5km"):
        if not np.array_equal(joined[f"{column}_dataset"], joined[f"{column}_assignment"]):
            raise ValueError(f"Saved fold assignment has stale {column} values.")
    if not np.array_equal(joined["spatial_fold"], joined["existing_5"]):
        raise ValueError("Saved primary folds differ from the current dataset.")
    if joined[["existing_5", "candidate_5"]].isna().any().any():
        raise ValueError("Fold assignments must not be missing.")
    return joined


def evaluate(frame: pd.DataFrame, assignments: pd.DataFrame, names: list[str]):
    joined = align_assignments(frame, assignments)
    if names != list(dict.fromkeys(names)) or not names:
        raise ValueError("Feature names must be distinct and nonempty.")
    features = frame[names].to_numpy(dtype=float)
    labels = frame["label"].to_numpy()
    coords = frame[["x", "y"]].to_numpy(dtype=float)
    if set(labels) != {0, 1} or np.isinf(features).any() or not np.isfinite(coords).all():
        raise ValueError("Expected binary labels, finite coordinates, and no infinite predictors.")
    metrics, predictions = [], []
    for scenario in ("existing_5", "candidate_5"):
        folds = joined[scenario].to_numpy()
        if set(folds) != set(range(5)):
            raise ValueError(f"{scenario} must contain exactly folds 0-4.")
        if pd.DataFrame({"cluster": frame["spatial_cluster_5km"], "fold": folds}).groupby(
            "cluster"
        )["fold"].nunique().max() != 1:
            raise ValueError(f"{scenario} splits a spatial component.")
        for fold in range(5):
            validation = folds == fold
            training = buffered_training_mask(coords, folds, fold, SPATIAL_CV_BUFFER_M)
            if set(labels[validation]) != {0, 1} or set(labels[training]) != {0, 1}:
                raise ValueError(f"{scenario} fold {fold} requires both classes.")
            if (np.sum(~validation & ~training)) != 0:
                raise ValueError(f"{scenario} fold {fold} is not separated by 5 km.")
            positive = int((labels[training] == 1).sum())
            negative = int((labels[training] == 0).sum())
            for model_name in ("random_forest", "xgboost"):
                model = make_model(model_name, RANDOM_STATE + fold, negative, positive)
                model.fit(features[training], labels[training])
                score = model.predict_proba(features[validation])[:, 1]
                metrics.append({
                    "scenario": scenario, "model": model_name, "fold": fold,
                    "train_positive_n": positive, "train_negative_n": negative,
                    "validation_positive_n": int((labels[validation] == 1).sum()),
                    "validation_negative_n": int((labels[validation] == 0).sum()),
                    "validation_positive_fraction": float(labels[validation].mean()),
                    "roc_auc": roc_auc_score(labels[validation], score),
                    "average_precision": average_precision_score(labels[validation], score),
                })
                for index, value in zip(np.flatnonzero(validation), score):
                    predictions.append({
                        "scenario": scenario, "model": model_name, "fold": fold,
                        "point_id": frame.iloc[index]["point_id"],
                        "label": labels[index], "score": value,
                    })
    return pd.DataFrame(metrics), pd.DataFrame(predictions)


def main() -> None:
    frame = pd.read_parquet(DATASET_DIR / "labelled_feature_matrix.parquet")
    names = pd.read_csv(DATASET_DIR / "feature_names.csv", header=None)[0].tolist()
    assignments = pd.read_csv(
        ROOT / "outputs" / "spatial_fold_comparison" / "fold_assignments.csv",
        float_precision="round_trip",
    )
    metrics, predictions = evaluate(frame, assignments, names)
    summary = metrics.groupby(["scenario", "model"], as_index=False).agg(
        mean_fold_roc_auc=("roc_auc", "mean"), min_fold_roc_auc=("roc_auc", "min"),
        max_fold_roc_auc=("roc_auc", "max"),
        mean_fold_average_precision=("average_precision", "mean"),
        mean_fold_positive_fraction=("validation_positive_fraction", "mean"),
    )
    out = ROOT / "outputs" / "spatial_fold_sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "fold_metrics.csv", index=False)
    predictions.to_csv(out / "validation_predictions.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.round(4).to_string(index=False))
    print(f"\nSaved preliminary fold sensitivity to {out}")


if __name__ == "__main__":
    main()
