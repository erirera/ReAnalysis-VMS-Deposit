"""Exploratory spatial-CV comparison of predictor groups."""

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


def predictor_groups(names: list[str]) -> dict[str, list[str]]:
    """Keep feature order identical to the training dataset."""
    groups: dict[str, list[str]] = {"geophysics": [], "geochemistry": [], "geology": []}
    if len(set(names)) != len(names):
        raise ValueError("Feature names must be unique.")
    for name in names:
        if name.startswith(("gra_", "mag_", "rad_")):
            groups["geophysics"].append(name)
        elif name.startswith("geochem_"):
            groups["geochemistry"].append(name)
        elif name.startswith(("geol_", "dist_", "fault_")):
            groups["geology"].append(name)
        else:
            raise ValueError(f"Unknown feature group for {name}.")
    if any(not members for members in groups.values()):
        raise ValueError("Each predictor group must have at least one feature.")
    groups["geophysics_geochemistry"] = [
        name for name in names if name in groups["geophysics"] or name in groups["geochemistry"]
    ]
    groups["integrated"] = names.copy()
    return groups


def main() -> None:
    frame = pd.read_parquet(DATASET_DIR / "labelled_feature_matrix.parquet")
    names = pd.read_csv(DATASET_DIR / "feature_names.csv", header=None)[0].tolist()
    groups = predictor_groups(names)
    if frame["point_id"].duplicated().any():
        raise ValueError("Point IDs must be unique.")
    X = frame[names].to_numpy(dtype=float)
    labels = frame["label"].to_numpy()
    coords = frame[["x", "y"]].to_numpy(dtype=float)
    folds = frame["spatial_fold"].to_numpy()
    if set(labels) != {0, 1} or not np.isfinite(coords).all() or np.isinf(X).any():
        raise ValueError("Expected binary labels, finite coordinates, and no infinite predictors.")
    if pd.isna(folds).any() or len(np.unique(folds)) < 2:
        raise ValueError("Expected at least two nonmissing spatial folds.")

    metrics, predictions = [], []
    for fold in sorted(np.unique(folds)):
        val = folds == fold
        train = buffered_training_mask(coords, folds, int(fold), SPATIAL_CV_BUFFER_M)
        if set(labels[val]) != {0, 1} or set(labels[train]) != {0, 1}:
            raise ValueError(f"Fold {fold} requires both classes in training and validation.")
        n_neg, n_pos = int((labels[train] == 0).sum()), int((labels[train] == 1).sum())
        for group, features in groups.items():
            values = frame[features].to_numpy(dtype=float)
            for name in ("random_forest", "xgboost"):
                model = make_model(name, RANDOM_STATE + int(fold), n_neg, n_pos)
                model.fit(values[train], labels[train])
                scores = model.predict_proba(values[val])[:, 1]
                metrics.append({
                    "model": name, "predictor_group": group, "fold": fold,
                    "feature_count": len(features),
                    "train_positive_n": n_pos, "train_negative_n": n_neg,
                    "validation_positive_n": int((labels[val] == 1).sum()),
                    "validation_negative_n": int((labels[val] == 0).sum()),
                    "roc_auc": roc_auc_score(labels[val], scores),
                    "average_precision": average_precision_score(labels[val], scores),
                })
                for index, score in zip(np.flatnonzero(val), scores):
                    predictions.append({
                        "model": name, "predictor_group": group, "fold": fold,
                        "point_id": frame.iloc[index]["point_id"],
                        "label": labels[index], "score": score,
                    })

    results = pd.DataFrame(metrics)
    summary = results.groupby(["model", "predictor_group", "feature_count"], as_index=False).agg(
        mean_fold_roc_auc=("roc_auc", "mean"),
        min_fold_roc_auc=("roc_auc", "min"),
        max_fold_roc_auc=("roc_auc", "max"),
        mean_fold_average_precision=("average_precision", "mean"),
    )
    manifest = pd.DataFrame([
        {"predictor_group": group, "feature": feature}
        for group, features in groups.items() for feature in features
    ])
    out = ROOT / "outputs" / "predictor_group_comparison"
    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out / "fold_metrics.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(predictions).to_csv(out / "validation_predictions.csv", index=False)
    manifest.to_csv(out / "feature_groups.csv", index=False)
    print(summary.round(4).to_string(index=False))
    print(f"\nSaved exploratory predictor group comparisons to {out}")


if __name__ == "__main__":
    main()
