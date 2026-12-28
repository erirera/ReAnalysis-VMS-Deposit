"""Exploratory spatial-CV sensitivity to removing training negative labels."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))

from config import DATASET_DIR, RANDOM_STATE, ROOT, SPATIAL_CV_BUFFER_M
from spatial_cv import buffered_training_mask


REMOVAL_RATES = (0.10, 0.20)
N_REPEATS = 10


def remove_training_negatives(
    train_mask: np.ndarray,
    labels: np.ndarray,
    rate: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Drop a reproducible subset of negatives from training only."""
    if not 0 <= rate < 1:
        raise ValueError("Removal rate must be in [0, 1).")
    negative_indices = np.flatnonzero(train_mask & (labels == 0))
    count = int(round(rate * len(negative_indices)))
    dropped = np.random.default_rng(seed).permutation(negative_indices)[:count]
    keep = train_mask.copy()
    keep[dropped] = False
    return keep, dropped


def make_model(name: str, seed: int, n_negative: int, n_positive: int):
    if name == "random_forest":
        model = RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, max_features="sqrt",
            class_weight="balanced", random_state=seed, n_jobs=1,
        )
    elif name == "xgboost":
        model = XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05,
            scale_pos_weight=n_negative / n_positive, eval_metric="logloss",
            random_state=seed, n_jobs=1,
        )
    else:
        raise ValueError(f"Unknown model: {name}")
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), model)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core11", action="store_true", help="Exclude the six sparse-element predictors.")
    args = parser.parse_args()
    frame = pd.read_parquet(DATASET_DIR / "labelled_feature_matrix.parquet")
    names = pd.read_csv(DATASET_DIR / "feature_names.csv", header=None)[0].tolist()
    if args.core11:
        from build_dataset import FEATURE_RASTERS
        from build_preliminary_maps import select_features

        if names != [name for name, _ in FEATURE_RASTERS]:
            raise ValueError("Feature manifest does not match canonical raster order.")
        names = [name for name, _ in select_features(FEATURE_RASTERS, "core11")]
    X = frame[names].to_numpy(dtype=float)
    labels = frame["label"].to_numpy()
    coords = frame[["x", "y"]].to_numpy(dtype=float)
    folds = frame["spatial_fold"].to_numpy()
    if len(set(names)) != len(names) or frame["point_id"].duplicated().any():
        raise ValueError("Feature names and point IDs must be unique.")
    if set(labels) != {0, 1} or not np.isfinite(coords).all() or np.isinf(X).any():
        raise ValueError("Expected binary labels, finite coordinates, and no infinite predictors.")
    if pd.isna(folds).any() or len(np.unique(folds)) < 2:
        raise ValueError("Expected at least two nonmissing spatial folds.")

    metrics, predictions, removals = [], [], []
    for fold in sorted(np.unique(folds)):
        val_mask = folds == fold
        train_mask = buffered_training_mask(coords, folds, int(fold), SPATIAL_CV_BUFFER_M)
        if set(labels[val_mask]) != {0, 1} or set(labels[train_mask]) != {0, 1}:
            raise ValueError(f"Fold {fold} requires both classes in training and validation.")

        for repeat in range(N_REPEATS):
            selection_seed = RANDOM_STATE + int(fold) * N_REPEATS + repeat
            for rate in (0.0, *REMOVAL_RATES):
                keep, dropped = remove_training_negatives(train_mask, labels, rate, selection_seed)
                n_neg, n_pos = int((labels[keep] == 0).sum()), int((labels[keep] == 1).sum())
                if n_neg == 0 or n_pos == 0:
                    raise ValueError(f"Fold {fold} has only one class after removal.")
                for i in dropped:
                    removals.append({
                        "fold": fold, "repeat": repeat, "removal_rate": rate,
                        "point_id": frame.iloc[i]["point_id"],
                    })
                for name in ("random_forest", "xgboost"):
                    model = make_model(name, RANDOM_STATE + int(fold), n_neg, n_pos)
                    model.fit(X[keep], labels[keep])
                    probabilities = model.predict_proba(X[val_mask])[:, 1]
                    record = {
                        "model": name, "fold": fold, "repeat": repeat, "removal_rate": rate,
                        "train_positive_n": n_pos, "train_negative_n": n_neg,
                        "removed_negative_n": len(dropped),
                        "validation_positive_n": int((labels[val_mask] == 1).sum()),
                        "validation_negative_n": int((labels[val_mask] == 0).sum()),
                        "roc_auc": roc_auc_score(labels[val_mask], probabilities),
                        "average_precision": average_precision_score(labels[val_mask], probabilities),
                    }
                    metrics.append(record)
                    for index, probability in zip(np.flatnonzero(val_mask), probabilities):
                        predictions.append({
                            "model": name, "fold": fold, "repeat": repeat, "removal_rate": rate,
                            "point_id": frame.iloc[index]["point_id"],
                            "label": labels[index], "score": probability,
                        })

    results = pd.DataFrame(metrics)
    baselines = results[results["removal_rate"] == 0][
        ["model", "fold", "repeat", "roc_auc", "average_precision"]
    ].rename(columns={"roc_auc": "baseline_roc_auc", "average_precision": "baseline_average_precision"})
    paired = results.merge(baselines, on=["model", "fold", "repeat"], validate="many_to_one")
    paired["roc_auc_change"] = paired["roc_auc"] - paired["baseline_roc_auc"]
    paired["average_precision_change"] = paired["average_precision"] - paired["baseline_average_precision"]
    per_repeat = paired.groupby(["model", "removal_rate", "repeat"], as_index=False)[
        ["roc_auc", "average_precision", "roc_auc_change", "average_precision_change"]
    ].mean()
    summary = per_repeat.groupby(["model", "removal_rate"])[
        ["roc_auc", "average_precision", "roc_auc_change", "average_precision_change"]
    ].agg(["mean", "min", "max"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]

    out = ROOT / "outputs" / ("negative_label_sensitivity_core11" if args.core11 else "negative_label_sensitivity")
    out.mkdir(parents=True, exist_ok=True)
    paired.to_csv(out / "fold_metrics.csv", index=False)
    per_repeat.to_csv(out / "repeat_metrics.csv", index=False)
    summary.reset_index().to_csv(out / "summary.csv", index=False)
    pd.DataFrame(predictions).to_csv(out / "validation_predictions.csv", index=False)
    pd.DataFrame(removals).to_csv(out / "removed_training_negatives.csv", index=False)
    if args.core11:
        pd.DataFrame({"feature": names}).to_csv(out / "feature_names.csv", index=False)
    print(summary.round(4).to_string())
    print(f"\nSaved exploratory sensitivity results to {out}")


if __name__ == "__main__":
    main()
