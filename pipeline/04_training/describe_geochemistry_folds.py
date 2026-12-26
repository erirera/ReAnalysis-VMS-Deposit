"""Describe geochemical feature coverage and distributions across spatial folds."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))

from config import DATASET_DIR, ROOT, SPATIAL_CV_BUFFER_M
from spatial_cv import buffered_training_mask


def describe_values(values: np.ndarray, reference: np.ndarray) -> dict[str, float | int]:
    """Compare observed values to the training-fold 5th and 95th percentiles."""
    valid = values[np.isfinite(values)]
    ref = reference[np.isfinite(reference)]
    if len(ref) < 2:
        raise ValueError("At least two observed training values are required per feature.")
    low, high = np.quantile(ref, [0.05, 0.95])
    return {
        "total_n": len(values),
        "valid_n": len(valid),
        "missing_n": len(values) - len(valid),
        "median": float(np.median(valid)) if len(valid) else float("nan"),
        "train_p05": float(low),
        "train_p95": float(high),
        "below_train_p05_n": int(np.count_nonzero(valid < low)),
        "above_train_p95_n": int(np.count_nonzero(valid > high)),
    }


def main() -> None:
    frame = pd.read_parquet(DATASET_DIR / "labelled_feature_matrix.parquet")
    names = pd.read_csv(DATASET_DIR / "feature_names.csv", header=None)[0].tolist()
    features = [name for name in names if name.startswith("geochem_")]
    if not features or len(set(features)) != len(features):
        raise ValueError("Expected distinct geochemical feature names.")
    values = frame[features].to_numpy(dtype=float)
    labels = frame["label"].to_numpy()
    folds = frame["spatial_fold"].to_numpy()
    coords = frame[["x", "y"]].to_numpy(dtype=float)
    if set(labels) != {0, 1} or pd.isna(folds).any() or len(np.unique(folds)) < 2:
        raise ValueError("Expected binary labels and at least two valid spatial folds.")
    if np.isinf(values).any() or not np.isfinite(coords).all():
        raise ValueError("Expected finite coordinates and no infinite feature values.")

    feature_rows, coverage_rows = [], []
    for fold in sorted(np.unique(folds)):
        validation = folds == fold
        training = buffered_training_mask(coords, folds, int(fold), SPATIAL_CV_BUFFER_M)
        if set(labels[training]) != {0, 1} or set(labels[validation]) != {0, 1}:
            raise ValueError(f"Fold {fold} requires both classes in training and validation.")
        for split, mask in (("train", training), ("validation", validation)):
            for label in (0, 1):
                group = mask & (labels == label)
                distance = frame.loc[group, "geochem_nearest_sample_m"].to_numpy(dtype=float)
                observed = distance[np.isfinite(distance)]
                missing = np.isnan(values[group]).sum(axis=1)
                coverage_rows.append({
                    "fold": fold, "split": split, "label": label,
                    "locations_n": int(group.sum()),
                    "locations_with_missing_geochemistry_n": int((missing > 0).sum()),
                    "missing_geochemistry_values_n": int(missing.sum()),
                    "nearest_any_till_valid_n": len(observed),
                    "nearest_any_till_median_m": float(np.median(observed)) if len(observed) else float("nan"),
                    "nearest_any_till_max_m": float(np.max(observed)) if len(observed) else float("nan"),
                })
                for j, feature in enumerate(features):
                    feature_rows.append({
                        "fold": fold, "split": split, "label": label, "feature": feature,
                        **describe_values(values[group, j], values[training, j]),
                    })

    out = ROOT / "outputs" / "label_diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(feature_rows).to_csv(out / "geochemistry_fold_distributions.csv", index=False)
    pd.DataFrame(coverage_rows).to_csv(out / "geochemistry_fold_coverage.csv", index=False)
    print(f"Saved descriptive geochemical fold diagnostics to {out}")


if __name__ == "__main__":
    main()
