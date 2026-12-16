"""Helpers for balanced, buffered spatial cross-validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix
from shapely.geometry import Point
from shapely.ops import unary_union
from sklearn.cluster import KMeans


def _balanced_quotas(n_samples: int, n_folds: int) -> np.ndarray:
    quotas = np.full(n_folds, n_samples // n_folds, dtype=int)
    quotas[: n_samples % n_folds] += 1
    return quotas


def assign_balanced_spatial_folds(
    coords: np.ndarray,
    y: np.ndarray,
    n_folds: int,
    random_state: int,
) -> np.ndarray:
    """Assign points to compact folds with exact positive and total quotas."""
    coords = np.asarray(coords, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("coords must have shape (n_samples, 2)")
    if len(coords) != len(y):
        raise ValueError("coords and y must have the same length")
    if n_folds < 2 or len(coords) < n_folds:
        raise ValueError("n_folds must be between 2 and the number of samples")

    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos < n_folds or n_neg < n_folds:
        raise ValueError("Each fold requires at least one positive and one negative")
    if not np.isfinite(coords).all():
        raise ValueError("coords contains non-finite values")

    initial = KMeans(
        n_clusters=n_folds,
        random_state=random_state,
        n_init=20,
    ).fit(coords)
    center_order = np.lexsort((initial.cluster_centers_[:, 1], initial.cluster_centers_[:, 0]))
    centers = initial.cluster_centers_[center_order]

    pos_quotas = _balanced_quotas(n_pos, n_folds)
    neg_quotas = _balanced_quotas(n_neg, n_folds)
    total_quotas = pos_quotas + neg_quotas

    n_samples = len(coords)
    n_variables = n_samples * n_folds
    cost = np.sum((coords[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    cost = cost.ravel() / 1_000_000.0

    constraints = lil_matrix((n_samples + 2 * n_folds, n_variables), dtype=np.float64)
    lower = np.zeros(n_samples + 2 * n_folds, dtype=np.float64)
    upper = np.zeros(n_samples + 2 * n_folds, dtype=np.float64)

    for i in range(n_samples):
        row = i
        constraints[row, i * n_folds : (i + 1) * n_folds] = 1
        lower[row] = upper[row] = 1

    for fold in range(n_folds):
        total_row = n_samples + fold
        pos_row = n_samples + n_folds + fold
        constraints[total_row, fold::n_folds] = 1
        constraints[pos_row, fold::n_folds] = (y == 1).astype(float)
        lower[total_row] = upper[total_row] = total_quotas[fold]
        lower[pos_row] = upper[pos_row] = pos_quotas[fold]

    result = milp(
        c=cost,
        integrality=np.ones(n_variables, dtype=int),
        bounds=Bounds(np.zeros(n_variables), np.ones(n_variables)),
        constraints=LinearConstraint(constraints.tocsr(), lower, upper),
        options={"presolve": True},
    )
    if not result.success:
        raise RuntimeError(f"Could not construct balanced spatial folds: {result.message}")

    folds = np.argmax(result.x.reshape(n_samples, n_folds), axis=1).astype(int)
    _validate_fold_quotas(folds, y, pos_quotas, total_quotas)
    return folds


def _validate_fold_quotas(
    folds: np.ndarray,
    y: np.ndarray,
    pos_quotas: np.ndarray,
    total_quotas: np.ndarray,
) -> None:
    for fold in np.unique(folds):
        mask = folds == fold
        if int((y[mask] == 1).sum()) != pos_quotas[fold]:
            raise RuntimeError(f"Fold {fold} does not meet its positive quota")
        if int(mask.sum()) != total_quotas[fold]:
            raise RuntimeError(f"Fold {fold} does not meet its total quota")


def buffered_training_mask(
    coords: np.ndarray,
    folds: np.ndarray,
    test_fold: int,
    buffer_m: float,
) -> np.ndarray:
    """Return training points outside a distance buffer around a test fold."""
    coords = np.asarray(coords, dtype=np.float64)
    folds = np.asarray(folds, dtype=int)
    if buffer_m < 0:
        raise ValueError("buffer_m must be non-negative")

    test_mask = folds == test_fold
    if not test_mask.any():
        raise ValueError(f"Fold {test_fold} does not exist")

    training_mask = ~test_mask
    if buffer_m == 0:
        return training_mask

    test_tree = cKDTree(coords[test_mask])
    nearby = test_tree.query_ball_point(coords[training_mask], r=buffer_m)
    training_indices = np.flatnonzero(training_mask)
    training_mask[training_indices[np.fromiter(
        (len(points) > 0 for points in nearby),
        dtype=bool,
        count=len(nearby),
    )]] = False
    return training_mask


def spatial_fold_diagnostics(
    coords: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    buffer_m: float,
) -> pd.DataFrame:
    """Summarize fold balance and training-validation separation."""
    rows = []
    for fold in sorted(np.unique(folds)):
        test_mask = folds == fold
        training_mask = buffered_training_mask(coords, folds, fold, buffer_m)
        retained_training = coords[training_mask]
        test_coords = coords[test_mask]
        if len(retained_training):
            min_distance = float(cKDTree(test_coords).query(retained_training, k=1)[0].min())
        else:
            min_distance = float("nan")

        rows.append({
            "spatial_fold": int(fold),
            "n_samples": int(test_mask.sum()),
            "n_positives": int((y[test_mask] == 1).sum()),
            "n_negatives": int((y[test_mask] == 0).sum()),
            "n_training_samples": int(training_mask.sum()),
            "n_training_removed_by_buffer": int((~test_mask & ~training_mask).sum()),
            "min_training_validation_distance_m": min_distance,
        })
    return pd.DataFrame(rows)


def spatial_fold_buffer_zones(
    coords: np.ndarray,
    folds: np.ndarray,
    buffer_m: float,
    crs: str,
) -> gpd.GeoDataFrame:
    """Build each fold's union of test-point buffers used to exclude training samples."""
    coords = np.asarray(coords, dtype=np.float64)
    folds = np.asarray(folds, dtype=int)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("coords must have shape (n_samples, 2)")
    if len(coords) != len(folds):
        raise ValueError("coords and folds must have the same length")
    if not len(coords):
        raise ValueError("At least one sample is required")
    if not np.isfinite(coords).all():
        raise ValueError("coords contains non-finite values")
    if buffer_m <= 0:
        raise ValueError("buffer_m must be positive")

    records = []
    for fold in np.unique(folds):
        test_mask = folds == fold
        buffers = [
            Point(x, y).buffer(buffer_m, quad_segs=32)
            for x, y in coords[test_mask]
        ]
        training_mask = buffered_training_mask(coords, folds, int(fold), buffer_m)
        records.append({
            "spatial_fold": int(fold),
            "n_test_points": int(test_mask.sum()),
            "buffer_m": float(buffer_m),
            "n_training_removed_by_buffer": int((~test_mask & ~training_mask).sum()),
            "geometry": unary_union(buffers),
        })
    return gpd.GeoDataFrame(records, geometry="geometry", crs=crs)
