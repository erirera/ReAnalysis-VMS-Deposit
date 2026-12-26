"""Balanced, buffered spatial cross-validation helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix
from sklearn.cluster import KMeans


def _balanced_quotas(n_samples: int, n_folds: int) -> np.ndarray:
    quotas = np.full(n_folds, n_samples // n_folds, dtype=int)
    quotas[: n_samples % n_folds] += 1
    return quotas


def assign_balanced_spatial_folds(
    coords: np.ndarray,
    y: np.ndarray,
    n_folds: int = 5,
    random_state: int = 42,
) -> np.ndarray:
    """Assign points to compact spatial folds with exact class and sample quotas."""
    coords = np.asarray(coords, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos < n_folds or n_neg < n_folds:
        raise ValueError("Each fold requires at least one positive and one negative sample.")

    km = KMeans(n_clusters=n_folds, random_state=random_state, n_init=20).fit(coords)
    order = np.lexsort((km.cluster_centers_[:, 1], km.cluster_centers_[:, 0]))
    centers = km.cluster_centers_[order]

    pos_quotas = _balanced_quotas(n_pos, n_folds)
    neg_quotas = _balanced_quotas(n_neg, n_folds)

    n = len(coords)
    n_vars = n * n_folds
    cost = (np.sum((coords[:, None, :] - centers[None, :, :]) ** 2, axis=2).ravel()) / 1_000_000.0

    A = lil_matrix((n + 2 * n_folds, n_vars), dtype=np.float64)
    lo = np.zeros(n + 2 * n_folds, dtype=np.float64)
    hi = np.zeros(n + 2 * n_folds, dtype=np.float64)

    for i in range(n):
        A[i, i * n_folds : (i + 1) * n_folds] = 1.0
        lo[i] = hi[i] = 1.0

    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    for f in range(n_folds):
        r1 = n + f
        r2 = n + n_folds + f
        A[r1, pos_idx * n_folds + f] = 1.0
        lo[r1] = hi[r1] = float(pos_quotas[f])
        A[r2, neg_idx * n_folds + f] = 1.0
        lo[r2] = hi[r2] = float(neg_quotas[f])

    res = milp(
        c=cost,
        integrality=np.ones(n_vars, dtype=int),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(A.tocsc(), lo, hi),
    )
    if not res.success:
        raise RuntimeError(f"MILP spatial fold assignment failed: {res.message}")
    return res.x.reshape(n, n_folds).argmax(axis=1).astype(int)


def buffered_training_mask(
    coords: np.ndarray,
    folds: np.ndarray,
    val_fold: int,
    buffer_m: float,
) -> np.ndarray:
    """Boolean mask of training samples at least buffer_m away from validation points."""
    val_mask = folds == val_fold
    train_mask = ~val_mask
    if buffer_m <= 0 or not val_mask.any() or not train_mask.any():
        return train_mask

    tree = cKDTree(coords[val_mask])
    near = tree.query_ball_point(coords[train_mask], r=buffer_m)
    train_idx = np.flatnonzero(train_mask)
    drop = np.fromiter((len(hits) > 0 for hits in near), dtype=bool, count=len(near))
    train_mask[train_idx[drop]] = False
    return train_mask


def spatial_fold_diagnostics(
    coords: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    buffer_m: float,
) -> pd.DataFrame:
    """Summarize per-fold validation counts and buffered training separation."""
    rows = []
    for f in sorted(np.unique(folds)):
        val_mask = folds == f
        tr_mask = buffered_training_mask(coords, folds, int(f), buffer_m)
        min_d = float(cKDTree(coords[val_mask]).query(coords[tr_mask], k=1)[0].min()) if tr_mask.any() else float("nan")
        rows.append({
            "spatial_fold": int(f),
            "val_total": int(val_mask.sum()),
            "val_pos": int((y[val_mask] == 1).sum()),
            "val_neg": int((y[val_mask] == 0).sum()),
            "train_kept": int(tr_mask.sum()),
            "train_pos": int((y[tr_mask] == 1).sum()),
            "train_neg": int((y[tr_mask] == 0).sum()),
            "removed_by_buffer": int((~val_mask & ~tr_mask).sum()),
            "min_train_val_dist_m": round(min_d, 1),
        })
    return pd.DataFrame(rows)
