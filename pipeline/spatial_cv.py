"""Spatial cross-validation and autocorrelation diagnostic helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from shapely.geometry import MultiPoint
from sklearn.cluster import KMeans


def assign_cluster_grouped_spatial_folds(
    coords: np.ndarray,
    link_distance_m: float = 5000.0,
    n_folds: int = 5,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Construct class-independent, cluster-preserving spatial blocks:
      1. Group all points within `link_distance_m` via single-linkage connected
         components so no mineralized cluster is ever split across folds.
      2. Aggregate components into `n_folds` compact 2D macro-regions via
         size-weighted K-means on component centroids (purely on coordinates).
    Because components are separated by > link_distance_m, any two folds are
    guaranteed to be separated by > link_distance_m without dropping training rows.
    """
    coords = np.asarray(coords, dtype=np.float64)
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    adj = (dmat <= link_distance_m).astype(int)
    n_comp, comp_id = connected_components(adj, directed=False)
    if n_comp < n_folds:
        raise ValueError(f"Only {n_comp} spatial components at {link_distance_m} m; need >= {n_folds}.")

    comp_df = pd.DataFrame({"comp": comp_id, "x": coords[:, 0], "y": coords[:, 1]})
    centroids = comp_df.groupby("comp")[["x", "y"]].mean().values
    weights = comp_df.groupby("comp").size().values.astype(np.float64)

    km = KMeans(n_clusters=n_folds, random_state=random_state, n_init=20).fit(
        centroids, sample_weight=weights
    )
    order = np.lexsort((km.cluster_centers_[:, 1], km.cluster_centers_[:, 0]))
    remap = {int(old): int(new) for new, old in enumerate(order)}
    comp_fold = np.array([remap[int(lbl)] for lbl in km.labels_], dtype=int)
    folds = comp_fold[comp_id]
    return folds, comp_id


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
    """Optional quota-balanced spatial fold assignment (depends on y)."""
    coords = np.asarray(coords, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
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
    pos_idx, neg_idx = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for f in range(n_folds):
        r1, r2 = n + f, n + n_folds + f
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
    """Boolean mask of training samples at least `buffer_m` away from validation points."""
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


def compute_morans_i_lags(
    coords: np.ndarray,
    df: pd.DataFrame,
    cols: list[str],
    lag_bins_m: list[tuple[float, float]] = [(0, 2500), (2500, 5000), (5000, 10000), (10000, 20000)],
) -> pd.DataFrame:
    """Compute Moran's I across distance lag bands for spatial autocorrelation audit."""
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    rows = []
    for col in cols:
        v = df[col].values.astype(np.float64)
        ok = np.isfinite(v)
        vo = v[ok] - v[ok].mean()
        denom = float(np.sum(vo ** 2))
        dm = dmat[np.ix_(ok, ok)]
        rec = {"feature": col, "n_valid": int(ok.sum())}
        for lo, hi in lag_bins_m:
            W = ((dm > lo) & (dm <= hi)).astype(np.float64)
            s0 = float(W.sum())
            I = float((len(vo) / s0) * (vo @ W @ vo) / denom) if (s0 > 0 and denom > 0) else float("nan")
            rec[f"morans_I_{int(lo/1000)}_{int(hi/1000)}km"] = round(I, 4)
        rows.append(rec)
    return pd.DataFrame(rows)


def spatial_fold_diagnostics(
    coords: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    buffer_m: float,
) -> pd.DataFrame:
    """Summarize block dimensions, class counts, separation, and cluster integrity."""
    pos_xy = coords[y == 1]
    pos_f = folds[y == 1]
    pdmat = np.linalg.norm(pos_xy[:, None, :] - pos_xy[None, :, :], axis=2)

    rows = []
    for f in sorted(np.unique(folds)):
        val_mask = folds == f
        tr_mask = buffered_training_mask(coords, folds, int(f), buffer_m)
        min_d = float(cKDTree(coords[val_mask]).query(coords[tr_mask], k=1)[0].min()) if tr_mask.any() else float("nan")
        pts = MultiPoint(list(zip(coords[val_mask, 0], coords[val_mask, 1])))
        minx, miny, maxx, maxy = pts.bounds
        hull_km2 = pts.convex_hull.area / 1e6

        split_pairs = sum(
            1
            for i in range(len(pos_xy))
            for j in range(i + 1, len(pos_xy))
            if pdmat[i, j] < buffer_m and ((pos_f[i] == f) != (pos_f[j] == f))
        )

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
            "block_width_km": round((maxx - minx) / 1000.0, 2),
            "block_height_km": round((maxy - miny) / 1000.0, 2),
            "convex_hull_km2": round(hull_km2, 1),
            "split_deposit_pairs_lt_buffer": int(split_pairs),
        })
    return pd.DataFrame(rows)
