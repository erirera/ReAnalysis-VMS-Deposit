"""
compare_interpolators.py
------------------------
Compares isotropic IDW (p=2, k=12) against alternative IDW parameterizations,
glacial-dispersal anisotropic IDW (75 deg ENE, 90 deg E, 105 deg ESE),
Gaussian kernel smoothing, and Ordinary Kriging (exponential variogram) on
the 1,981 GeoNB till geochemistry stations, plus audits cross-fold shared
till stations in the 5-fold spatial CV split.
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.spatial import cKDTree
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))

import config

ELEMENTS = ["as_ppm", "cu_ppm", "mo_ppm", "pb_ppm", "zn_ppm"]


def run_cv(
    xy: np.ndarray,
    y_val: np.ndarray,
    folds: np.ndarray,
    method: str,
    **kw,
) -> tuple[float, float, float]:
    preds = np.full(len(y_val), np.nan)
    for f in sorted(np.unique(folds)):
        te = folds == f
        tr = ~te
        tr_xy, tr_y = xy[tr], y_val[tr]
        te_xy = xy[te]

        if method == "idw":
            p, k = kw.get("power", 2.0), kw.get("k", 12)
            az, ratio = kw.get("azimuth_deg", None), kw.get("aniso_ratio", 1.0)
            if az is not None and ratio != 1.0:
                th = np.deg2rad(az)
                R = np.array([[np.sin(th), np.cos(th)], [-np.cos(th), np.sin(th)]])
                tr_r, te_r = tr_xy @ R.T, te_xy @ R.T
                tr_r[:, 1] *= ratio
                te_r[:, 1] *= ratio
                d, idx = cKDTree(tr_r).query(te_r, k=min(k, len(tr_r)))
            else:
                d, idx = cKDTree(tr_xy).query(te_xy, k=min(k, len(tr_xy)))
            d = np.maximum(d, 1e-6)
            w = 1.0 / np.power(d, p)
            preds[te] = (w * tr_y[idx]).sum(axis=1) / w.sum(axis=1)

        elif method == "gaussian_kernel":
            bw, k = kw["bandwidth_m"], kw["k"]
            d, idx = cKDTree(tr_xy).query(te_xy, k=min(k, len(tr_xy)))
            w = np.exp(-0.5 * (d / bw) ** 2) + 1e-12
            preds[te] = (w * tr_y[idx]).sum(axis=1) / w.sum(axis=1)

        elif method == "ok_exp":
            rng_m, nugget, k = kw["range_m"], kw["nugget_frac"], kw["k"]
            sill = float(np.var(tr_y))
            c1 = (1.0 - nugget) * sill
            d_nn, idx = cKDTree(tr_xy).query(te_xy, k=min(k, len(tr_xy)))
            out = np.empty(len(te_xy))
            for i in range(len(te_xy)):
                pts, vals = tr_xy[idx[i]], tr_y[idx[i]]
                h = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
                C = c1 * np.exp(-3.0 * h / rng_m)
                np.fill_diagonal(C, sill + 1e-6)
                m = len(pts)
                A = np.ones((m + 1, m + 1))
                A[:m, :m] = C
                A[m, m] = 0.0
                rhs = np.ones(m + 1)
                rhs[:m] = c1 * np.exp(-3.0 * d_nn[i] / rng_m)
                try:
                    sol = np.linalg.solve(A, rhs)
                    out[i] = float(np.dot(sol[:m], vals))
                except np.linalg.LinAlgError:
                    out[i] = float(np.mean(vals))
            preds[te] = out

    return (
        float(np.sqrt(mean_squared_error(y_val, preds))),
        float(mean_absolute_error(y_val, preds)),
        float(r2_score(y_val, preds)),
    )


def main() -> None:
    tg = gpd.read_file(config.TILL_GEOCHEM_GPKG, layer=config.TILL_GEOCHEM_LAYER)
    tg_xy = np.column_stack([tg.geometry.x, tg.geometry.y])

    methods = [
        ("Ordinary Kriging (exp, range=3500m)", "ok_exp", {"range_m": 3500.0, "nugget_frac": 0.25, "k": 16}),
        ("Aniso IDW (75 deg ENE, 2:1)", "idw", {"power": 2.0, "k": 12, "azimuth_deg": 75.0, "aniso_ratio": 2.0}),
        ("Aniso IDW (90 deg E, 2:1)", "idw", {"power": 2.0, "k": 12, "azimuth_deg": 90.0, "aniso_ratio": 2.0}),
        ("Aniso IDW (105 deg ESE, 2:1)", "idw", {"power": 2.0, "k": 12, "azimuth_deg": 105.0, "aniso_ratio": 2.0}),
        ("IDW (p=1, k=12)", "idw", {"power": 1.0, "k": 12}),
        ("IDW (p=2, k=6)", "idw", {"power": 2.0, "k": 6}),
        ("IDW (p=2, k=12) [baseline]", "idw", {"power": 2.0, "k": 12}),
        ("IDW (p=2, k=20)", "idw", {"power": 2.0, "k": 20}),
        ("IDW (p=3, k=12)", "idw", {"power": 3.0, "k": 12}),
        ("Gaussian Kernel (bw=1000m)", "gaussian_kernel", {"bandwidth_m": 1000.0, "k": 20}),
    ]

    kf = KFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
    station_folds = np.empty(len(tg), dtype=int)
    for f, (_, te) in enumerate(kf.split(tg_xy)):
        station_folds[te] = f

    spatial_folds = KMeans(n_clusters=5, random_state=config.RANDOM_STATE, n_init=20).fit_predict(tg_xy)

    rows = []
    for el in ELEMENTS:
        s = tg[el].astype(float).copy()
        ok = s.notna().values
        s[s <= 0] = 0.5 * float(s[s > 0].min())
        lv = np.log10(s.values[ok])
        xy_ok = tg_xy[ok]
        for cv_name, flds in [("station_5fold", station_folds[ok]), ("spatial_block_5fold", spatial_folds[ok])]:
            for cname, mname, kw in methods:
                rmse, mae, r2 = run_cv(xy_ok, lv, flds, mname, **kw)
                rows.append({"cv_scheme": cv_name, "element": el, "method": cname, "rmse": rmse, "mae": mae, "r2": r2})

    df = pd.DataFrame(rows)
    out_csv = config.GEOCHEM_FEATURES_DIR / "interpolation_benchmark.csv"
    df.to_csv(out_csv, index=False)

    summary = (
        df.groupby(["cv_scheme", "method"])[["rmse", "mae", "r2"]]
        .mean()
        .reset_index()
        .sort_values(["cv_scheme", "rmse"])
    )
    summary.to_csv(config.GEOCHEM_FEATURES_DIR / "interpolation_benchmark_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))

    # Audit cross-fold shared till stations in dataset
    fm = pd.read_parquet(config.DATASET_DIR / "labelled_feature_matrix.parquet")
    coords_128 = fm[["x", "y"]].values
    folds_128 = fm["spatial_fold"].values
    _, nn_idx = cKDTree(tg_xy).query(coords_128, k=12)
    audit = []
    for f in range(5):
        v_set = set(nn_idx[folds_128 == f].ravel())
        t_set = set(nn_idx[folds_128 != f].ravel())
        audit.append({
            "spatial_fold": f,
            "val_till_stations": len(v_set),
            "train_till_stations": len(t_set),
            "shared_till_stations": len(v_set & t_set),
        })
    audit_df = pd.DataFrame(audit)
    audit_df.to_csv(config.GEOCHEM_FEATURES_DIR / "till_station_fold_overlap_audit.csv", index=False)
    print("\n=== Till Station Fold Overlap Audit ===")
    print(audit_df.to_string(index=False))


if __name__ == "__main__":
    main()
