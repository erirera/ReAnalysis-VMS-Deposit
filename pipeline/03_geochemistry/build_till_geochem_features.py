"""
build_till_geochem_features.py
------------------------------
Builds aligned 100 m till geochemistry rasters on the canonical 640 x 786
study_boundary.gpkg grid (EPSG:2953, outputs/geochem_features/):

  1. Zero-censoring replacement: per-element values <= 0 replaced by 0.5 * min_positive.
  2. Log10-space IDW interpolation (k=12, power=2):
     - Core 11 elements (>=87% valid, max grid gap <=3.8 km): full-study IDW
       with max_distance=5000 m.
     - Sparse 6 elements (bi, in, tl, mn, cd, sn): bounded IDW (max_distance=3500 m)
       so un-surveyed blocks remain NoData (-9999.0) rather than extrapolating 13-22 km.
  3. Core-11 Centered Log-Ratio (CLR) + PCA (4 PCs) + Factor Analysis (4 factors),
     fit directly on the 1,724 complete core-11 real till sample compositions
     (no interpolation artifacts in PCA/FA fitting), then projected onto the
     100 m core-11 log-IDW grid.
  4. Nearest-sample distance raster (geochem_nearest_sample_m.tif) for QC.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.preprocessing import StandardScaler

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))

from config import (
    STUDY_MASK_100M,
    TILL_GEOCHEM_GPKG, TILL_GEOCHEM_LAYER,
    GEOCHEM_FEATURES_DIR,
    TARGET_HEIGHT, TARGET_WIDTH, NODATA_VALUE, RANDOM_STATE,
)

CORE_11_ELEMENTS = [
    "ag_ppm", "as_ppm", "ba_ppm", "co_ppm", "cu_ppm",
    "fe_ppm", "mo_ppm", "ni_ppm", "pb_ppm", "sb_ppm", "zn_ppm",
]
SPARSE_6_ELEMENTS = ["bi_ppm", "cd_ppm", "in_ppm", "mn_ppm", "sn_ppm", "tl_ppm"]
ALL_17_ELEMENTS = sorted(CORE_11_ELEMENTS + SPARSE_6_ELEMENTS)

def replace_zeros_half_min_pos(series: pd.Series) -> tuple[pd.Series, float]:
    s = series.astype(float).copy()
    pos = s[s > 0]
    min_pos = float(pos.min()) if len(pos) > 0 else 1e-6
    fill_val = 0.5 * min_pos
    s[s <= 0] = fill_val
    return s, fill_val


def idw_interpolate_to_grid(
    sample_xy: np.ndarray,
    values: np.ndarray,
    grid_xy: np.ndarray,
    k: int = 12,
    power: float = 2.0,
    max_distance: float | None = 5000.0,
) -> tuple[np.ndarray, np.ndarray]:
    tree = cKDTree(sample_xy)
    k_eff = min(k, len(sample_xy))
    dists, idx = tree.query(grid_xy, k=k_eff)
    if k_eff == 1:
        dists = dists[:, None]
        idx = idx[:, None]

    nearest_d = dists[:, 0].astype(np.float32)

    if max_distance is not None:
        in_range = dists <= max_distance
        valid_pts = in_range.any(axis=1)
    else:
        in_range = np.ones_like(dists, dtype=bool)
        valid_pts = np.ones(len(grid_xy), dtype=bool)

    out = np.full(len(grid_xy), np.nan, dtype=np.float32)
    d_sub = dists[valid_pts]
    i_sub = idx[valid_pts]
    m_sub = in_range[valid_pts]

    exact = d_sub[:, 0] == 0
    vals_sub = np.empty(len(d_sub), dtype=np.float64)
    if exact.any():
        vals_sub[exact] = values[i_sub[exact, 0]]
    if (~exact).any():
        d_nz = np.where(m_sub[~exact], d_sub[~exact], np.inf)
        w = 1.0 / np.power(d_nz, power)
        w_sum = w.sum(axis=1)
        vals_sub[~exact] = (w * values[i_sub[~exact]]).sum(axis=1) / w_sum

    out[valid_pts] = vals_sub.astype(np.float32)
    return out, nearest_d


def clr_transform(X_pos: np.ndarray) -> np.ndarray:
    """Centered log-ratio transform on strictly positive compositional rows."""
    log_x = np.log(X_pos)
    return log_x - log_x.mean(axis=1, keepdims=True)


def _write_tif(path: Path, arr_2d: np.ndarray, profile: dict) -> None:
    p = profile.copy()
    p.update(driver="GTiff", count=1, dtype="float32", nodata=NODATA_VALUE, compress="deflate")
    out = np.where(np.isfinite(arr_2d), arr_2d, NODATA_VALUE).astype(np.float32)
    with rasterio.open(path, "w", **p) as dst:
        dst.write(out, 1)


def build_geochem(out_dir: Path = GEOCHEM_FEATURES_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with rasterio.open(STUDY_MASK_100M) as msrc:
        study_mask = msrc.read(1) == 1
        transform = msrc.transform
        profile = msrc.profile.copy()

    rr, cc = np.where(study_mask)
    xs, ys = rasterio.transform.xy(transform, rr, cc)
    grid_xy = np.column_stack([xs, ys])

    tg = gpd.read_file(TILL_GEOCHEM_GPKG, layer=TILL_GEOCHEM_LAYER)
    tg_clean = tg.copy()

    rep_rows = []
    for col in ALL_17_ELEMENTS:
        replaced, fill_val = replace_zeros_half_min_pos(tg[col])
        tg_clean[col] = replaced
        rep_rows.append({
            "element": col,
            "tier": "core_11" if col in CORE_11_ELEMENTS else "sparse_6",
            "valid_n": int(tg[col].notna().sum()),
            "valid_pct": round(100.0 * tg[col].notna().mean(), 2),
            "zero_replacement_val": fill_val,
        })

    # Nearest till sample distance across all 1,981 stations
    all_xy = np.column_stack([tg_clean.geometry.x, tg_clean.geometry.y])
    _, d_any = idw_interpolate_to_grid(all_xy, np.zeros(len(all_xy)), grid_xy, k=1, max_distance=None)
    d_grid = np.full((TARGET_HEIGHT, TARGET_WIDTH), np.nan, dtype=np.float32)
    d_grid[rr, cc] = d_any
    _write_tif(out_dir / "geochem_nearest_sample_m.tif", d_grid, profile)

    # Interpolate each element in log10 space
    core_log10_grids = {}
    for row in rep_rows:
        col = row["element"]
        is_core = col in CORE_11_ELEMENTS
        max_dist = 5000.0 if is_core else 3500.0

        sub = tg_clean[tg_clean[col].notna()]
        s_xy = np.column_stack([sub.geometry.x, sub.geometry.y])
        s_log10 = np.log10(sub[col].values.astype(np.float64))

        interp_vals, _ = idw_interpolate_to_grid(
            s_xy, s_log10, grid_xy, k=12, power=2.0, max_distance=max_dist
        )
        arr_2d = np.full((TARGET_HEIGHT, TARGET_WIDTH), np.nan, dtype=np.float32)
        arr_2d[rr, cc] = interp_vals

        tif_name = f"geochem_{col}_log10_idw.tif"
        _write_tif(out_dir / tif_name, arr_2d, profile)

        valid_px = int(np.isfinite(interp_vals).sum())
        row["max_idw_dist_m"] = max_dist
        row["grid_valid_px"] = valid_px
        row["grid_valid_pct"] = round(100.0 * valid_px / len(grid_xy), 2)
        if is_core:
            core_log10_grids[col] = interp_vals

    pd.DataFrame(rep_rows).to_csv(out_dir / "geochem_preprocessing_summary.csv", index=False)

    # CLR-PCA and CLR-Factor Analysis fit strictly on complete core-11 real till points
    core_complete = tg_clean[tg_clean[CORE_11_ELEMENTS].notna().all(axis=1)].copy()
    X_pts_pos = core_complete[CORE_11_ELEMENTS].values.astype(np.float64)
    X_pts_clr = clr_transform(X_pts_pos)

    scaler = StandardScaler().fit(X_pts_clr)
    X_pts_std = scaler.transform(X_pts_clr)

    n_comp = 4
    pca = PCA(n_components=n_comp, random_state=RANDOM_STATE).fit(X_pts_std)
    fa = FactorAnalysis(n_components=n_comp, random_state=RANDOM_STATE).fit(X_pts_std)

    loadings = pd.DataFrame(index=CORE_11_ELEMENTS)
    for i in range(n_comp):
        loadings[f"PCA_PC{i+1}"] = pca.components_[i]
    for i in range(n_comp):
        loadings[f"FA_Factor{i+1}"] = fa.components_[i]
    loadings.to_csv(out_dir / "geochem_core11_clr_loadings.csv")

    # Project 100 m core-11 log10-IDW grid into CLR -> StandardScaler -> PCA / FA
    grid_pos = np.column_stack([np.power(10.0, core_log10_grids[c]) for c in CORE_11_ELEMENTS])
    grid_ok = np.isfinite(grid_pos).all(axis=1)
    grid_clr = clr_transform(grid_pos[grid_ok])
    grid_std = scaler.transform(grid_clr)

    pca_scores = pca.transform(grid_std)
    fa_scores = fa.transform(grid_std)

    for i in range(n_comp):
        for prefix, scores in [("pca_pc", pca_scores), ("fa_factor", fa_scores)]:
            g2d = np.full((TARGET_HEIGHT, TARGET_WIDTH), np.nan, dtype=np.float32)
            vals = np.full(len(grid_xy), np.nan, dtype=np.float32)
            vals[grid_ok] = scores[:, i].astype(np.float32)
            g2d[rr, cc] = vals
            _write_tif(out_dir / f"geochem_{prefix}{i+1}.tif", g2d, profile)

    print(f"Core-11 CLR-PCA explained variance: {[round(float(x), 4) for x in pca.explained_variance_ratio_]}")
    print(f"Generated 26 aligned 100 m geochemistry rasters + summaries in {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 100 m till geochemistry rasters.")
    parser.add_argument("--out-dir", type=Path, default=GEOCHEM_FEATURES_DIR)
    args = parser.parse_args()
    build_geochem(args.out_dir.resolve())


if __name__ == "__main__":
    main()
