"""
build_geology_features.py
-------------------------
Builds aligned 100 m geological and structural feature rasters on the canonical
640 x 786 study_boundary.gpkg grid (EPSG:2953), and exposes `assign_geologic_unit`
for two-step point assignment (`within` first, then `sjoin_nearest` up to 200 m).

Outputs (outputs/geology_features/):
  - geol_unit_lookup.csv
  - geol_unit_id.tif
  - geol_is_tetagouche.tif
  - geol_is_california_lake.tif
  - geol_is_vms_host_group.tif       (Tetagouche / California Lake / Sheephouse Brook)
  - geol_is_cover_or_intrusive.tif   (Granite / Upsalquitch Gabbro / Silurian / Dev / Carb)
  - dist_faults_m.tif                (Faults.gpkg layer='fault_lines')
  - fault_density_2km.tif            (Gaussian-smoothed fault presence, sigma=1 km)
  - dist_contacts_m.tif              (geologic_contacts.gpkg)
  - dist_vms_host_contact_m.tif      (distance to boundary of VMS host-group polygons)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from scipy.ndimage import distance_transform_edt, gaussian_filter

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))

from config import (
    STUDY_MASK_100M,
    GEOLOGIC_MAP_GPKG, GEOLOGIC_MAP_LAYER,
    GEOLOGIC_CONTACTS_GPKG, GEOLOGIC_CONTACTS_LAYER,
    FAULTS_GPKG, FAULTS_LAYER,
    VMS_LABELS_GPKG, VMS_LABELS_LAYER,
    NO_VMS_LABELS_GPKG, NO_VMS_LABELS_LAYER,
    GEOLOGY_FEATURES_DIR,
    TARGET_CRS, TARGET_WIDTH, TARGET_HEIGHT, TARGET_BOUNDS,
    TARGET_RESOLUTION_M, NODATA_VALUE,
)

VMS_HOST_UNITS = {"Tetagouche Group", "California Lake Group", "Sheephouse Brook Group"}
COVER_OR_INTRUSIVE_UNITS = {
    "Granite", "Upsalquitch Gabbro", "Carboniferous", "Silurian", "Upper Silurian-Devonian"
}


def assign_geologic_unit(
    points_gdf: gpd.GeoDataFrame,
    geol_gdf: gpd.GeoDataFrame | None = None,
    max_distance: float = 200.0,
) -> pd.DataFrame:
    """
    Two-step geologic unit assignment for point geometries:
      1. Spatial join with predicate='within'
      2. Fallback via sjoin_nearest(..., max_distance=max_distance) for points in
         narrow contact digitization slivers.
    """
    if geol_gdf is None:
        geol_gdf = gpd.read_file(GEOLOGIC_MAP_GPKG, layer=GEOLOGIC_MAP_LAYER)

    pts = points_gdf.copy()
    if str(pts.crs) != TARGET_CRS:
        pts = pts.to_crs(TARGET_CRS)
    if str(geol_gdf.crs) != TARGET_CRS:
        geol_gdf = geol_gdf.to_crs(TARGET_CRS)

    pts = pts.reset_index(drop=True)
    pts["_orig_idx"] = pts.index
    gm_sub = geol_gdf[["geologic unit", "geometry"]].copy()

    # Step 1: strict within
    joined = gpd.sjoin(pts[["_orig_idx", "geometry"]], gm_sub, how="left", predicate="within")
    joined = joined.drop_duplicates(subset=["_orig_idx"], keep="first").set_index("_orig_idx")

    assigned = pd.Series(joined["geologic unit"], index=pts.index, dtype="object")
    method = pd.Series(np.where(assigned.notna(), "within", "unassigned"), index=pts.index, dtype="object")
    dist_m = pd.Series(np.where(assigned.notna(), 0.0, np.nan), index=pts.index, dtype="float64")

    # Step 2: nearest-polygon fallback within max_distance
    missing_idx = pts.index[assigned.isna()]
    if len(missing_idx) > 0:
        near = gpd.sjoin_nearest(
            pts.loc[missing_idx, ["_orig_idx", "geometry"]],
            gm_sub,
            how="left",
            max_distance=max_distance,
            distance_col="_nearest_dist_m",
        )
        near = near.drop_duplicates(subset=["_orig_idx"], keep="first").set_index("_orig_idx")
        filled = near["geologic unit"].notna()
        for idx in near.index[filled]:
            assigned.loc[idx] = near.loc[idx, "geologic unit"]
            method.loc[idx] = "nearest_fallback"
            dist_m.loc[idx] = float(near.loc[idx, "_nearest_dist_m"])

    return pd.DataFrame({
        "geologic_unit": assigned,
        "assignment_method": method,
        "fallback_distance_m": dist_m,
    }, index=points_gdf.index)


def _write_tif(path: Path, arr: np.ndarray, profile: dict, dtype: str, nodata) -> None:
    p = profile.copy()
    p.update(driver="GTiff", count=1, dtype=dtype, nodata=nodata, compress="deflate")
    with rasterio.open(path, "w", **p) as dst:
        dst.write(arr.astype(dtype), 1)


def build_features(out_dir: Path = GEOLOGY_FEATURES_DIR, max_sliver_dist_m: float = 200.0) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with rasterio.open(STUDY_MASK_100M) as msrc:
        study_mask = msrc.read(1) == 1
        transform = msrc.transform
        profile = msrc.profile.copy()

    gm = gpd.read_file(GEOLOGIC_MAP_GPKG, layer=GEOLOGIC_MAP_LAYER)
    if str(gm.crs) != TARGET_CRS:
        gm = gm.to_crs(TARGET_CRS)

    units = sorted(gm["geologic unit"].unique())
    unit_to_id = {u: i + 1 for i, u in enumerate(units)}
    id_to_unit = {i + 1: u for i, u in enumerate(units)}

    lookup_df = pd.DataFrame([
        {
            "unit_id": uid,
            "geologic_unit": uname,
            "is_vms_host_group": int(uname in VMS_HOST_UNITS),
            "is_cover_or_intrusive": int(uname in COVER_OR_INTRUSIVE_UNITS),
        }
        for uid, uname in id_to_unit.items()
    ])
    lookup_df.to_csv(out_dir / "geol_unit_lookup.csv", index=False)

    # Step 1 (grid): rasterize polygon interiors at pixel centers
    unit_grid = rasterize(
        [(g, unit_to_id[u]) for g, u in zip(gm.geometry, gm["geologic unit"])],
        out_shape=(TARGET_HEIGHT, TARGET_WIDTH),
        transform=transform,
        fill=0,
        dtype="int32",
        all_touched=False,
    )
    direct_covered = study_mask & (unit_grid > 0)
    slivers = study_mask & (unit_grid == 0)

    # Step 2 (grid): nearest-cell fill within max_sliver_dist_m
    valid_geo = unit_grid > 0
    dists_px, indices = distance_transform_edt(~valid_geo, return_distances=True, return_indices=True)
    dists_m = dists_px * TARGET_RESOLUTION_M
    fillable = slivers & (dists_m <= max_sliver_dist_m)
    unit_grid[fillable] = unit_grid[tuple(indices)][fillable]

    still_unassigned = int((study_mask & (unit_grid == 0)).sum())
    print(
        f"Geologic unit 100 m grid: direct={int(direct_covered.sum()):,}, "
        f"sliver_filled(<={max_sliver_dist_m:.0f}m)={int(fillable.sum()):,}, "
        f"unassigned={still_unassigned}"
    )

    valid_unit = study_mask & (unit_grid > 0)
    uid_out = np.where(valid_unit, unit_grid, 255).astype(np.uint8)
    _write_tif(out_dir / "geol_unit_id.tif", uid_out, profile, "uint8", 255)

    def make_binary_mask(target_units: set[str]) -> np.ndarray:
        target_ids = {unit_to_id[u] for u in target_units if u in unit_to_id}
        is_hit = np.isin(unit_grid, list(target_ids))
        return np.where(valid_unit, is_hit.astype(np.uint8), 255).astype(np.uint8)

    _write_tif(out_dir / "geol_is_tetagouche.tif", make_binary_mask({"Tetagouche Group"}), profile, "uint8", 255)
    _write_tif(out_dir / "geol_is_california_lake.tif", make_binary_mask({"California Lake Group"}), profile, "uint8", 255)
    _write_tif(out_dir / "geol_is_vms_host_group.tif", make_binary_mask(VMS_HOST_UNITS), profile, "uint8", 255)
    _write_tif(out_dir / "geol_is_cover_or_intrusive.tif", make_binary_mask(COVER_OR_INTRUSIVE_UNITS), profile, "uint8", 255)

    # Structural distances: Faults (layer='fault_lines') and Geologic Contacts
    faults = gpd.read_file(FAULTS_GPKG, layer=FAULTS_LAYER)
    if str(faults.crs) != TARGET_CRS:
        faults = faults.to_crs(TARGET_CRS)
    fault_px = rasterize(
        [(g, 1) for g in faults.geometry],
        out_shape=(TARGET_HEIGHT, TARGET_WIDTH),
        transform=transform,
        fill=0,
        dtype="uint8",
        all_touched=True,
    )
    dist_faults = distance_transform_edt(fault_px == 0) * TARGET_RESOLUTION_M
    _write_tif(
        out_dir / "dist_faults_m.tif",
        np.where(study_mask, dist_faults, NODATA_VALUE),
        profile,
        "float32",
        NODATA_VALUE,
    )

    fault_dens = gaussian_filter(fault_px.astype(np.float32), sigma=10.0, mode="nearest")  # sigma = 1,000 m
    _write_tif(
        out_dir / "fault_density_2km.tif",
        np.where(study_mask, fault_dens, NODATA_VALUE),
        profile,
        "float32",
        NODATA_VALUE,
    )

    contacts = gpd.read_file(GEOLOGIC_CONTACTS_GPKG, layer=GEOLOGIC_CONTACTS_LAYER)
    if str(contacts.crs) != TARGET_CRS:
        contacts = contacts.to_crs(TARGET_CRS)
    contact_px = rasterize(
        [(g, 1) for g in contacts.geometry],
        out_shape=(TARGET_HEIGHT, TARGET_WIDTH),
        transform=transform,
        fill=0,
        dtype="uint8",
        all_touched=True,
    )
    dist_contacts = distance_transform_edt(contact_px == 0) * TARGET_RESOLUTION_M
    _write_tif(
        out_dir / "dist_contacts_m.tif",
        np.where(study_mask, dist_contacts, NODATA_VALUE),
        profile,
        "float32",
        NODATA_VALUE,
    )

    # Distance to boundary of VMS host-group polygons (Tetagouche / California Lake / Sheephouse Brook)
    host_polys = gm[gm["geologic unit"].isin(VMS_HOST_UNITS)]
    host_bnd_px = rasterize(
        [(g.boundary, 1) for g in host_polys.geometry],
        out_shape=(TARGET_HEIGHT, TARGET_WIDTH),
        transform=transform,
        fill=0,
        dtype="uint8",
        all_touched=True,
    )
    dist_host_bnd = distance_transform_edt(host_bnd_px == 0) * TARGET_RESOLUTION_M
    _write_tif(
        out_dir / "dist_vms_host_contact_m.tif",
        np.where(study_mask, dist_host_bnd, NODATA_VALUE),
        profile,
        "float32",
        NODATA_VALUE,
    )

    # Verify two-step point assignment on positive and negative labels
    for label_name, path, layer in [
        ("VMS deposits", VMS_LABELS_GPKG, VMS_LABELS_LAYER),
        ("no_VMS_labels", NO_VMS_LABELS_GPKG, NO_VMS_LABELS_LAYER),
    ]:
        pts = gpd.read_file(path, layer=layer)
        res = assign_geologic_unit(pts, gm, max_distance=max_sliver_dist_m)
        n_within = int((res["assignment_method"] == "within").sum())
        n_near = int((res["assignment_method"] == "nearest_fallback").sum())
        n_none = int(res["geologic_unit"].isna().sum())
        print(f"  {label_name:14s} (n={len(pts)}): within={n_within}, nearest(<={max_sliver_dist_m:.0f}m)={n_near}, unassigned={n_none}")
        if n_near > 0:
            print("    Fallback rows:", res[res["assignment_method"] == "nearest_fallback"].to_dict(orient="records"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 100 m geology & structural rasters.")
    parser.add_argument("--out-dir", type=Path, default=GEOLOGY_FEATURES_DIR)
    parser.add_argument("--max-dist", type=float, default=200.0)
    args = parser.parse_args()
    build_features(args.out_dir.resolve(), max_sliver_dist_m=args.max_dist)


if __name__ == "__main__":
    main()
