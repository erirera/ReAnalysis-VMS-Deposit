"""Describe geology and structure around shared model-screening zones."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))
from config import (
    FAULTS_GPKG, FAULTS_LAYER, GEOLOGY_FEATURES_DIR, ROOT, STUDY_MASK_100M,
)


def describe_zone_cells(
    labels: np.ndarray, units: np.ndarray, lookup: pd.DataFrame, distances: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if labels.shape != units.shape or any(values.shape != labels.shape for values in distances.values()):
        raise ValueError("Zone, geology, and structure grids must have matching shapes.")
    if not (labels > 0).any():
        raise ValueError("No labelled zone cells.")
    if lookup["unit_id"].duplicated().any() or 255 in set(lookup["unit_id"]):
        raise ValueError("Geological unit IDs must be unique and exclude nodata 255.")
    mask = labels > 0
    table = pd.DataFrame({"zone_id": labels[mask], "unit_id": units[mask]})
    for name, grid in distances.items():
        values = grid[mask]
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Missing or invalid structural distances in zone cells: {name}")
        table[name] = values
    known_units = set(lookup["unit_id"])
    if not set(table["unit_id"]).issubset(known_units | {255}):
        raise ValueError("Geology raster contains a unit absent from its lookup.")
    units_long = table.groupby(["zone_id", "unit_id"], as_index=False).size().rename(columns={"size": "cell_count"})
    units_long = units_long.merge(lookup, on="unit_id", how="left", validate="many_to_one")
    units_long.loc[units_long["unit_id"] == 255, "geologic_unit"] = "Unmapped"
    mapped = units_long.loc[units_long["unit_id"] != 255].copy()
    mapped["host_cells"] = mapped["cell_count"] * mapped["is_vms_host_group"]
    mapped["cover_cells"] = mapped["cell_count"] * mapped["is_cover_or_intrusive"]
    totals = units_long.groupby("zone_id")["cell_count"].sum().rename("total_cells")
    mapped_totals = mapped.groupby("zone_id")[["cell_count", "host_cells", "cover_cells"]].sum()
    mapped_totals = mapped_totals.rename(columns={"cell_count": "mapped_cells"})
    dominant = (mapped.sort_values(["zone_id", "cell_count", "unit_id"], ascending=[True, False, True])
                .drop_duplicates("zone_id").set_index("zone_id")["geologic_unit"].rename("dominant_unit"))
    result = totals.to_frame().join(mapped_totals).join(dominant)
    result["mapped_cells"] = result["mapped_cells"].fillna(0)
    result["geology_coverage_pct"] = 100 * result["mapped_cells"] / result["total_cells"]
    result["vms_host_pct_mapped"] = 100 * result["host_cells"] / result["mapped_cells"].replace(0, np.nan)
    result["cover_intrusive_pct_mapped"] = 100 * result["cover_cells"] / result["mapped_cells"].replace(0, np.nan)
    result["dominant_unit"] = result["dominant_unit"].fillna("Unmapped")
    for name in distances:
        stats = table.groupby("zone_id")[name].agg(["min", "mean"])
        result[f"{name}_min"] = stats["min"]
        result[f"{name}_mean"] = stats["mean"]
    result = result.drop(columns=["mapped_cells", "host_cells", "cover_cells"]).reset_index()
    units_long = units_long.merge(totals, on="zone_id", validate="many_to_one")
    units_long["pct_zone"] = 100 * units_long["cell_count"] / units_long["total_cells"]
    return result, units_long[["zone_id", "unit_id", "geologic_unit", "cell_count", "pct_zone"]]


def parent_zones(child: np.ndarray, parent: np.ndarray) -> pd.DataFrame:
    if child.shape != parent.shape:
        raise ValueError("Child and parent zone grids must match.")
    mask = child > 0
    if not mask.any() or (parent[mask] <= 0).any():
        raise ValueError("Every child cell must lie within a parent zone.")
    pairs = pd.DataFrame({"child": child[mask], "parent": parent[mask]}).drop_duplicates()
    if pairs["child"].duplicated().any():
        raise ValueError("A child zone spans multiple parent zones.")
    return pairs.sort_values("child").reset_index(drop=True)


def read_grid(path: Path, reference: dict) -> np.ndarray:
    with rasterio.open(path) as src:
        if (src.count != 1 or src.shape != (reference["height"], reference["width"])
                or src.crs != reference["crs"] or src.transform != reference["transform"]):
            raise ValueError(f"Input raster does not match the study grid: {path}")
        return src.read(1)


def main() -> None:
    screen = ROOT / "outputs" / "core11_shared_target_screen"
    out = ROOT / "outputs" / "core11_geological_review"
    with rasterio.open(STUDY_MASK_100M) as src:
        study = src.read(1) == 1
        reference = src.profile.copy()
        bounds = src.bounds
    lookup = pd.read_csv(GEOLOGY_FEATURES_DIR / "geol_unit_lookup.csv")
    units = read_grid(GEOLOGY_FEATURES_DIR / "geol_unit_id.tif", reference)
    distances = {name: read_grid(GEOLOGY_FEATURES_DIR / f"{name}.tif", reference)
                 for name in ("dist_faults_m", "dist_contacts_m", "dist_vms_host_contact_m")}

    enriched, zone_grids, compositions = {}, {}, []
    for pct in (10, 20, 30):
        agreement = read_grid(screen / f"agreement_top_{pct}.tif", reference)
        zones = gpd.read_file(screen / f"shared_zones_top_{pct}.gpkg", layer="shared_zones")
        if zones.crs != reference["crs"] or zones["zone_id"].duplicated().any():
            raise ValueError(f"Invalid CRS or duplicate zone IDs at top {pct}%.")
        labels = rasterize(zip(zones.geometry, zones["zone_id"]), out_shape=study.shape,
                           transform=reference["transform"], fill=0, dtype="int32")
        if not np.array_equal(labels > 0, agreement == 3):
            raise ValueError(f"Zone polygons do not match the top {pct}% agreement raster.")
        stats, composition = describe_zone_cells(labels, units, lookup, distances)
        described = zones.merge(stats, on="zone_id", how="left", validate="one_to_one")
        if described["total_cells"].isna().any() or not (described["cell_count"] == described["total_cells"]).all():
            raise ValueError(f"Zone cell counts do not match the saved polygons at top {pct}%.")
        composition.insert(0, "top_percent", pct)
        compositions.append(composition)
        zone_grids[pct] = labels
        enriched[pct] = described.drop(columns="total_cells")

    for child_pct, parent_pct in ((10, 20), (10, 30), (20, 30)):
        links = parent_zones(zone_grids[child_pct], zone_grids[parent_pct])
        links = links.rename(columns={"child": "zone_id", "parent": f"top{parent_pct}_parent_id"})
        parent_info = enriched[parent_pct][["zone_id", "area_km2"]].rename(
            columns={"zone_id": f"top{parent_pct}_parent_id", "area_km2": f"top{parent_pct}_parent_area_km2"}
        )
        links = links.merge(parent_info, on=f"top{parent_pct}_parent_id", validate="many_to_one")
        enriched[child_pct] = enriched[child_pct].merge(links, on="zone_id", validate="one_to_one")
    enriched[10]["shortlist"] = (
        (enriched[10]["area_km2"] >= 0.1) & (enriched[10]["nearest_known_vms_m"] >= 1000)
    ).astype(int)
    shortlist = enriched[10].loc[enriched[10]["shortlist"] == 1].copy()
    points = shortlist.geometry.representative_point()
    shortlist["representative_easting_m"] = points.x
    shortlist["representative_northing_m"] = points.y
    shortlist = shortlist.sort_values(["area_km2", "zone_id"], ascending=[False, True])
    out.mkdir(parents=True, exist_ok=True)
    for pct, zones in enriched.items():
        zones.to_file(out / f"reviewed_zones_top_{pct}.gpkg", layer="reviewed_zones", driver="GPKG")
        zones.drop(columns="geometry").to_csv(out / f"reviewed_zones_top_{pct}.csv", index=False)
    shortlist.to_file(out / "shortlist_top_10.gpkg", layer="shortlist", driver="GPKG")
    shortlist.drop(columns="geometry").to_csv(out / "shortlist_top_10.csv", index=False)
    pd.concat(compositions, ignore_index=True).to_csv(out / "zone_geology_composition.csv", index=False)

    faults = gpd.read_file(FAULTS_GPKG, layer=FAULTS_LAYER)
    if faults.crs is None:
        raise ValueError("Fault layer must have a CRS.")
    if faults.crs != reference["crs"]:
        faults = faults.to_crs(reference["crs"])
    ids = lookup["unit_id"].to_numpy()
    if not np.array_equal(ids, np.arange(1, len(ids) + 1)):
        raise ValueError("Geological unit IDs must be consecutive for the map legend.")
    cmap = ListedColormap(plt.get_cmap("tab20")(np.linspace(0, 1, len(ids))))
    fig, ax = plt.subplots(figsize=(11, 9), constrained_layout=True)
    ax.imshow(np.ma.masked_where(~study | (units == 255), units),
              extent=(bounds.left, bounds.right, bounds.bottom, bounds.top), origin="upper",
              cmap=cmap, norm=BoundaryNorm(np.arange(0.5, len(ids) + 1.5), cmap.N), interpolation="nearest")
    faults.plot(ax=ax, color="#303030", linewidth=0.25, alpha=0.6)
    shortlist.boundary.plot(ax=ax, color="red", linewidth=0.7)
    ax.set_title("Top-10% shared zones: shortlist for geological review")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.tick_params(axis="x", labelrotation=20)
    handles = [Patch(color=cmap(i), label=row.geologic_unit) for i, row in enumerate(lookup.itertuples())]
    handles += [Line2D([0], [0], color="red", lw=1.5, label="Shortlist boundary"),
                Line2D([0], [0], color="#303030", lw=1, label="Mapped faults")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
    fig.savefig(out / "shortlist_geology.png", dpi=180)
    plt.close(fig)
    metadata = {
        "shortlist_rule": "Top-10% agreement zones >= 0.1 km2 and >= 1000 m from any known VMS location.",
        "rule_source": "User-specified screening thresholds, not validated geological cutoffs.",
        "shortlist_count": len(shortlist), "shortlist_area_km2": float(shortlist["area_km2"].sum()),
        "geology": "Cell-centre unit raster; percentages use mapped cells, with coverage reported separately.",
        "structure": "Min and mean distances from zone cell centres to rasterized faults and contacts, in metres.",
        "nested_screens": "Top-10% zones necessarily fall inside top-20% and top-30% zones; not independent persistence.",
        "caveats": "Existing geology and structural layers informed the models; this is descriptive, not independent validation.",
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    print(f"\nSaved geological review to {out}")


if __name__ == "__main__":
    main()
