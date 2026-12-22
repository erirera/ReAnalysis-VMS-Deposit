from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import shapes
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from shapely.geometry import shape


ROOT = Path(__file__).resolve().parents[2]
SOURCE_RASTER = ROOT / "Figure 1_modified.tif"
BBOX_GPKG = (
    ROOT
    / "data"
    / "processed"
    / "boundaries"
    / "bathurst_all_data_80pct_bounding_box.gpkg"
)
GEOLOGY_GPKG = (
    ROOT
    / "data"
    / "processed"
    / "clipped_vectors"
    / "NB-Bedrock Geology_clipped.gpkg"
)
OUTPUT_RASTER = ROOT / "data" / "processed" / "clipped_rasters" / "Figure 1_modified_clipped_bbox.tif"
OUTPUT_GPKG = ROOT / "data" / "processed" / "digitized_figure1.gpkg"

PALETTE = {
    "Carboniferous": (168, 146, 158),
    "Upper Silurian-Devonian": (0, 175, 239),
    "Silurian": (0, 168, 89),
    "Fournier/California Lake Group": (255, 242, 18),
    "Tetagouche Group": (245, 134, 52),
    "Sheepscot/Sheephouse Brook Group": (168, 81, 138),
    "Granite": (210, 174, 109),
    "Miramichi Group": (237, 50, 55),
    "Blueschist nappe": (236, 38, 143),
    "Upsilon/Usalquitch gabbro": (55, 52, 53),
}


def digitize() -> tuple[dict[str, int], tuple[float, float, float, float]]:
    bbox_layers = gpd.list_layers(BBOX_GPKG)
    bbox = gpd.read_file(BBOX_GPKG, layer=bbox_layers.iloc[0]["name"]).to_crs("EPSG:2953")
    min_x, min_y, max_x, max_y = bbox.total_bounds
    resolution = 100.0
    width = int(round((max_x - min_x) / resolution))
    height = int(round((max_y - min_y) / resolution))
    transform = from_origin(min_x, max_y, resolution, resolution)

    OUTPUT_RASTER.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(SOURCE_RASTER) as source:
        clipped = np.empty((source.count, height, width), dtype=np.uint8)
        for band in range(source.count):
            reproject(
                source=rasterio.band(source, band + 1),
                destination=clipped[band],
                src_transform=source.transform,
                src_crs=source.crs,
                src_nodata=source.nodata,
                dst_transform=transform,
                dst_crs="EPSG:2953",
                dst_nodata=0,
                resampling=Resampling.nearest,
            )

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": clipped.shape[0],
        "dtype": "uint8",
        "crs": "EPSG:2953",
        "transform": transform,
        "compress": "DEFLATE",
    }
    with rasterio.open(OUTPUT_RASTER, "w", **profile) as target:
        target.write(clipped)

    rgb = clipped[:3].transpose(1, 2, 0).astype(np.int16)
    alpha = clipped[3] if clipped.shape[0] >= 4 else np.full((height, width), 255, dtype=np.uint8)
    palette_items = list(PALETTE.items())
    palette_names = [name for name, _ in palette_items]
    palette_colors = np.array([color for _, color in palette_items], dtype=np.int16)

    distances = np.linalg.norm(
        rgb[:, :, np.newaxis, :] - palette_colors[np.newaxis, np.newaxis, :, :],
        axis=3,
    )
    nearest = distances.argmin(axis=2)
    nearest_distance = distances[np.arange(height)[:, None], np.arange(width)[None, :], nearest]
    valid = (alpha > 128) & (nearest_distance <= 55)

    records = []
    counts: dict[str, int] = {}
    for palette_index, name in enumerate(palette_names):
        region_mask = (nearest == palette_index) & valid
        counts[name] = int(region_mask.sum())
        for polygon_geometry, value in shapes(
            region_mask.astype(np.uint8),
            mask=region_mask,
            transform=transform,
        ):
            if value != 1:
                continue
            polygon = shape(polygon_geometry)
            if polygon.area < 250000:
                continue
            records.append(
                {
                    "color_name": name,
                    "rgb": ",".join(str(channel) for channel in palette_colors[palette_index]),
                    "geometry": polygon,
                }
            )

    traced = gpd.GeoDataFrame(records, crs="EPSG:2953", geometry="geometry")
    geology_layers = gpd.list_layers(GEOLOGY_GPKG)
    geology = gpd.read_file(GEOLOGY_GPKG, layer=geology_layers.iloc[0]["name"])

    if OUTPUT_GPKG.exists():
        OUTPUT_GPKG.unlink()
    geology.to_file(OUTPUT_GPKG, driver="GPKG", layer="NB_Bedrock_Geology_clipped")
    if not traced.empty:
        traced.to_file(OUTPUT_GPKG, driver="GPKG", layer="Figure1_color_polygons")

    return counts, tuple(float(value) for value in [min_x, min_y, max_x, max_y])


if __name__ == "__main__":
    counts, bounds = digitize()
    print(f"Raster: {OUTPUT_RASTER}")
    print(f"GeoPackage: {OUTPUT_GPKG}")
    print(f"Bounds: {bounds}")
    for name, count in counts.items():
        print(f"{name}: {count} classified pixels")
