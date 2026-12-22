from __future__ import annotations

from pathlib import Path

import geopandas as gpd


ROOT = Path(__file__).resolve().parents[2]
BOUNDARY = (
    ROOT
    / "data"
    / "processed"
    / "boundaries"
    / "bathurst_all_data_80pct_bounding_box.gpkg"
)
OUTPUT_DIR = ROOT / "data" / "processed" / "clipped_vectors"
SOURCE_NAMES = (
    "NB-Bedrock Geology.gpkg",
    "NR-1 Contacts.gpkg",
    "NR-1 Faults.gpkg",
)


def clip_sources() -> dict[str, tuple[int, int, tuple[float, float, float, float]]]:
    boundary_layers = gpd.list_layers(BOUNDARY)
    bbox = gpd.read_file(BOUNDARY, layer=boundary_layers.iloc[0]["name"])
    bbox = bbox.to_crs(bbox.crs)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = {}

    for source_name in SOURCE_NAMES:
        source_path = ROOT / source_name
        source_layers = gpd.list_layers(source_path)
        source = gpd.read_file(source_path, layer=source_layers.iloc[0]["name"])

        if source.crs != bbox.crs:
            source = source.to_crs(bbox.crs)

        source = source.set_geometry(source.geometry.make_valid())
        clipped = gpd.clip(source, bbox)
        clipped = clipped[~clipped.geometry.is_empty & clipped.geometry.notna()]
        if len(clipped):
            clipped = clipped.set_geometry(clipped.geometry.make_valid())

        output_path = OUTPUT_DIR / source_path.name.replace(".gpkg", "_clipped.gpkg")
        if not clipped.empty:
            clipped.to_file(output_path, driver="GPKG", layer=source_layers.iloc[0]["name"])

        results[source_name] = (
            len(source),
            len(clipped),
            tuple(float(value) for value in clipped.total_bounds)
            if len(clipped)
            else (0.0, 0.0, 0.0, 0.0),
        )

    return results


if __name__ == "__main__":
    for name, (source_count, clipped_count, bounds) in clip_sources().items():
        print(f"{name}: {source_count} -> {clipped_count}; bounds={bounds}")
