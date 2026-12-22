from __future__ import annotations

from pathlib import Path

import geopandas as gpd


ROOT = Path(__file__).resolve().parents[2]
DIGITIZED_GPKG = ROOT / "data" / "processed" / "digitized_figure1.gpkg"
GEOLOGY_GPKG = (
    ROOT
    / "data"
    / "processed"
    / "clipped_vectors"
    / "NB-Bedrock Geology_clipped.gpkg"
)
FAULTS_GPKG = (
    ROOT
    / "data"
    / "processed"
    / "clipped_vectors"
    / "NR-1 Faults_clipped.gpkg"
)
OUTPUT_GPKG = ROOT / "data" / "processed" / "Figure1_editable_geology_fault_map.gpkg"


def first_layer(path: Path) -> str:
    return gpd.list_layers(path).iloc[0]["name"]


def build_map() -> dict[str, int]:
    geology = gpd.read_file(GEOLOGY_GPKG, layer=first_layer(GEOLOGY_GPKG))
    traced = gpd.read_file(DIGITIZED_GPKG, layer="Figure1_color_polygons")
    faults = gpd.read_file(FAULTS_GPKG, layer=first_layer(FAULTS_GPKG))

    geology = geology[geology.geometry.notna() & ~geology.geometry.is_empty].copy()
    traced = traced[traced.geometry.notna() & ~traced.geometry.is_empty].copy()
    traced = traced.set_geometry(traced.geometry.make_valid())
    traced = traced.dissolve(by="color_name", as_index=False)
    traced = traced[traced.geometry.area >= 250000].copy()
    traced.insert(0, "polygon_id", range(1, len(traced) + 1))
    traced["notes"] = ""

    faults = faults[faults.geometry.notna() & ~faults.geometry.is_empty].copy()
    faults.insert(0, "fault_id", range(1, len(faults) + 1))
    faults["notes"] = ""

    geology = geology.reset_index(drop=True)
    geology.insert(0, "source_feature_id", range(1, len(geology) + 1))

    if OUTPUT_GPKG.exists():
        OUTPUT_GPKG.unlink()

    geology.to_file(OUTPUT_GPKG, driver="GPKG", layer="NB_Bedrock_Geology_clipped")
    traced.to_file(OUTPUT_GPKG, driver="GPKG", layer="Figure1_geologic_polygons")
    faults.to_file(OUTPUT_GPKG, driver="GPKG", layer="Fault_lines")

    return {
        "geology": len(geology),
        "color_polygons": len(traced),
        "fault_lines": len(faults),
    }


if __name__ == "__main__":
    counts = build_map()
    print(OUTPUT_GPKG)
    for name, count in counts.items():
        print(f"{name}: {count}")
