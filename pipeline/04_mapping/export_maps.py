"""
export_maps.py — Generates PNG maps of prospectivity, RF uncertainty, and
multi-sensor coverage with known VMS deposits overlaid.
"""

import sys
import logging
from pathlib import Path
import numpy as np
import geopandas as gpd
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PIPELINE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PIPELINE_DIR))

from config import OUTPUTS_DIR, VMS_LABELS_GPKG, NODATA_VALUE

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def render_map(tif_path: Path, out_png: Path, title: str, cmap: str, vmin=0.0, vmax=1.0, vms_gdf=None):
    with rasterio.open(tif_path) as src:
        arr = src.read(1).astype(np.float32)
        nd = src.nodata if src.nodata is not None else NODATA_VALUE
        arr[(~np.isfinite(arr)) | (arr == nd) | (arr <= -9990)] = np.nan
        ext = [src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top]

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(arr, extent=ext, origin="upper", cmap=cmap, vmin=vmin, vmax=vmax)
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label(title)
    if vms_gdf is not None:
        ax.scatter(vms_gdf.geometry.x, vms_gdf.geometry.y, s=36, c="cyan", edgecolor="black", linewidth=0.6, marker="^", label="Known VMS (n=45)")
        ax.legend(loc="upper right", fontsize=8)
    ax.set_title(f"{title} — Bathurst Mining Camp (Option B >= 80% Footprint)")
    ax.set_xlabel("Easting (m, EPSG:2953)")
    ax.set_ylabel("Northing (m, EPSG:2953)")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved -> {out_png.name}")


def main():
    vms = gpd.read_file(VMS_LABELS_GPKG, layer="vms_deposits") if VMS_LABELS_GPKG.exists() else None
    specs = [
        ("rf_prospectivity_map.tif", "rf_prospectivity_map.png", "Random Forest VMS Prospectivity", "inferno", 0.0, 1.0),
        ("xgb_prospectivity_map.tif", "xgb_prospectivity_map.png", "XGBoost VMS Prospectivity", "inferno", 0.0, 1.0),
        ("consensus_prospectivity_map.tif", "consensus_prospectivity_map.png", "RF+XGB Consensus VMS Prospectivity", "inferno", 0.0, 1.0),
        ("rf_uncertainty_map.tif", "rf_uncertainty_map.png", "RF Tree-Std Uncertainty", "viridis", 0.0, 0.35),
        ("sensor_coverage_count.tif", "sensor_coverage_map.png", "Valid Sensor Count (0-4)", "YlGn", 0, 4),
    ]
    for tif, png, title, cmap, vmin, vmax in specs:
        p = OUTPUTS_DIR / tif
        if p.exists():
            render_map(p, OUTPUTS_DIR / png, title, cmap, vmin=vmin, vmax=vmax, vms_gdf=vms)


if __name__ == "__main__":
    main()
