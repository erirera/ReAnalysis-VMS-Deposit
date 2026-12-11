"""
validate_targets.py — Camp-wide Prediction-Area (P-A) validation and independent
GeoNB mineral-occurrence / drillhole-density classification for extracted targets.
"""

import sys
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.sample import sample_gen
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import auc as sklearn_auc

PIPELINE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PIPELINE_DIR))

from config import (
    OUTPUTS_DIR, VALIDATION_DIR, VMS_LABELS_GPKG,
    DRILL_HOLES_GPKG, MINERAL_OCC_GPKG, CRS_TARGET, NODATA_VALUE
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def prediction_area_curve(raster_path: Path, pts_gdf: gpd.GeoDataFrame, n_steps: int = 200):
    with rasterio.open(raster_path) as src:
        arr = src.read(1).astype(np.float32)
        nd = src.nodata if src.nodata is not None else NODATA_VALUE
        valid = np.isfinite(arr) & (arr != nd) & (arr > -9990)
        bg = arr[valid]
        coords = [(g.x, g.y) for g in pts_gdf.geometry]
        pvals = np.array([v[0] for v in sample_gen(src, coords)], dtype=np.float32)
        pvals = pvals[np.isfinite(pvals) & (pvals != nd) & (pvals > -9990)]

    if len(pvals) == 0:
        return np.linspace(0, 100, n_steps), np.zeros(n_steps), 0.5

    area_pcts = np.linspace(0.5, 100.0, n_steps)
    captures = []
    for ap in area_pcts:
        thr = np.quantile(bg, 1.0 - ap / 100.0)
        captures.append(100.0 * float((pvals >= thr).mean()))
    captures = np.array(captures)
    sr_auc = float(sklearn_auc(area_pcts / 100.0, captures / 100.0))
    return area_pcts, captures, sr_auc


def classify_target(row) -> str:
    if row["known_vms_within_2km"] > 0:
        return "Confirmed / Brownfield"
    if row["indep_vms_occ_within_2km"] > 0:
        return "Occurrence-Backed Extension"
    if row["drillholes_within_1km"] <= 5:
        return "Under-Explored Greenfield"
    return "Drilled / Tested Anomaly"


def main():
    log.info("=== Stage 6: Independent Geological & Targeting Validation ===")
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)

    vms = gpd.read_file(VMS_LABELS_GPKG, layer="vms_deposits")
    if vms.crs != CRS_TARGET:
        vms = vms.to_crs(CRS_TARGET)

    occ = gpd.read_file(MINERAL_OCC_GPKG)
    if occ.crs != CRS_TARGET:
        occ = occ.to_crs(CRS_TARGET)
    dh = gpd.read_file(DRILL_HOLES_GPKG)
    if dh.crs != CRS_TARGET:
        dh = dh.to_crs(CRS_TARGET)

    # Independent VMS-commodity occurrences (>= 500 m away from the 45 training deposits)
    vms_occ = occ[occ["commoditie"].fillna("").str.contains("Cu|Zn|Pb|Ag|Au", case=False, regex=True)].copy()
    indep_occ = vms_occ[vms_occ.geometry.distance(vms.geometry.union_all()) >= 500.0].copy()
    log.info(f"Training VMS deposits: {len(vms)} | Independent VMS-commodity GeoNB occurrences: {len(indep_occ)}")

    # 1. Camp-wide Prediction-Area Curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    pa_rows = []
    for ax, pts, title in [
        (axes[0], vms, f"Known VMS Deposits (n={len(vms)}) [In-Sample Camp Check]"),
        (axes[1], indep_occ, f"Independent GeoNB VMS Occurrences (n={len(indep_occ)})"),
    ]:
        for name, tif, col in [
            ("Random Forest", "rf_prospectivity_map.tif", "#d97706"),
            ("XGBoost", "xgb_prospectivity_map.tif", "#2563eb"),
            ("RF+XGB Consensus", "consensus_prospectivity_map.tif", "#059669"),
        ]:
            p = OUTPUTS_DIR / tif
            if not p.exists():
                continue
            area, cap, sra = prediction_area_curve(p, pts)
            ax.plot(area, cap, lw=2, color=col, label=f"{name} (SR-AUC={sra:.3f})")
            pa_rows.append({
                "evaluation_set": title,
                "model": name,
                "sr_auc": sra,
                "capture_top5pct": float(np.interp(5.0, area, cap)),
                "capture_top10pct": float(np.interp(10.0, area, cap)),
                "capture_top20pct": float(np.interp(20.0, area, cap)),
            })
        ax.plot([0, 100], [0, 100], "k--", alpha=0.4)
        ax.set_title(title)
        ax.set_xlabel("% of Valid Option B Camp Area (Top-Ranked)")
        ax.set_ylabel("% of Occurrences / Deposits Captured")
        ax.legend(loc="lower right", fontsize=8.5)
        ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(VALIDATION_DIR / "prediction_area_curve.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(pa_rows).to_csv(VALIDATION_DIR / "camp_pa_summary.csv", index=False)

    # 2. Target-by-Target Validation against GeoNB Occurrences & Drillholes
    val_frames = []
    for m_label, gpkg_name in [
        ("RF+XGB Consensus", "consensus_targets.gpkg"),
        ("Random Forest", "rf_targets.gpkg"),
        ("XGBoost", "xgb_targets.gpkg"),
    ]:
        tp = OUTPUTS_DIR / gpkg_name
        if not tp.exists():
            continue
        tg = gpd.read_file(tp)
        tg["model"] = m_label
        tg["known_vms_within_2km"] = [int((vms.geometry.distance(g) <= 2000.0).sum()) for g in tg.geometry]
        tg["indep_vms_occ_within_2km"] = [int((indep_occ.geometry.distance(g) <= 2000.0).sum()) for g in tg.geometry]
        tg["all_occ_within_2km"] = [int((occ.geometry.distance(g) <= 2000.0).sum()) for g in tg.geometry]
        tg["drillholes_within_1km"] = [int((dh.geometry.distance(g) <= 1000.0).sum()) for g in tg.geometry]
        tg["drillholes_within_2km"] = [int((dh.geometry.distance(g) <= 2000.0).sum()) for g in tg.geometry]
        tg["target_class"] = tg.apply(classify_target, axis=1)
        val_frames.append(tg)

    if val_frames:
        all_val = pd.concat(val_frames, ignore_index=True)
        g_val = gpd.GeoDataFrame(all_val, crs=CRS_TARGET)
        g_val.to_file(VALIDATION_DIR / "validated_targets.gpkg", driver="GPKG")
        g_val.drop(columns="geometry").to_csv(VALIDATION_DIR / "target_validation_summary.csv", index=False)
        log.info("Saved target validation summary -> outputs/validation/target_validation_summary.csv")
        summary = g_val.groupby(["model", "target_class"])["target_id"].count().unstack(fill_value=0)
        log.info("\n" + summary.to_string())


if __name__ == "__main__":
    main()
