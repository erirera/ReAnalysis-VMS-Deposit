"""
run_mpm.py — Single-command orchestrator for the end-to-end Bathurst Mining Camp
VMS Mineral Prospectivity Mapping workflow (Option B >= 80% + RF & XGBoost + Option A baselines).

Usage:
  python pipeline/run_mpm.py                 # Starts from processed rasters (Stages 1c -> 6)
  python pipeline/run_mpm.py --from-raw      # Full rebuild from data/raw/ (.tif + .gpkg)
  python pipeline/run_mpm.py --trials 25     # Optuna HPO trials per CV fold
"""

import sys
import time
import argparse
import subprocess
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent


def run_step(rel_script: str, extra_args: list[str] | None = None):
    cmd = [sys.executable, str(PIPELINE_DIR / rel_script)] + (extra_args or [])
    print(f"\n>>> Running: {' '.join(cmd)}")
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"<<< Completed {rel_script} in {time.time() - t0:.1f}s")


def main():
    parser = argparse.ArgumentParser(description="Run end-to-end BMC VMS MPM pipeline.")
    parser.add_argument("--from-raw", action="store_true", help="Recompute all processed rasters from data/raw/ first.")
    parser.add_argument("--trials", type=int, default=25, help="Optuna HPO trials per fold (default: 25).")
    parser.add_argument("--skip-baselines", action="store_true", help="Skip Option A sensitivity baselines.")
    parser.add_argument(
        "--skip-negative-sensitivity",
        action="store_true",
        help="Skip feature-dissimilarity negative-label sensitivity scenarios.",
    )
    parser.add_argument(
        "--skip-final-fit",
        action="store_true",
        help="Skip final-model tuning and serialization.",
    )
    args = parser.parse_args()

    t_start = time.time()

    if args.from_raw:
        for s in [
            "01_preprocessing/compile_geochem.py",
            "01_preprocessing/interpolate_geochem.py",
            "01_preprocessing/pca_fa_geochem.py",
            "01_preprocessing/reproject_grids.py",
            "01_preprocessing/compute_mag_derivatives.py",
            "01_preprocessing/compute_grav_derivatives.py",
            "01_preprocessing/compute_rad_derivatives.py",
        ]:
            run_step(s)

    run_step("01_preprocessing/build_study_mask.py")
    run_step("02_labels/build_labels.py")
    run_step("03_training/build_dataset.py")

    train_args = ["--trials", str(args.trials)]
    if args.skip_baselines:
        train_args.append("--skip-baselines")
    if args.skip_negative_sensitivity:
        train_args.append("--skip-negative-sensitivity")
    if args.skip_final_fit:
        train_args.append("--skip-final-fit")
    run_step("03_training/train_models.py", train_args)
    run_step("03_training/evaluate_models.py")

    run_step("04_mapping/predict_prospectivity.py")
    run_step("04_mapping/extract_targets.py")
    run_step("04_mapping/export_maps.py")

    run_step("05_explainability/shap_analysis.py")
    run_step("06_validation/validate_targets.py")

    print(f"\n=== End-to-End MPM Pipeline Finished in {time.time() - t_start:.1f}s ===")


if __name__ == "__main__":
    main()
