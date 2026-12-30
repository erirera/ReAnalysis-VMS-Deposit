"""Export top-10 SHAP explanations for primary and easting-scenario models."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol
import shap

from build_dataset import FEATURE_RASTERS
from build_preliminary_maps import read_predictors, select_features

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))
from config import DATASET_DIR, ROOT, STUDY_MASK_100M


CASES = ("primary", "scenario1_easting", "scenario3_easting")
PRIMARY_DIR = ROOT / "outputs" / "preliminary_prospectivity_maps_core11"
EASTING_DIR = ROOT / "outputs" / "nested_negative_scenarios_easting_core11"
OUT_DIR = ROOT / "outputs" / "nested_model_comparison"
MODEL_STEPS = {
    "random_forest": "randomforestclassifier",
    "xgboost": "xgbclassifier",
}


def load_case(case: str, features: list[str], grid: np.ndarray, study: np.ndarray):
    if case == "primary":
        model_dir = PRIMARY_DIR
        models_dir = model_dir
        scenario = None
    elif case == "scenario1_easting":
        model_dir = EASTING_DIR / "final_models" / "scenario1"
        models_dir = model_dir
        scenario = "scenario1"
    elif case == "scenario3_easting":
        model_dir = EASTING_DIR / "final_models" / "scenario3"
        models_dir = model_dir
        scenario = "scenario3"
    else:
        raise ValueError(f"Unknown comparison case: {case}")

    frame = pd.read_parquet(DATASET_DIR / "labelled_feature_matrix.parquet")
    X = frame[features].to_numpy(dtype=np.float32)
    labels = frame["label"].to_numpy(dtype=int)
    ids = frame["point_id"].astype(str).to_numpy()
    sources = np.where(labels == 1, "deposit", "reviewed_negative")

    if scenario == "scenario3":
        selections = pd.read_csv(
            EASTING_DIR / "generated_negative_selections.csv",
            float_precision="round_trip",
        )
        selections = selections[
            (selections.scenario == "scenario3")
            & (selections.stage == "final_map_fit")
        ]
        if len(selections) != int((labels == 0).sum()):
            raise ValueError("Expected one full-data generated negative per reviewed negative.")
        row_col = selections[["row", "col"]].to_numpy(dtype=int)
        if (row_col < 0).any() or (row_col[:, 0] >= study.shape[0]).any() \
                or (row_col[:, 1] >= study.shape[1]).any() \
                or not study[row_col[:, 0], row_col[:, 1]].all():
            raise ValueError("Scenario 3 selections fall outside the study mask.")
        generated = grid[np.searchsorted(np.flatnonzero(study),
                                         np.ravel_multi_index(row_col.T, study.shape))]
        if not np.isfinite(generated).all():
            raise ValueError("Scenario 3 generated negatives must have complete predictors.")
        positive = labels == 1
        X = np.concatenate((X[positive], generated))
        ids = np.concatenate((
            ids[positive],
            np.asarray([f"GRID_R{r}_C{c}" for r, c in row_col], dtype=str),
        ))
        labels = np.concatenate((np.ones(int(positive.sum()), dtype=int),
                                 np.zeros(len(generated), dtype=int)))
        sources = np.concatenate((
            np.full(int(positive.sum()), "deposit", dtype=str),
            np.full(len(generated), "generated_negative", dtype=str),
        ))

    if len(set(labels)) != 2 or np.isinf(X).any():
        raise ValueError(f"Invalid training data for {case}.")
    if X.shape[1] != len(features) or len(ids) != len(labels):
        raise ValueError(f"Training feature shape does not match manifest for {case}.")
    return models_dir, X, labels, ids, sources


def main() -> None:
    names = [name for name, _ in select_features(FEATURE_RASTERS, "core11")]
    manifest = pd.read_csv(DATASET_DIR / "feature_names.csv", header=None)[0].tolist()
    if manifest != [name for name, _ in FEATURE_RASTERS]:
        raise ValueError("Feature manifest does not match canonical raster order.")
    with rasterio.open(STUDY_MASK_100M) as src:
        mask = src.read(1)
        if not np.isin(mask, [0, 1]).all():
            raise ValueError("Study mask must consist only of zeros and ones.")
        study = mask == 1
        profile = src.profile.copy()
    specs = select_features(FEATURE_RASTERS, "core11")
    grid = read_predictors(specs, study, profile)
    if grid.shape != (int(study.sum()), len(names)):
        raise ValueError("Study-grid predictors do not match the core feature manifest.")

    for case in CASES:
        model_dir, X, labels, ids, sources = load_case(case, names, grid, study)
        case_dir = OUT_DIR / case / "shap_top10"
        case_dir.mkdir(parents=True, exist_ok=True)
        summaries, contributions, model_info = [], [], {}
        for model_name, step_name in MODEL_STEPS.items():
            model_path = model_dir / f"{model_name}_model.joblib"
            pipeline = joblib.load(model_path)
            if not np.array_equal(pipeline.classes_, [0, 1]):
                raise ValueError(f"Unexpected class order for {case} {model_name}.")
            imputed = pipeline.named_steps["simpleimputer"].transform(X)
            if imputed.shape != X.shape or not np.isfinite(imputed).all():
                raise ValueError(f"Invalid imputed training values for {case} {model_name}.")
            study_scores = pipeline.predict_proba(grid)[:, 1]
            map_path = model_dir / f"{model_name}_score.tif"
            with rasterio.open(map_path) as src:
                if (src.count != 1 or src.shape != study.shape or src.crs != profile["crs"]
                        or src.transform != profile["transform"] or src.nodata is None):
                    raise ValueError(f"Model map does not match the study grid: {map_path}")
                saved = src.read(1)
                if (np.any(saved[~study] != src.nodata)
                        or not np.allclose(study_scores, saved[study], rtol=0, atol=1e-7)):
                    raise ValueError(f"Saved map does not match fitted model: {map_path}")

            estimator = pipeline.named_steps[step_name]
            explainer = shap.TreeExplainer(
                estimator,
                data=shap.maskers.Independent(imputed, max_samples=len(imputed)),
                model_output="probability",
                feature_perturbation="interventional",
            )
            values = np.asarray(explainer.shap_values(imputed))
            expected = np.asarray(explainer.expected_value)
            if values.shape == (*X.shape, 2) and expected.shape == (2,):
                values, baseline = values[:, :, 1], float(expected[1])
            elif values.shape == X.shape and expected.size == 1:
                baseline = float(expected.reshape(-1)[0])
            else:
                raise ValueError(f"Unexpected SHAP output for {case} {model_name}: {values.shape}")
            error = float(np.max(np.abs(baseline + values.sum(axis=1)
                                        - pipeline.predict_proba(X)[:, 1])))
            if error > 1e-5:
                raise ValueError(f"SHAP additivity failed for {case} {model_name}: {error}")
            summary = pd.DataFrame({
                "case": case,
                "model": model_name,
                "feature": names,
                "mean_abs_shap": np.mean(np.abs(values), axis=0),
                "mean_shap": np.mean(values, axis=0),
            }).sort_values("mean_abs_shap", ascending=False, kind="stable")
            summary.insert(2, "rank", np.arange(1, len(summary) + 1))
            top = summary.head(10).copy()
            top.to_csv(case_dir / f"{model_name}_top10_features.csv", index=False)
            summary.to_csv(case_dir / f"{model_name}_feature_importance.csv", index=False)
            top_names = top.feature.tolist()
            top_indices = [names.index(feature) for feature in top_names]
            points = pd.DataFrame({
                "case": case,
                "model": model_name,
                "point_id": np.repeat(ids, len(top_names)),
                "point_source": np.repeat(sources, len(top_names)),
                "label": np.repeat(labels, len(top_names)),
                "score": np.repeat(pipeline.predict_proba(X)[:, 1], len(top_names)),
                "baseline": baseline,
                "feature": np.tile(top_names, len(ids)),
                "feature_value_imputed": imputed[:, top_indices].reshape(-1),
                "was_imputed": np.isnan(X[:, top_indices]).reshape(-1),
                "shap_value": values[:, top_indices].reshape(-1),
            })
            points.to_csv(case_dir / f"{model_name}_top10_point_contributions.csv", index=False)
            shap.summary_plot(
                values[:, top_indices],
                pd.DataFrame(imputed[:, top_indices], columns=top_names),
                max_display=10,
                show=False,
                plot_size=(10, 6),
            )
            plt.title(f"{case.replace('_', ' ').title()} {model_name.replace('_', ' ').title()}: top 10 SHAP")
            plt.xlabel("SHAP contribution to positive-class model score")
            plt.tight_layout()
            plt.savefig(case_dir / f"{model_name}_top10_beeswarm.png", dpi=180, bbox_inches="tight")
            plt.close()
            model_info[model_name] = {
                "top_features": top_names,
                "baseline_score": baseline,
                "max_additivity_error": error,
                "explained_locations": len(X),
                "score_scale": "positive-class model output; not calibrated",
            }
        (case_dir / "metadata.json").write_text(json.dumps({
            "case": case,
            "status": "Training-location explanations for the full-data fitted map models",
            "method": "Interventional TreeSHAP with each case's imputed labelled training locations as background",
            "interpretation": "SHAP values explain model scores; they are not causal or independent validation.",
            "models": model_info,
        }, indent=2) + "\n", encoding="utf-8")
        print(f"Saved top-10 SHAP results for {case} to {case_dir}", flush=True)
    primary_metrics = pd.read_csv(PRIMARY_DIR / "primary_fold_metrics.csv")
    primary_metrics["case"] = "primary"
    easting_metrics = pd.read_csv(EASTING_DIR / "outer_fold_metrics.csv")
    easting_metrics["case"] = easting_metrics["scenario"].map({
        "scenario1": "scenario1_easting",
        "scenario3": "scenario3_easting",
    })
    comparison = pd.concat((primary_metrics, easting_metrics), ignore_index=True)
    summary = comparison.groupby(["case", "model"], as_index=False).agg(
        mean_outer_fold_roc_auc=("roc_auc", "mean"),
        min_outer_fold_roc_auc=("roc_auc", "min"),
        max_outer_fold_roc_auc=("roc_auc", "max"),
        mean_outer_fold_average_precision=("average_precision", "mean"),
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT_DIR / "nested_tuning_comparison.csv", index=False)


if __name__ == "__main__":
    main()
