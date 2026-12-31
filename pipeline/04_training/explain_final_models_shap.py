"""Explain final core-feature map models at the labelled training locations."""

from __future__ import annotations

import argparse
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
from rasterio.transform import rowcol, xy
import shap

from build_dataset import FEATURE_RASTERS
from build_preliminary_maps import read_predictors, select_features
from negative_label_sensitivity import make_model

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))
from config import DATASET_DIR, ROOT, STUDY_MASK_100M


MODEL_STEPS = {
    "random_forest": "randomforestclassifier",
    "xgboost": "xgbclassifier",
}


def positive_class_shap(values: np.ndarray, expected: np.ndarray, shape: tuple[int, int]):
    """Extract the positive-class explanation or reject unexpected SHAP outputs."""
    values = np.asarray(values)
    expected = np.asarray(expected)
    if values.shape == (*shape, 2) and expected.shape == (2,):
        return values[:, :, 1], float(expected[1])
    if values.shape == shape and expected.size == 1:
        return values, float(expected.reshape(-1)[0])
    raise ValueError(f"Unexpected SHAP values or base-value shapes: {values.shape}, {expected.shape}")


def check_additivity(values: np.ndarray, baseline: float, predictions: np.ndarray) -> float:
    if (values.ndim != 2 or predictions.shape != (len(values),)
            or not np.isfinite(values).all() or not np.isfinite(predictions).all()
            or not np.isfinite(baseline)):
        raise ValueError("SHAP values, baseline and predictions must be finite and aligned.")
    errors = np.abs(baseline + values.sum(axis=1) - predictions)
    maximum = float(errors.max())
    if maximum > 1e-5:
        raise ValueError(f"SHAP values do not reconstruct model scores; maximum error {maximum}.")
    return maximum


def assemble_scenario_training(
    frame: pd.DataFrame, names: list[str], study: np.ndarray, transform,
    grid: np.ndarray, selected: pd.DataFrame | None, scenario: str,
) -> tuple[pd.DataFrame, np.ndarray]:
    if scenario not in ("1", "2", "3", "4") or study.ndim != 2 or not study.any():
        raise ValueError("Expected scenario 1, 2, 3 or 4 and a nonempty study mask.")
    if (frame["point_id"].duplicated().any() or set(frame["label"]) != {0, 1}
            or not np.isfinite(frame[["x", "y"]].to_numpy(dtype=float)).all()
            or grid.shape != (int(study.sum()), len(names)) or np.isinf(grid).any()):
        raise ValueError("Invalid labelled locations or study-grid predictors.")
    coords = frame[["x", "y"]].to_numpy(dtype=float)
    rows, cols = rowcol(transform, coords[:, 0], coords[:, 1])
    rows, cols = np.asarray(rows), np.asarray(cols)
    if ((rows < 0) | (rows >= study.shape[0]) | (cols < 0) | (cols >= study.shape[1])).any():
        raise ValueError("A labelled location lies outside the study grid.")
    if not study[rows, cols].all():
        raise ValueError("A labelled location lies outside the study mask.")
    flat = np.flatnonzero(study)
    label_flat = np.ravel_multi_index((rows, cols), study.shape)
    label_indices = np.searchsorted(flat, label_flat)
    X = frame[names].to_numpy(dtype=np.float32)
    if np.isinf(X).any() or not np.array_equal(grid[label_indices], X, equal_nan=True):
        raise ValueError("Current rasters do not reproduce the labelled predictors.")
    points = frame[["point_id", "label", "x", "y"]].copy()
    points["point_source"] = np.where(points["label"] == 1, "deposit", "reviewed_negative")
    if scenario == "1":
        return points, X

    if selected is None or len(selected) != int((frame["label"] == 0).sum()):
        raise ValueError(f"Scenario {scenario} requires the saved generated-negative selection.")
    indices = selected[["row", "col"]].to_numpy(dtype=float)
    if not np.isfinite(indices).all() or not np.equal(indices, np.floor(indices)).all():
        raise ValueError("Generated-negative row and column indices must be finite integers.")
    sr, sc = indices.astype(int).T
    if ((sr < 0) | (sr >= study.shape[0]) | (sc < 0) | (sc >= study.shape[1])).any():
        raise ValueError("A generated-negative cell lies outside the study grid.")
    selected_flat = np.ravel_multi_index((sr, sc), study.shape)
    if (len(np.unique(selected_flat)) != len(selected_flat) or not study[sr, sc].all()
            or np.isin(selected_flat, label_flat).any()):
        raise ValueError("Generated negatives must occupy distinct, unlabelled study cells.")
    xs, ys = xy(transform, sr, sc, offset="center")
    if not np.allclose(selected[["x", "y"]].to_numpy(dtype=float), np.column_stack((xs, ys)),
                       rtol=0, atol=1e-7):
        raise ValueError("Generated-negative coordinates do not match their raster cells.")
    generated = grid[np.searchsorted(flat, selected_flat)]
    if scenario in ("3", "4") and not np.isfinite(generated).all():
        raise ValueError(f"Scenario {scenario} generated-negative predictors must be complete.")
    retain = np.ones(len(frame), dtype=bool) if scenario == "4" else frame["label"].to_numpy() == 1
    generated_points = pd.DataFrame({
        "point_id": [f"GRID_R{r}_C{c}" for r, c in zip(sr, sc)],
        "label": 0, "x": xs, "y": ys, "point_source": "generated_negative",
    })
    points = pd.concat((points.loc[retain], generated_points), ignore_index=True)
    if points["point_id"].duplicated().any():
        raise ValueError("Generated-negative IDs collide with existing training IDs.")
    return points, np.concatenate((X[retain], generated))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("1", "2", "3", "4"),
                        help="Explain the fixed-model scenario maps.")
    args = parser.parse_args()
    additional_scenario = args.scenario in ("2", "4")
    if additional_scenario:
        model_dir = ROOT / "outputs" / f"negative_strategy_scenario{args.scenario}_easting_quantile_core11"
    elif args.scenario:
        model_dir = ROOT / "outputs" / "scenario1_scenario3_fixed_maps_core11"
    else:
        model_dir = ROOT / "outputs" / "preliminary_prospectivity_maps_core11"
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    names = [name for name, _ in select_features(FEATURE_RASTERS, "core11")]
    if (metadata["features"] != names or
            (args.scenario and not additional_scenario and metadata.get("description") !=
             "Exploratory full-data fixed-model maps for Scenarios 1 and 3") or
            (additional_scenario and not metadata.get("description", "").startswith(
                f"Scenario {args.scenario} ")) or
            (not args.scenario and metadata.get("geochemistry_selection") != "core11")):
        raise ValueError("Saved model metadata does not match the core feature manifest.")
    frame = pd.read_parquet(DATASET_DIR / "labelled_feature_matrix.parquet")
    out = (model_dir / f"scenario{args.scenario}_shap" if args.scenario else
           ROOT / "outputs" / "core11_final_model_shap")
    if args.scenario and out.exists():
        raise FileExistsError(f"Move the existing output directory before exporting: {out}")
    grid = study = profile = None
    if args.scenario:
        with rasterio.open(STUDY_MASK_100M) as src:
            mask = src.read(1)
            if not np.isin(mask, [0, 1]).all():
                raise ValueError("Study mask must consist only of zeros and ones.")
            study = mask == 1
            profile = src.profile.copy()
        grid = read_predictors(select_features(FEATURE_RASTERS, "core11"), study, profile)
        if additional_scenario:
            selections = pd.read_csv(model_dir / "selected_cells.csv", float_precision="round_trip")
            selected = selections.loc[selections["fold"] == "full"]
            if not ((selected["repeat"] == 0) & (selected["seed"] == metadata["seed"])).all():
                raise ValueError("Full-data selection has an unexpected repeat or seed.")
        elif args.scenario == "3":
            selected = pd.read_csv(model_dir / "scenario3_selected_cells.csv", float_precision="round_trip")
        else:
            selected = None
        frame, X = assemble_scenario_training(frame, names, study, profile["transform"], grid, selected,
                                              args.scenario)
    else:
        X = frame[names].to_numpy(dtype=float)
    labels = frame["label"].to_numpy()
    coords = frame[["x", "y"]].to_numpy(dtype=float)
    if (frame["point_id"].duplicated().any() or set(labels) != {0, 1}
            or not np.isfinite(coords).all() or np.isinf(X).any()
            or (not additional_scenario and int((labels == 1).sum()) != metadata["training_positives"])
            or (not args.scenario and int((labels == 0).sum()) != metadata["training_proxy_negatives"])):
        raise ValueError("Invalid training locations, labels or predictor values.")

    out.mkdir(parents=True, exist_ok=True)
    summaries, contributions, model_info = [], [], {}
    for name, step_name in MODEL_STEPS.items():
        if args.scenario:
            pipeline = make_model(name, int(metadata["seed"]), int((labels == 0).sum()),
                                  int((labels == 1).sum()))
            pipeline.fit(X, labels)
            if study is None or profile is None or grid is None:
                raise ValueError("Scenario grid and study mask were not loaded.")
            filename = (f"{name}_full_data_score.tif" if additional_scenario else
                        f"scenario{args.scenario}_{name}.tif")
            with rasterio.open(model_dir / filename) as src:
                if (src.count != 1 or src.shape != study.shape or src.crs != profile["crs"]
                        or src.transform != profile["transform"] or src.nodata is None
                        or (additional_scenario and not src.tags().get("description", "").startswith(
                            f"Scenario {args.scenario} "))
                        or (not additional_scenario and (
                            src.tags().get("scenario") != f"scenario{args.scenario}"
                            or src.tags().get("model") != name))):
                    raise ValueError(f"Invalid saved scenario score raster for {name}.")
                saved = src.read(1)
                if (np.any(saved[~study] != src.nodata) or np.any(saved[study] == src.nodata)
                        or not np.allclose(pipeline.predict_proba(grid)[:, 1], saved[study],
                                           rtol=0, atol=1e-7)):
                    raise ValueError(f"Refitted {name} does not reproduce the entire saved scenario map.")
        else:
            pipeline = joblib.load(model_dir / f"{name}_model.joblib")
        if not np.array_equal(pipeline.classes_, [0, 1]):
            raise ValueError(f"Unexpected model class order for {name}.")
        imputed = pipeline.named_steps["simpleimputer"].transform(X)
        if imputed.shape != X.shape or not np.isfinite(imputed).all():
            raise ValueError(f"Invalid imputed training values for {name}.")
        scores = pipeline.predict_proba(X)[:, 1]
        filename = (f"{name}_full_data_score.tif" if additional_scenario else
                    f"scenario{args.scenario}_{name}.tif" if args.scenario else f"{name}_score.tif")
        with rasterio.open(model_dir / filename) as src:
            rows, columns = rowcol(src.transform, coords[:, 0], coords[:, 1])
            rows, columns = np.asarray(rows), np.asarray(columns)
            if ((rows < 0) | (rows >= src.height) | (columns < 0) | (columns >= src.width)).any():
                raise ValueError(f"Training locations lie outside the {name} score raster.")
            raster_scores = src.read(1)[rows, columns]
        if not np.allclose(scores, raster_scores, atol=1e-7, rtol=0):
            raise ValueError(f"{name} model scores differ from its saved map at labelled locations.")

        background = shap.maskers.Independent(imputed, max_samples=len(imputed))
        explainer = shap.TreeExplainer(
            pipeline.named_steps[step_name],
            data=background,
            model_output="probability",
            feature_perturbation="interventional",
        )
        values, baseline = positive_class_shap(
            explainer.shap_values(imputed), explainer.expected_value, X.shape
        )
        error = check_additivity(values, baseline, scores)
        summary = pd.DataFrame({
            "model": name,
            "feature": names,
            "mean_abs_shap": np.mean(np.abs(values), axis=0),
            "mean_shap": np.mean(values, axis=0),
            "mean_abs_shap_positive": np.mean(np.abs(values[labels == 1]), axis=0),
            "mean_abs_shap_proxy_negative": np.mean(np.abs(values[labels == 0]), axis=0),
        }).sort_values("mean_abs_shap", ascending=False)
        if args.scenario:
            summary = summary.rename(columns={"mean_abs_shap_proxy_negative": "mean_abs_shap_negative"})
        summary.insert(1, "rank", np.arange(1, len(names) + 1))
        summaries.append(summary)

        points = pd.DataFrame({
            "model": name,
            "point_id": np.repeat(frame["point_id"].to_numpy(), len(names)),
            "label": np.repeat(labels, len(names)),
            "score": np.repeat(scores, len(names)),
            "baseline": baseline,
            "feature": np.tile(names, len(frame)),
            "feature_value_imputed": imputed.reshape(-1),
            "was_imputed": np.isnan(X).reshape(-1),
            "shap_value": values.reshape(-1),
        })
        if args.scenario:
            points.insert(2, "point_source", np.repeat(frame["point_source"].to_numpy(), len(names)))
        contributions.append(points)

        shap.summary_plot(
            values, pd.DataFrame(imputed, columns=names), max_display=15,
            show=False, plot_size=(11, 7),
        )
        title = "Random Forest" if name == "random_forest" else "XGBoost"
        scenario_title = f"Scenario {args.scenario} " if args.scenario else ""
        plt.title(f"{scenario_title}{title}: training-location TreeSHAP")
        plt.xlabel("SHAP contribution to positive-class model score")
        plt.tight_layout()
        plt.savefig(out / f"{name}_beeswarm.png", dpi=180, bbox_inches="tight")
        plt.close()
        model_info[name] = {
            "baseline_score": baseline,
            "max_additivity_error": error,
            "score_scale": "positive-class model probability output; not calibrated",
            "training_location_score_mean": float(scores.mean()),
        }
        print(f"\n{name}: baseline {baseline:.6f}; maximum reconstruction error {error:.3g}")
        print(summary.head(10).to_string(index=False))

    pd.concat(summaries, ignore_index=True).to_csv(out / "feature_importance.csv", index=False)
    pd.concat(contributions, ignore_index=True).to_csv(out / "point_contributions.csv", index=False)
    result_info = {
        "status": "exploratory explanations of fitted full-data maps, not independent validation",
        "explained_locations": "all 128 labelled locations used to fit each final model",
        "location_counts": {"known_deposits": int((labels == 1).sum()),
                            "proxy_negatives": int((labels == 0).sum())},
        "feature_count": len(names),
        "background": "all 128 labelled training locations after each model's fitted median imputer",
        "background_weighting": "each labelled location has equal weight; not representative of the study grid",
        "explainer": "TreeExplainer, interventional feature perturbation, positive-class probability output",
        "interpretation": "SHAP contributions sum with the background baseline to the uncalibrated model score",
        "limitations": "Training locations and background are not a study-grid sample; correlated features, "
                       "proxy negatives and training reuse limit interpretation. SHAP is not causal or validation.",
        "shap_version": shap.__version__,
        "models": model_info,
    }
    if args.scenario:
        result_info.update({
            "scenario": f"scenario{args.scenario}",
            "explained_locations": "all scenario-specific deposit and negative training locations",
            "location_counts": {"known_deposits": int((labels == 1).sum()),
                                "reviewed_negatives": int((frame["point_source"] == "reviewed_negative").sum()),
                                "generated_negatives": int((frame["point_source"] == "generated_negative").sum())},
            "background": "all scenario-specific training locations after each model's fitted median imputer",
            "background_weighting": "each training location has equal weight; not representative of the study grid",
            "models_source": "Reconstructed fixed-model fits; verified against every saved map cell.",
            "validation": "Easting folds evaluate models but do not define these full-data maps.",
            "limitations": "Training locations and background are not a study-grid sample; correlated features, "
                           "negative-label uncertainty and training reuse limit interpretation. SHAP is not causal "
                           "or independent validation.",
        })
    (out / "metadata.json").write_text(json.dumps(result_info, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved explanations to {out}")


if __name__ == "__main__":
    main()
