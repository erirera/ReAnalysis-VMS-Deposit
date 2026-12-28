"""Explain final core-feature map models at the labelled training locations."""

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
from build_preliminary_maps import select_features

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))
from config import DATASET_DIR, ROOT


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


def main() -> None:
    model_dir = ROOT / "outputs" / "preliminary_prospectivity_maps_core11"
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    names = [name for name, _ in select_features(FEATURE_RASTERS, "core11")]
    if metadata.get("geochemistry_selection") != "core11" or metadata["features"] != names:
        raise ValueError("Saved model metadata does not match the core feature manifest.")
    frame = pd.read_parquet(DATASET_DIR / "labelled_feature_matrix.parquet")
    X = frame[names].to_numpy(dtype=float)
    labels = frame["label"].to_numpy()
    coords = frame[["x", "y"]].to_numpy(dtype=float)
    if (frame["point_id"].duplicated().any() or set(labels) != {0, 1}
            or not np.isfinite(coords).all() or np.isinf(X).any()
            or int((labels == 1).sum()) != metadata["training_positives"]
            or int((labels == 0).sum()) != metadata["training_proxy_negatives"]):
        raise ValueError("Invalid training locations, labels or predictor values.")

    out = ROOT / "outputs" / "core11_final_model_shap"
    out.mkdir(parents=True, exist_ok=True)
    summaries, contributions, model_info = [], [], {}
    for name, step_name in MODEL_STEPS.items():
        pipeline = joblib.load(model_dir / f"{name}_model.joblib")
        if not np.array_equal(pipeline.classes_, [0, 1]):
            raise ValueError(f"Unexpected model class order for {name}.")
        imputed = pipeline.named_steps["simpleimputer"].transform(X)
        if imputed.shape != X.shape or not np.isfinite(imputed).all():
            raise ValueError(f"Invalid imputed training values for {name}.")
        scores = pipeline.predict_proba(X)[:, 1]
        with rasterio.open(model_dir / f"{name}_score.tif") as src:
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
        contributions.append(points)

        shap.summary_plot(
            values, pd.DataFrame(imputed, columns=names), max_display=15,
            show=False, plot_size=(11, 7),
        )
        title = "Random Forest" if name == "random_forest" else "XGBoost"
        plt.title(f"{title}: training-location TreeSHAP")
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
    (out / "metadata.json").write_text(json.dumps(result_info, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved explanations to {out}")


if __name__ == "__main__":
    main()
