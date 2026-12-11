"""
shap_analysis.py — Probability-space TreeSHAP explainability for the final
Random Forest and XGBoost Option B models on the 42 continuous raster features.
"""

import sys
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PIPELINE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PIPELINE_DIR))

from config import DATASET_DIR, MODELS_DIR, SHAP_DIR, RANDOM_STATE
from mpm_features import OPTION_B_FEATURES

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def compute_probability_shap(pipe, X: np.ndarray, model_name: str) -> tuple[np.ndarray, np.ndarray]:
    imp = pipe.named_steps["imputer"]
    clf = pipe.named_steps["clf"]
    X_imp = imp.transform(X)

    bg_n = min(150, len(X_imp))
    rng = np.random.default_rng(RANDOM_STATE)
    bg_idx = rng.choice(len(X_imp), size=bg_n, replace=False)
    X_bg = X_imp[bg_idx]

    try:
        explainer = shap.TreeExplainer(clf, data=X_bg, model_output="probability", feature_perturbation="interventional")
        sv = explainer.shap_values(X_imp)
        if isinstance(sv, list):
            sv = sv[1]
        elif sv.ndim == 3:
            sv = sv[:, :, 1]
    except Exception as e:
        log.warning(f"  TreeExplainer probability mode fallback for {model_name} ({e}); using Permutation/Kernel or raw.")
        explainer = shap.Explainer(lambda z: clf.predict_proba(z)[:, 1], X_bg)
        sv = explainer(X_imp, max_evals=min(2 * X_imp.shape[1] + 50, 200)).values

    return np.asarray(sv, dtype=np.float32), X_imp


def save_outputs(sv: np.ndarray, X_imp: np.ndarray, feature_names: list[str], slug: str, title: str):
    mean_abs = np.abs(sv).mean(axis=0)
    mean_signed = sv.mean(axis=0)
    df_imp = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_abs,
        "mean_signed_shap": mean_signed,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    df_imp.to_csv(SHAP_DIR / f"mean_shap_{slug}.csv", index=False)

    df_sv = pd.DataFrame(sv, columns=feature_names)
    df_sv.to_csv(SHAP_DIR / f"shap_values_{slug}.csv", index=False)

    # Bar plot (Top 15)
    top = df_imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top["feature"], top["mean_abs_shap"], color="#2563eb", alpha=0.88)
    ax.set_xlabel("Mean |SHAP| (probability impact)")
    ax.set_title(f"{title} — Top 15 Features by Mean |SHAP|")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(SHAP_DIR / f"shap_bar_{slug}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Beeswarm summary
    plt.figure(figsize=(10, 7))
    shap.summary_plot(sv, X_imp, feature_names=feature_names, max_display=15, show=False)
    plt.title(f"{title} — SHAP Summary")
    plt.tight_layout()
    plt.savefig(SHAP_DIR / f"shap_summary_{slug}.png", dpi=180, bbox_inches="tight")
    plt.close()

    # Text summary
    lines = [f"=== {title} Top 15 Features ==="]
    for i, r in df_imp.head(15).iterrows():
        lines.append(f"{i+1:2d}. {r['feature']:28s}  mean|SHAP|={r['mean_abs_shap']:.5f}")
    (SHAP_DIR / f"shap_report_{slug}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info(f"Saved SHAP outputs for {title} -> {SHAP_DIR}")


def main():
    log.info("=== Stage 5: Probability-Space SHAP Explainability ===")
    SHAP_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(DATASET_DIR / "labelled_feature_matrix.parquet")
    X = df[OPTION_B_FEATURES].values.astype(np.float32)

    for slug, model_file, title in [
        ("rf", "rf_best_model.joblib", "Random Forest (Option B)"),
        ("xgb", "xgb_best_model.joblib", "XGBoost (Option B)"),
    ]:
        pipe = joblib.load(MODELS_DIR / model_file)
        sv, X_imp = compute_probability_shap(pipe, X, title)
        save_outputs(sv, X_imp, OPTION_B_FEATURES, slug, title)


if __name__ == "__main__":
    main()
