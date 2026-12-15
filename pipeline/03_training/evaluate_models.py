"""
evaluate_models.py — Evaluates unbiased Nested Spatial CV OOF predictions for
Random Forest and XGBoost and summarizes Option B vs Option A sensitivity results.
"""

import sys
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, auc as sklearn_auc
from sklearn.calibration import calibration_curve

PIPELINE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PIPELINE_DIR))

from config import MODELS_DIR, OUTPUTS_DIR, DATASET_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def plot_evaluation_curves(oof: pd.DataFrame, out_path: Path):
    y = oof["label"].values
    models = [
        ("Random Forest", oof["rf_oof_prob"].values, "#d97706"),
        ("XGBoost", oof["xgb_oof_prob"].values, "#2563eb"),
        ("RF+XGB Consensus", oof["consensus_oof_prob"].values, "#059669"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    # 1. ROC
    ax = axes[0, 0]
    for name, p, col in models:
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, lw=2, color=col, label=f"{name} (OOF AUC={sklearn_auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_title("Out-of-Fold ROC Curves (Nested Spatial CV)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.25)

    # 2. PR
    ax = axes[0, 1]
    base = y.mean()
    for name, p, col in models:
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, lw=2, color=col, label=f"{name} (PR-AUC={sklearn_auc(rec, prec):.3f})")
    ax.axhline(base, ls="--", color="gray", label=f"Baseline ({base:.3f})")
    ax.set_title("Out-of-Fold Precision-Recall Curves")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.25)

    # 3. OOF Success-Rate Curve
    ax = axes[1, 0]
    for name, p, col in models:
        sy = y[np.argsort(-p)]
        cum_dep = np.cumsum(sy) / sy.sum()
        cum_n = np.arange(1, len(sy) + 1) / len(sy)
        ax.plot(cum_n * 100, cum_dep * 100, lw=2, color=col, label=f"{name} (SR-AUC={sklearn_auc(cum_n, cum_dep):.3f})")
    ax.plot([0, 100], [0, 100], "k--", alpha=0.4)
    ax.set_title("OOF Label-Level Success Rate Curves")
    ax.set_xlabel("Top % of Ranked Labelled Locations")
    ax.set_ylabel("Cumulative % of VMS Deposits Captured")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.25)

    # 4. Reliability / Calibration
    ax = axes[1, 1]
    for name, p, col in models:
        frac_pos, mean_pred = calibration_curve(y, p, n_bins=8, strategy="quantile")
        ax.plot(mean_pred, frac_pos, "o-", lw=1.8, color=col, label=name)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_title("OOF Probability Calibration")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Positive Fraction")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.25)

    fig.suptitle("Bathurst Mining Camp VMS MPM — Leak-Free Nested Spatial CV (Option B >= 80%)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved -> {out_path}")


def plot_spatial_folds(oof: pd.DataFrame, out_path: Path):
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]
    for f in sorted(oof["spatial_fold"].unique()):
        neg = oof[(oof["spatial_fold"] == f) & (oof["label"] == 0)]
        pos = oof[(oof["spatial_fold"] == f) & (oof["label"] == 1)]
        c = colors[int(f) % len(colors)]
        ax.scatter(neg["x"], neg["y"], s=18, color=c, alpha=0.45, label=f"Fold {f} barren (n={len(neg)})")
        ax.scatter(pos["x"], pos["y"], s=90, color=c, marker="*", edgecolor="black", linewidth=0.7, label=f"Fold {f} VMS (n={len(pos)})")
    ax.set_title("5-Fold Balanced Buffered Spatial Cross-Validation Blocks (EPSG:2953)")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.set_aspect("equal")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved -> {out_path}")


def write_report(
    sum_df: pd.DataFrame,
    sens_df: pd.DataFrame,
    negative_sens_df: pd.DataFrame,
    negative_diag_df: pd.DataFrame,
    out_path: Path,
):
    params = {}
    p_path = MODELS_DIR / "best_params.json"
    if p_path.exists():
        params = json.loads(p_path.read_text(encoding="utf-8"))

    lines = [
        "# VMS Prospectivity Model Performance Report (Leak-Free Nested Spatial CV)",
        "",
        "**Study area:** Bathurst Mining Camp, New Brunswick, Canada (`EPSG:2953`)  ",
        "**Coverage Rule:** Option B (`>= 80%` valid sanitized continuous features; excludes `uint8`-clipped `mag_rmi_bmc_combined1`)  ",
        "**Validation:** 5-fold balanced geographic outer × 4-fold balanced geographic inner Nested Spatial Block CV with a 5 km buffer (fold-internal median imputation & moderate SMOTE `0.35`)  ",
        "",
        "## 1. Option B Primary Model Performance (45 VMS Deposits, 476 Declustered GeoNB Negatives (>= 1,000 m))",
        "",
        "| Model | Fold ROC-AUC (mean ± SD) | OOF ROC-AUC | Fold PR-AUC / AP (mean ± SD) | Calibrated Bal. Acc | OOF SR-AUC | Top 10% Capture | Top 20% Capture |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in sum_df.iterrows():
        lines.append(
            f"| {r['model']} | {r['roc_auc_mean']:.4f} ± {r['roc_auc_std']:.4f} | {r['oof_roc_auc']:.4f} | "
            f"{r['avg_prec_mean']:.4f} ± {r['avg_prec_std']:.4f} | {r['balanced_acc_mean']:.4f} ± {r['balanced_acc_std']:.4f} | "
            f"{r['oof_sr_auc']:.4f} | {r['oof_capture_top10pct']*100:.1f}% | {r['oof_capture_top20pct']*100:.1f}% |"
        )

    lines += [
        "",
        "## 2. Option B vs. Option A Sensitivity Baselines",
        "",
        "| Configuration | Model | Pos / Total | Features | Fold ROC-AUC | Fold PR-AUC | OOF SR-AUC |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in sens_df.iterrows():
        lines.append(
            f"| {r['config']} | {r['model']} | {int(r['n_pos'])} / {int(r['n_samples'])} | {int(r['n_features'])} | "
            f"{r['roc_auc_mean']:.4f} ± {r['roc_auc_std']:.4f} | {r['avg_prec_mean']:.4f} ± {r['avg_prec_std']:.4f} | {r['oof_sr_auc']:.4f} |"
        )

    if params:
        lines += [
            "",
            "## 3. Final Selected Hyperparameters",
            f"- **Random Forest:** `{params.get('rf')}`",
            f"- **XGBoost:** `{params.get('xgb')}`",
        ]

    if not negative_sens_df.empty:
        lines += [
            "",
            "## 4. Negative-Label Uncertainty Sensitivity",
            "",
            "Feature-space dissimilarity uses average cosine distance from each eligible negative to the positive-deposit feature cloud. "
            "For every outer fold, scoring uses only training-fold positives; top/bottom quartile scenarios are equal-sized and retain the primary spatial folds.",
            "",
            "| Configuration | Model | Pos / Total | Fold ROC-AUC | Fold PR-AUC | OOF SR-AUC |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for _, r in negative_sens_df.iterrows():
            lines.append(
                f"| {r['config']} | {r['model']} | {int(r['n_pos'])} / {int(r['n_samples'])} | "
                f"{r['roc_auc_mean']:.4f} ± {r['roc_auc_std']:.4f} | "
                f"{r['avg_prec_mean']:.4f} ± {r['avg_prec_std']:.4f} | {r['oof_sr_auc']:.4f} |"
            )

    if not negative_diag_df.empty:
        lines += [
            "",
            "### Negative-Label Representativity by Spatial Fold",
            "",
            "| Fold | Dissimilarity Stratum | Negatives | Mean Dissimilarity | Median Dissimilarity |",
            "|---:|---:|---:|---:|---:|",
        ]
        for _, r in negative_diag_df.sort_values(
            ["spatial_fold", "dissimilarity_stratum"]
        ).iterrows():
            lines.append(
                f"| {int(r['spatial_fold'])} | {int(r['dissimilarity_stratum'])} | "
                f"{int(r['n_negatives'])} | {r['mean_dissimilarity']:.3f} | "
                f"{r['median_dissimilarity']:.3f} |"
            )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info(f"Saved -> {out_path}")


def main():
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    oof = pd.read_csv(MODELS_DIR / "oof_predictions.csv")
    sum_df = pd.read_csv(MODELS_DIR / "nested_cv_summary.csv")
    sens_path = MODELS_DIR / "sensitivity_optionA_vs_optionB.csv"
    sens_df = pd.read_csv(sens_path) if sens_path.exists() else sum_df
    negative_sens_path = MODELS_DIR / "negative_label_sensitivity.csv"
    negative_sens_df = pd.read_csv(negative_sens_path) if negative_sens_path.exists() else pd.DataFrame()
    negative_diag_path = DATASET_DIR / "negative_label_diagnostics.csv"
    negative_diag_df = pd.read_csv(negative_diag_path) if negative_diag_path.exists() else pd.DataFrame()

    plot_evaluation_curves(oof, OUTPUTS_DIR / "evaluation_curves.png")
    plot_spatial_folds(oof, OUTPUTS_DIR / "spatial_cv_folds_map.png")
    write_report(
        sum_df,
        sens_df,
        negative_sens_df,
        negative_diag_df,
        OUTPUTS_DIR / "model_performance_report.md",
    )


if __name__ == "__main__":
    main()
