"""
train_models.py — Leak-free Nested Spatial Block CV for Random Forest and XGBoost
(Option B primary >=80% model + Option A-ZeroPadFree and Option A-Strict baselines).

All imputation (median) and oversampling (moderate SMOTE) occur strictly inside
each training fold via imblearn.pipeline.Pipeline.
"""

import sys
import json
import argparse
import logging
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    roc_auc_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, f1_score, auc as sklearn_auc
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

PIPELINE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PIPELINE_DIR))
sys.path.insert(0, str(PIPELINE_DIR / "02_labels"))

from config import (
    DATASET_DIR, MODELS_DIR, N_OUTER_FOLDS, N_INNER_FOLDS,
    N_OPTUNA_TRIALS, SMOTE_SAMPLING_STRATEGY, SPATIAL_CV_BUFFER_M,
    NEGATIVE_SENSITIVITY_QUARTILE, RANDOM_STATE
)
from mpm_features import OPTION_B_FEATURES, OPTION_A_ZEROPADFREE_FEATURES
from negative_label_utils import compute_cosine_dissimilarity
from spatial_cv import assign_balanced_spatial_folds, buffered_training_mask

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def make_pipeline(model_name: str, params: dict, y_train: np.ndarray, seed: int) -> ImbPipeline:
    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    k_neigh = max(1, min(5, n_pos - 1))

    # Only apply SMOTE if target positive count exceeds current n_pos
    target_pos = int(round(n_neg * SMOTE_SAMPLING_STRATEGY))
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if target_pos > n_pos and n_pos >= 2:
        exact_ratio = target_pos / n_neg
        steps.append(("smote", SMOTE(sampling_strategy=exact_ratio, k_neighbors=k_neigh, random_state=seed)))

    if model_name == "rf":
        clf = RandomForestClassifier(**params, class_weight="balanced", n_jobs=-1, random_state=seed)
    elif model_name == "xgb":
        clf = XGBClassifier(**params, eval_metric="logloss", verbosity=0, n_jobs=-1, random_state=seed)
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    steps.append(("clf", clf))
    return ImbPipeline(steps)


def assign_inner_spatial_folds(coords: np.ndarray, y: np.ndarray, n_splits: int) -> np.ndarray:
    return assign_balanced_spatial_folds(coords, y, n_splits, RANDOM_STATE)


def tune_model(
    model_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    coords_tr: np.ndarray,
    n_trials: int,
    seed: int,
) -> dict:
    inner_folds = assign_inner_spatial_folds(coords_tr, y_tr, N_INNER_FOLDS)
    unique_folds = np.unique(inner_folds)

    def objective(trial):
        if model_name == "rf":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 150, 600),
                "max_depth": trial.suggest_int("max_depth", 4, 24),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 12),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3]),
            }
        else:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 450),
                "max_depth": trial.suggest_int("max_depth", 2, 6),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 8),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 2.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
                "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 5.0),
            }

        aucs = []
        for f in unique_folds:
            va_m = inner_folds == f
            tr_m = buffered_training_mask(coords_tr, inner_folds, f, SPATIAL_CV_BUFFER_M)
            if len(np.unique(y_tr[va_m])) < 2 or len(np.unique(y_tr[tr_m])) < 2:
                continue
            pipe = make_pipeline(model_name, params, y_tr[tr_m], seed)
            pipe.fit(X_tr[tr_m], y_tr[tr_m])
            p = pipe.predict_proba(X_tr[va_m])[:, 1]
            aucs.append(roc_auc_score(y_tr[va_m], p))
        return float(np.mean(aucs)) if aucs else 0.5

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return study.best_params


def optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_t, best_ba = 0.5, -1.0
    for t in np.linspace(0.05, 0.90, 86):
        ba = balanced_accuracy_score(y_true, (y_prob >= t).astype(int))
        if ba > best_ba:
            best_ba, best_t = ba, float(t)
    return best_t


def compute_oof_success_auc(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float, float, float]:
    order = np.argsort(-y_prob)
    sy = y_true[order]
    cum_dep = np.cumsum(sy) / sy.sum()
    cum_area = np.arange(1, len(sy) + 1) / len(sy)
    sr_auc = float(sklearn_auc(cum_area, cum_dep))
    c10 = float(cum_dep[max(0, int(0.10 * len(sy)) - 1)])
    c20 = float(cum_dep[max(0, int(0.20 * len(sy)) - 1)])
    c30 = float(cum_dep[max(0, int(0.30 * len(sy)) - 1)])
    return sr_auc, c10, c20, c30


def select_negative_sensitivity_mask(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    test_fold: int,
    scenario: str,
) -> np.ndarray:
    """Select a fold-internal, equal-sized negative-label scenario."""
    train_mask = folds != test_fold
    neg_mask = y == 0
    neg_indices = np.flatnonzero(neg_mask)
    n_select = max(1, int(round(len(neg_indices) * NEGATIVE_SENSITIVITY_QUARTILE)))

    train_pos = pd.DataFrame(X[train_mask & (y == 1)], columns=OPTION_B_FEATURES)
    candidates = pd.DataFrame(X[neg_mask], columns=OPTION_B_FEATURES)
    scores = compute_cosine_dissimilarity(train_pos, candidates, OPTION_B_FEATURES)

    if scenario == "top":
        selected = neg_indices[np.argsort(-scores)[:n_select]]
    elif scenario == "bottom":
        selected = neg_indices[np.argsort(scores)[:n_select]]
    elif scenario == "random":
        rng = np.random.default_rng(RANDOM_STATE + int(test_fold))
        selected = rng.choice(neg_indices, size=n_select, replace=False)
    else:
        raise ValueError(f"Unsupported negative-label scenario: {scenario}")

    mask = y == 1
    mask[selected] = True
    return mask


def run_nested_cv(
    X: np.ndarray,
    y: np.ndarray,
    coords: np.ndarray,
    folds: np.ndarray,
    n_trials: int,
    tag: str,
    negative_scenario: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Run 5-fold outer x 4-fold inner leak-free Nested Spatial CV for RF & XGB."""
    log.info(f"\n--- Nested Spatial CV: {tag} (N={len(y)}, pos={(y==1).sum()}, neg={(y==0).sum()}, feat={X.shape[1]}) ---")
    oof_rf = np.full(len(y), np.nan, dtype=np.float32)
    oof_xgb = np.full(len(y), np.nan, dtype=np.float32)
    fold_rows = []

    for f in sorted(np.unique(folds)):
        te_m_all = folds == f
        tr_m_all = buffered_training_mask(coords, folds, f, SPATIAL_CV_BUFFER_M)
        scenario_mask = (
            select_negative_sensitivity_mask(X, y, folds, f, negative_scenario)
            if negative_scenario is not None
            else np.ones(len(y), dtype=bool)
        )
        te_m = te_m_all & scenario_mask
        tr_m = tr_m_all & scenario_mask
        X_tr, y_tr, c_tr = X[tr_m], y[tr_m], coords[tr_m]
        X_te, y_te = X[te_m], y[te_m]

        rf_p = tune_model("rf", X_tr, y_tr, c_tr, n_trials=n_trials, seed=RANDOM_STATE + int(f))
        xgb_p = tune_model("xgb", X_tr, y_tr, c_tr, n_trials=n_trials, seed=RANDOM_STATE + int(f))

        rf_pipe = make_pipeline("rf", rf_p, y_tr, RANDOM_STATE + int(f))
        xgb_pipe = make_pipeline("xgb", xgb_p, y_tr, RANDOM_STATE + int(f))
        rf_pipe.fit(X_tr, y_tr)
        xgb_pipe.fit(X_tr, y_tr)

        p_rf_tr = rf_pipe.predict_proba(X_tr)[:, 1]
        p_xgb_tr = xgb_pipe.predict_proba(X_tr)[:, 1]
        t_rf = optimal_threshold(y_tr, p_rf_tr)
        t_xgb = optimal_threshold(y_tr, p_xgb_tr)

        p_rf = rf_pipe.predict_proba(X_te)[:, 1]
        p_xgb = xgb_pipe.predict_proba(X_te)[:, 1]
        p_ens = 0.5 * (p_rf + p_xgb)
        t_ens = optimal_threshold(y_tr, 0.5 * (p_rf_tr + p_xgb_tr))

        oof_rf[te_m] = p_rf
        oof_xgb[te_m] = p_xgb

        for m_name, prob, thr in [("Random Forest", p_rf, t_rf), ("XGBoost", p_xgb, t_xgb), ("RF+XGB Consensus", p_ens, t_ens)]:
            pred = (prob >= thr).astype(int)
            fold_rows.append({
                "config": tag,
                "fold": int(f),
                "model": m_name,
                "n_test": int(len(y_te)),
                "n_pos_test": int((y_te == 1).sum()),
                "n_train": int(tr_m.sum()),
                "n_train_removed_by_buffer": int((~te_m_all & ~tr_m_all).sum()),
                "roc_auc": float(roc_auc_score(y_te, prob)),
                "avg_prec": float(average_precision_score(y_te, prob)),
                "balanced_acc": float(balanced_accuracy_score(y_te, pred)),
                "f1": float(f1_score(y_te, pred, zero_division=0)),
                "brier": float(brier_score_loss(y_te, prob)),
            })
        log.info(
            f"  Fold {f}: RF AUC={fold_rows[-3]['roc_auc']:.4f} AP={fold_rows[-3]['avg_prec']:.4f} | "
            f"XGB AUC={fold_rows[-2]['roc_auc']:.4f} AP={fold_rows[-2]['avg_prec']:.4f}"
        )

    fold_df = pd.DataFrame(fold_rows)
    valid_oof = np.isfinite(oof_rf) & np.isfinite(oof_xgb)
    y_oof = y[valid_oof]
    oof_rf_oof = oof_rf[valid_oof]
    oof_xgb_oof = oof_xgb[valid_oof]
    oof_ens = 0.5 * (oof_rf_oof + oof_xgb_oof)
    summary_rows = []
    for m_name, oof_p in [
        ("Random Forest", oof_rf_oof),
        ("XGBoost", oof_xgb_oof),
        ("RF+XGB Consensus", oof_ens),
    ]:
        sub = fold_df[fold_df["model"] == m_name]
        sr_auc, c10, c20, c30 = compute_oof_success_auc(y_oof, oof_p)
        summary_rows.append({
            "config": tag,
            "model": m_name,
            "n_samples": int(len(y_oof)),
            "n_pos": int((y_oof == 1).sum()),
            "n_features": int(X.shape[1]),
            "roc_auc_mean": float(sub["roc_auc"].mean()),
            "roc_auc_std": float(sub["roc_auc"].std()),
            "oof_roc_auc": float(roc_auc_score(y_oof, oof_p)),
            "avg_prec_mean": float(sub["avg_prec"].mean()),
            "avg_prec_std": float(sub["avg_prec"].std()),
            "oof_avg_prec": float(average_precision_score(y_oof, oof_p)),
            "balanced_acc_mean": float(sub["balanced_acc"].mean()),
            "balanced_acc_std": float(sub["balanced_acc"].std()),
            "brier_mean": float(sub["brier"].mean()),
            "oof_sr_auc": sr_auc,
            "oof_capture_top10pct": c10,
            "oof_capture_top20pct": c20,
            "oof_capture_top30pct": c30,
        })
    return fold_df, pd.DataFrame(summary_rows), oof_rf, oof_xgb


def main():
    parser = argparse.ArgumentParser(description="Train RF & XGBoost via leak-free Nested Spatial CV.")
    parser.add_argument("--trials", type=int, default=N_OPTUNA_TRIALS, help="Optuna trials per fold (default: 25).")
    parser.add_argument("--skip-baselines", action="store_true", help="Skip Option A sensitivity baselines.")
    parser.add_argument(
        "--skip-negative-sensitivity",
        action="store_true",
        help="Skip feature-dissimilarity negative-label sensitivity scenarios.",
    )
    parser.add_argument(
        "--skip-final-fit",
        action="store_true",
        help="Skip final-model tuning and serialization (useful for sensitivity checks).",
    )
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(DATASET_DIR / "labelled_feature_matrix.parquet")
    X_b = df[OPTION_B_FEATURES].values.astype(np.float32)
    y_b = df["label"].values.astype(int)
    coords_b = df[["x", "y"]].values.astype(np.float64)
    folds_b = df["spatial_fold"].values.astype(int)

    # 1. Primary Option B (>=80%, 42 features)
    fold_b, sum_b, oof_rf, oof_xgb = run_nested_cv(
        X_b, y_b, coords_b, folds_b, n_trials=args.trials, tag="Option B (>=80% valid, 42 feat)"
    )

    oof_df = pd.DataFrame({
        "point_id": df["point_id"],
        "name": df["name"],
        "label": y_b,
        "spatial_fold": folds_b,
        "x": df["x"],
        "y": df["y"],
        "valid_feature_frac": df["valid_feature_frac"],
        "n_sensors_valid": df["n_sensors_valid"],
        "rf_oof_prob": oof_rf,
        "xgb_oof_prob": oof_xgb,
        "consensus_oof_prob": 0.5 * (oof_rf + oof_xgb),
    })
    oof_df.to_csv(MODELS_DIR / "oof_predictions.csv", index=False)
    fold_b.to_csv(MODELS_DIR / "nested_cv_fold_metrics.csv", index=False)
    sum_b.to_csv(MODELS_DIR / "nested_cv_summary.csv", index=False)

    # 2. Final HPO & full-fit pipelines for Option B (fold-internal imputer + SMOTE)
    if not args.skip_final_fit:
        log.info("\n--- Tuning Final Option B RF & XGBoost Pipelines ---")
        best_rf_params = tune_model("rf", X_b, y_b, coords_b, n_trials=max(args.trials, 35), seed=RANDOM_STATE)
        best_xgb_params = tune_model("xgb", X_b, y_b, coords_b, n_trials=max(args.trials, 35), seed=RANDOM_STATE)

        rf_final = make_pipeline("rf", best_rf_params, y_b, RANDOM_STATE)
        xgb_final = make_pipeline("xgb", best_xgb_params, y_b, RANDOM_STATE)
        rf_final.fit(X_b, y_b)
        xgb_final.fit(X_b, y_b)

        joblib.dump(rf_final, MODELS_DIR / "rf_best_model.joblib")
        joblib.dump(xgb_final, MODELS_DIR / "xgb_best_model.joblib")

        pd.Series(rf_final.named_steps["clf"].feature_importances_, index=OPTION_B_FEATURES).sort_values(ascending=False).to_csv(
            MODELS_DIR / "rf_feature_importances.csv", header=["importance"]
        )
        pd.Series(xgb_final.named_steps["clf"].feature_importances_, index=OPTION_B_FEATURES).sort_values(ascending=False).to_csv(
            MODELS_DIR / "xgb_feature_importances.csv", header=["importance"]
        )
        with open(MODELS_DIR / "best_params.json", "w", encoding="utf-8") as f:
            json.dump({"rf": best_rf_params, "xgb": best_xgb_params}, f, indent=2)

    # 3. Option A Sensitivity Baselines
    sens_frames = [sum_b]
    if not args.skip_baselines:
        # Option A-ZeroPadFree: 34 features (0% missingness, 0% padding)
        X_a1 = df[OPTION_A_ZEROPADFREE_FEATURES].values.astype(np.float32)
        _, sum_a1, _, _ = run_nested_cv(
            X_a1, y_b, coords_b, folds_b, n_trials=args.trials, tag="Option A-ZeroPadFree (34 feat, 0% NaN)"
        )
        sens_frames.append(sum_a1)

        # Option A-Strict: complete-case rows only (all 42 features non-NaN, 0 imputation)
        cc_mask = df[OPTION_B_FEATURES].notna().all(axis=1).values
        df_cc = df.loc[cc_mask].reset_index(drop=True)
        X_a2 = df_cc[OPTION_B_FEATURES].values.astype(np.float32)
        y_a2 = df_cc["label"].values.astype(int)
        c_a2 = df_cc[["x", "y"]].values.astype(np.float64)
        folds_a2 = assign_balanced_spatial_folds(
            c_a2,
            y_a2,
            N_OUTER_FOLDS,
            RANDOM_STATE,
        )
        _, sum_a2, _, _ = run_nested_cv(
            X_a2, y_a2, c_a2, folds_a2, n_trials=args.trials, tag="Option A-Strict Complete-Case (42 feat, 0 imp)"
        )
        sens_frames.append(sum_a2)

    sens_df = pd.concat(sens_frames, ignore_index=True)
    sens_df.to_csv(MODELS_DIR / "sensitivity_optionA_vs_optionB.csv", index=False)
    log.info("\n=== Option B vs Option A Sensitivity Summary ===")
    log.info("\n" + sens_df[["config", "model", "n_pos", "n_samples", "n_features", "roc_auc_mean", "avg_prec_mean", "oof_sr_auc"]].to_string(index=False))

    if not args.skip_negative_sensitivity:
        negative_sensitivity_frames = [sum_b]
        negative_sensitivity_fold_frames = [fold_b]
        scenario_configs = [
            ("Dissimilarity top quartile", "top"),
            ("Dissimilarity bottom quartile", "bottom"),
            ("Random equal-size sample", "random"),
        ]
        for scenario_name, scenario_key in scenario_configs:
            fold_s, summary_s, _, _ = run_nested_cv(
                X_b,
                y_b,
                coords_b,
                folds_b,
                n_trials=args.trials,
                tag=scenario_name,
                negative_scenario=scenario_key,
            )
            negative_sensitivity_frames.append(summary_s)
            negative_sensitivity_fold_frames.append(fold_s)

        negative_sensitivity_df = pd.concat(
            negative_sensitivity_frames,
            ignore_index=True,
        )
        negative_sensitivity_df.to_csv(
            MODELS_DIR / "negative_label_sensitivity.csv",
            index=False,
        )
        pd.concat(
            negative_sensitivity_fold_frames,
            ignore_index=True,
        ).to_csv(
            MODELS_DIR / "negative_label_sensitivity_fold_metrics.csv",
            index=False,
        )
        log.info("\n=== Negative-Label Feature-Dissimilarity Sensitivity ===")
        log.info(
            "\n" + negative_sensitivity_df[
                ["config", "model", "n_pos", "n_samples", "roc_auc_mean", "avg_prec_mean", "oof_sr_auc"]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
