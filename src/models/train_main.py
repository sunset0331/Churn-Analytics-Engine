"""
train_main.py
=============
Trains XGBoost and LightGBM models for ChurnGuard with:
- Optuna hyperparameter optimisation (cross-validated)
- StratifiedKFold evaluation
- Side-by-side comparison with baseline metrics
- Saves best model artifact

Outputs:
- outputs/metrics/xgb_metrics.json
- outputs/metrics/lgbm_metrics.json
- outputs/metrics/model_comparison.json
- outputs/charts/model_roc_comparison.png
- outputs/models/best_model.pkl  (whichever is better)
"""

import json
import logging
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import optuna
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"
MODELS_DIR = PROJECT_ROOT / "outputs" / "models"

N_TRIALS = 40       # Optuna trials per model
CV_FOLDS = 5        # StratifiedKFold folds
RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Optuna objectives
# ---------------------------------------------------------------------------

def xgb_objective(trial, X_train, y_train):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 600),
        "max_depth": trial.suggest_int("max_depth", 3, 9),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "gamma": trial.suggest_float("gamma", 0.0, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 2.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 5.0),
        "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 5.0),
        "use_label_encoder": False,
        "eval_metric": "logloss",
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "verbosity": 0,
    }
    model = xgb.XGBClassifier(**params)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    return scores.mean()


def lgbm_objective(trial, X_train, y_train):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 600),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 20, 150),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 2.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 5.0),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
        "is_unbalance": True,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "verbose": -1,
    }
    model = lgb.LGBMClassifier(**params)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    return scores.mean()


# ---------------------------------------------------------------------------
# Train single model
# ---------------------------------------------------------------------------

def tune_and_train(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list,
) -> dict:
    """
    Run Optuna hyperparameter search, refit on full training set,
    evaluate on test set. Returns metrics dict.
    """
    assert model_name in ("xgboost", "lightgbm")
    logger.info(f"Optimising {model_name} with {N_TRIALS} Optuna trials ...")

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))

    if model_name == "xgboost":
        study.optimize(lambda t: xgb_objective(t, X_train, y_train), n_trials=N_TRIALS, show_progress_bar=False)
        best = study.best_params
        best.update({"use_label_encoder": False, "eval_metric": "logloss",
                     "random_state": RANDOM_STATE, "n_jobs": -1, "verbosity": 0})
        model = xgb.XGBClassifier(**best)
    else:
        study.optimize(lambda t: lgbm_objective(t, X_train, y_train), n_trials=N_TRIALS, show_progress_bar=False)
        best = study.best_params
        best.update({"is_unbalance": True, "random_state": RANDOM_STATE, "n_jobs": -1, "verbose": -1})
        model = lgb.LGBMClassifier(**best)

    logger.info(f"{model_name} best CV AUC: {study.best_value:.4f}")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, y_prob)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    logger.info(f"{model_name} → AUC={auc:.4f}  P={precision:.4f}  R={recall:.4f}  F1={f1:.4f}")

    print(f"\n{'='*60}")
    print(f"{model_name.upper()} RESULTS")
    print("="*60)
    print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))
    print(f"ROC-AUC: {auc:.4f}")

    # Feature importance
    if hasattr(model, "feature_importances_"):
        importance_df = pd.DataFrame(
            {"feature": feature_names, "importance": model.feature_importances_}
        ).sort_values("importance", ascending=False)
    else:
        importance_df = None

    metrics = {
        "model": model_name,
        "roc_auc": round(auc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "best_cv_auc": round(study.best_value, 4),
        "best_params": {k: v for k, v in best.items() if k not in
                        ("use_label_encoder", "eval_metric", "n_jobs", "verbosity",
                         "verbose", "random_state", "is_unbalance", "eval_metric")},
        "model_object": model,
        "y_prob": y_prob,
        "importance_df": importance_df,
    }

    return metrics


# ---------------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------------

def save_results(
    xgb_metrics: dict,
    lgbm_metrics: dict,
    lr_metrics: dict,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list,
):
    import pandas as pd

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Serialisable metrics (drop non-serialisable keys)
    _skip = {"model_object", "y_prob", "importance_df", "pipeline"}

    xgb_out = {k: v for k, v in xgb_metrics.items() if k not in _skip}
    lgbm_out = {k: v for k, v in lgbm_metrics.items() if k not in _skip}
    lr_out = {k: v for k, v in lr_metrics.items() if k not in _skip}

    with open(METRICS_DIR / "xgb_metrics.json", "w") as f:
        json.dump(xgb_out, f, indent=2)
    with open(METRICS_DIR / "lgbm_metrics.json", "w") as f:
        json.dump(lgbm_out, f, indent=2)

    # Comparison table
    comparison = {
        "models": [
            {k: v for k, v in lr_out.items() if k not in ("class_weight", "C")},
            xgb_out,
            lgbm_out,
        ]
    }
    with open(METRICS_DIR / "model_comparison.json", "w") as f:
        json.dump(comparison, f, indent=2)
    logger.info(f"Comparison table saved → {METRICS_DIR}/model_comparison.json")

    # ------------------------------------------------------------------
    # ROC comparison plot
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = {"Logistic Regression": "#457b9d", "XGBoost": "#e63946", "LightGBM": "#2a9d8f"}

    for name, mdict in [
        ("Logistic Regression", lr_metrics),
        ("XGBoost", xgb_metrics),
        ("LightGBM", lgbm_metrics),
    ]:
        yp = mdict.get("y_prob")
        if yp is None and "pipeline" in mdict:
            yp = mdict["pipeline"].predict_proba(X_test)[:, 1]
        if yp is not None:
            fpr, tpr, _ = roc_curve(y_test, yp)
            auc = roc_auc_score(y_test, yp)
            ax.plot(fpr, tpr, lw=2.5, color=colors[name], label=f"{name} (AUC = {auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="Random Classifier")
    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate", fontsize=13)
    ax.set_title("ROC Curves — Model Comparison", fontsize=15, fontweight="bold")
    ax.legend(loc="lower right", fontsize=12)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    roc_path = CHARTS_DIR / "model_roc_comparison.png"
    fig.savefig(roc_path, dpi=150)
    plt.close(fig)
    logger.info(f"ROC comparison plot saved → {roc_path}")

    # ------------------------------------------------------------------
    # Feature importance plot for best model
    # ------------------------------------------------------------------
    best_model_metrics = max(
        [xgb_metrics, lgbm_metrics],
        key=lambda m: m["roc_auc"],
    )
    best_name = best_model_metrics["model"]
    imp_df = best_model_metrics.get("importance_df")
    if imp_df is not None:
        top_n = imp_df.head(20)
        fig3, ax3 = plt.subplots(figsize=(10, 7))
        ax3.barh(top_n["feature"][::-1], top_n["importance"][::-1], color="#e63946", edgecolor="white")
        ax3.set_xlabel("Feature Importance", fontsize=12)
        ax3.set_title(f"Top-20 Feature Importances — {best_name}", fontsize=14, fontweight="bold")
        ax3.grid(True, axis="x", alpha=0.3)
        fig3.tight_layout()
        fi_path = CHARTS_DIR / "feature_importance.png"
        fig3.savefig(fi_path, dpi=150)
        plt.close(fig3)
        logger.info(f"Feature importance plot saved → {fi_path}")

    # ------------------------------------------------------------------
    # Save best model
    # ------------------------------------------------------------------
    best_model_obj = best_model_metrics["model_object"]
    best_model_path = MODELS_DIR / "best_model.pkl"
    meta = {
        "model_name": best_name,
        "roc_auc": best_model_metrics["roc_auc"],
        "feature_names": feature_names,
        "model": best_model_obj,
    }
    joblib.dump(meta, best_model_path)
    logger.info(f"Best model ({best_name}, AUC={best_model_metrics['roc_auc']:.4f}) saved → {best_model_path}")

    return best_model_path


import pandas as pd  # noqa: E402 (needed for save_results)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from etl.bootstrap_data import bootstrap
    from etl.data_loader import load_raw
    from features.feature_pipeline import build_features, get_train_test_split
    from models.train_baseline import train_logistic_regression

    # Data prep
    bootstrap()
    df_raw = load_raw()
    df_features = build_features(df_raw)
    X_train, X_test, y_train, y_test, feature_names = get_train_test_split(
        df_features, apply_smote=True
    )

    # Baseline
    lr_metrics = train_logistic_regression(X_train, y_train, X_test, y_test, feature_names)

    # Main models
    xgb_metrics = tune_and_train("xgboost", X_train, y_train, X_test, y_test, feature_names)
    lgbm_metrics = tune_and_train("lightgbm", X_train, y_train, X_test, y_test, feature_names)

    # Save everything
    save_results(xgb_metrics, lgbm_metrics, lr_metrics, X_test, y_test, feature_names)

    print("\n✅ Training complete. Check outputs/metrics/ and outputs/charts/")


if __name__ == "__main__":
    main()
