"""
train_baseline.py
=================
Trains a Logistic Regression baseline model for ChurnGuard.

Evaluates with:
- Precision, Recall, F1 (at 0.5 threshold)
- ROC-AUC
- Classification report
- Confusion matrix

Saves:
- outputs/metrics/baseline_metrics.json
- outputs/charts/baseline_roc.png
"""

import json
import logging
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    ConfusionMatrixDisplay,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"
MODELS_DIR = PROJECT_ROOT / "outputs" / "models"


def train_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list,
    random_state: int = 42,
) -> dict:
    """
    Train a Logistic Regression with StandardScaler.
    Returns a metrics dict.
    """
    logger.info("Training Logistic Regression baseline ...")

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "lr",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    C=0.1,
                    solver="lbfgs",
                    random_state=random_state,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    auc = roc_auc_score(y_test, y_prob)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    logger.info(
        f"LR Baseline → AUC={auc:.4f}  P={precision:.4f}  R={recall:.4f}  F1={f1:.4f}"
    )

    metrics = {
        "model": "Logistic Regression (baseline)",
        "roc_auc": round(auc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "class_weight": "balanced",
        "C": 0.1,
    }

    print("\n" + "=" * 60)
    print("LOGISTIC REGRESSION BASELINE")
    print("=" * 60)
    print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))
    print(f"ROC-AUC: {auc:.4f}")

    # ------------------------------------------------------------------
    # Save model
    # ------------------------------------------------------------------
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "logistic_regression.pkl"
    joblib.dump(pipeline, model_path)
    logger.info(f"Model saved → {model_path}")

    # ------------------------------------------------------------------
    # ROC Curve plot
    # ------------------------------------------------------------------
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, lw=2, color="#e63946", label=f"LR Baseline (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Classifier")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve — Logistic Regression Baseline", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    roc_path = CHARTS_DIR / "baseline_roc.png"
    fig.savefig(roc_path, dpi=150)
    plt.close(fig)
    logger.info(f"ROC curve saved → {roc_path}")

    # ------------------------------------------------------------------
    # Confusion matrix plot
    # ------------------------------------------------------------------
    fig2, ax2 = plt.subplots(figsize=(6, 5))
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Churn", "Churn"])
    disp.plot(ax=ax2, cmap="Blues", colorbar=False)
    ax2.set_title("Confusion Matrix — Logistic Regression", fontsize=13, fontweight="bold")
    fig2.tight_layout()
    cm_path = CHARTS_DIR / "baseline_confusion_matrix.png"
    fig2.savefig(cm_path, dpi=150)
    plt.close(fig2)

    # ------------------------------------------------------------------
    # Save metrics JSON
    # ------------------------------------------------------------------
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = METRICS_DIR / "baseline_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics saved → {metrics_path}")

    # Attach pipeline for downstream use
    metrics["pipeline"] = pipeline
    metrics["y_prob"] = y_prob

    return metrics


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from etl.bootstrap_data import bootstrap
    from etl.data_loader import load_raw
    from features.feature_pipeline import build_features, get_train_test_split

    bootstrap()
    df_raw = load_raw()
    df_features = build_features(df_raw)
    X_train, X_test, y_train, y_test, feature_names = get_train_test_split(
        df_features, apply_smote=True
    )
    train_logistic_regression(X_train, y_train, X_test, y_test, feature_names)


if __name__ == "__main__":
    main()
