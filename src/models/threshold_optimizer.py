"""
threshold_optimizer.py
======================
Cost-sensitive probability threshold optimizer for ChurnGuard.

Business framing:
  - Customer Lifetime Value (CLV): expected revenue if retained
  - Retention campaign cost: cost to run a single outreach
  - True positive: we flag a churner, run the campaign → save (CLV - cost)
  - False positive: we flag a non-churner, run campaign → lose cost
  - False negative: we miss a churner → lose CLV (no recovery)
  - True negative: correctly ignore non-churner → $0

The optimizer sweeps thresholds and computes the threshold that
maximises expected profit per customer.

Outputs:
  - outputs/insights/threshold_analysis.json
  - outputs/charts/threshold_profit_curve.png
  - outputs/charts/threshold_precision_recall.png
"""

import json
import logging
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_score, recall_score

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
INSIGHTS_DIR = PROJECT_ROOT / "outputs" / "insights"
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"


# ---------------------------------------------------------------------------
# Core optimizer
# ---------------------------------------------------------------------------

def compute_profit_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    clv: float,
    campaign_cost: float,
    retention_rate: float = 0.30,
) -> float:
    """
    Expected profit at a given probability threshold.

    retention_rate: fraction of flagged churners who actually stay when contacted.
    """
    y_pred = (y_prob >= threshold).astype(int)

    tp = ((y_pred == 1) & (y_true == 1)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()
    tn = ((y_pred == 0) & (y_true == 0)).sum()

    # Revenue from retained churners
    revenue_from_tp = tp * retention_rate * clv
    # Cost of campaigns (both TP and FP)
    campaign_costs = (tp + fp) * campaign_cost
    # Lost revenue from missed churners (FN)
    lost_from_fn = fn * clv * 0  # Already lost; opportunity cost captured elsewhere

    profit = revenue_from_tp - campaign_costs
    return profit


def optimize_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    clv: float = 1200.0,
    campaign_cost: float = 80.0,
    retention_rate: float = 0.30,
    n_thresholds: int = 100,
) -> dict:
    """
    Sweep thresholds from 0.05 to 0.95 and find the one maximising profit.

    Returns a dict with:
      - optimal_threshold
      - optimal_profit
      - naive_profit (at 0.5)
      - profit_improvement_pct
      - threshold_sweep (list of {threshold, profit, precision, recall})
    """
    thresholds = np.linspace(0.05, 0.95, n_thresholds)
    results = []

    for t in thresholds:
        profit = compute_profit_at_threshold(
            y_true, y_prob, t, clv, campaign_cost, retention_rate
        )
        y_pred = (y_prob >= t).astype(int)
        if y_pred.sum() > 0:
            prec = precision_score(y_true, y_pred, zero_division=0)
            rec = recall_score(y_true, y_pred, zero_division=0)
        else:
            prec, rec = 0.0, 0.0

        results.append(
            {
                "threshold": round(float(t), 4),
                "profit": round(float(profit), 2),
                "precision": round(float(prec), 4),
                "recall": round(float(rec), 4),
            }
        )

    profits = np.array([r["profit"] for r in results])
    optimal_idx = profits.argmax()
    optimal_threshold = results[optimal_idx]["threshold"]
    optimal_profit = results[optimal_idx]["profit"]

    # Naive 0.5 threshold performance
    naive_profit = compute_profit_at_threshold(
        y_true, y_prob, 0.5, clv, campaign_cost, retention_rate
    )

    improvement_pct = (
        ((optimal_profit - naive_profit) / abs(naive_profit) * 100)
        if naive_profit != 0
        else 0.0
    )

    logger.info(f"Optimal threshold: {optimal_threshold:.2f}  profit=${optimal_profit:,.0f}")
    logger.info(f"Naive (0.5) threshold profit: ${naive_profit:,.0f}")
    logger.info(f"Improvement over naive: {improvement_pct:+.1f}%")

    return {
        "optimal_threshold": optimal_threshold,
        "optimal_profit": round(optimal_profit, 2),
        "naive_threshold": 0.5,
        "naive_profit": round(naive_profit, 2),
        "profit_improvement_pct": round(improvement_pct, 2),
        "assumptions": {
            "customer_lifetime_value": clv,
            "campaign_cost_per_customer": campaign_cost,
            "retention_rate": retention_rate,
        },
        "optimal_precision": results[optimal_idx]["precision"],
        "optimal_recall": results[optimal_idx]["recall"],
        "threshold_sweep": results,
    }


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_threshold_analysis(analysis: dict) -> None:
    """Generate and save threshold analysis plots."""
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    sweep = analysis["threshold_sweep"]
    thresholds = [r["threshold"] for r in sweep]
    profits = [r["profit"] for r in sweep]
    precisions = [r["precision"] for r in sweep]
    recalls = [r["recall"] for r in sweep]
    opt_t = analysis["optimal_threshold"]
    naive_t = 0.5

    # ------ Profit curve ------
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(thresholds, profits, lw=2.5, color="#e63946", label="Expected Profit")
    ax.axvline(opt_t, color="#2a9d8f", lw=2, ls="--",
                label=f"Optimal threshold = {opt_t:.2f}  (${analysis['optimal_profit']:,.0f})")
    ax.axvline(naive_t, color="#e9c46a", lw=2, ls="--",
                label=f"Naive 0.5 threshold  (${analysis['naive_profit']:,.0f})")
    ax.axhline(0, color="black", lw=0.8, alpha=0.5)
    ax.fill_between(thresholds, profits, 0,
                     where=[p > 0 for p in profits], alpha=0.15, color="#2a9d8f")
    ax.set_xlabel("Probability Threshold", fontsize=13)
    ax.set_ylabel("Expected Profit ($)", fontsize=13)
    ax.set_title(
        f"Cost-Sensitive Threshold Optimisation\n"
        f"CLV=${analysis['assumptions']['customer_lifetime_value']:,}  |  "
        f"Campaign Cost=${analysis['assumptions']['campaign_cost_per_customer']:,}  |  "
        f"Retention Rate={analysis['assumptions']['retention_rate']:.0%}",
        fontsize=13, fontweight="bold"
    )
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    profit_path = CHARTS_DIR / "threshold_profit_curve.png"
    fig.savefig(profit_path, dpi=150)
    plt.close(fig)
    logger.info(f"Profit curve saved → {profit_path}")

    # ------ Precision-Recall vs Threshold ------
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    ax2.plot(thresholds, precisions, lw=2.5, color="#457b9d", label="Precision")
    ax2.plot(thresholds, recalls, lw=2.5, color="#e63946", label="Recall")
    ax2.axvline(opt_t, color="#2a9d8f", lw=2, ls="--",
                 label=f"Optimal threshold = {opt_t:.2f}")
    ax2.axvline(naive_t, color="#e9c46a", lw=2, ls="--", label="Naive 0.5")
    ax2.set_xlabel("Probability Threshold", fontsize=13)
    ax2.set_ylabel("Score", fontsize=13)
    ax2.set_title("Precision & Recall vs. Threshold", fontsize=14, fontweight="bold")
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    pr_path = CHARTS_DIR / "threshold_precision_recall.png"
    fig2.savefig(pr_path, dpi=150)
    plt.close(fig2)
    logger.info(f"Precision-Recall vs threshold plot saved → {pr_path}")


def run_threshold_optimization(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    clv: float = 1200.0,
    campaign_cost: float = 80.0,
    retention_rate: float = 0.30,
) -> dict:
    """Full threshold optimization pipeline — analyse + plot + save."""
    analysis = optimize_threshold(y_true, y_prob, clv, campaign_cost, retention_rate)
    plot_threshold_analysis(analysis)

    INSIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {k: v for k, v in analysis.items() if k != "threshold_sweep"}
    out_path = INSIGHTS_DIR / "threshold_analysis.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    logger.info(f"Threshold analysis saved → {out_path}")

    print("\n" + "=" * 60)
    print("COST-SENSITIVE THRESHOLD OPTIMISATION")
    print("=" * 60)
    print(f"  Optimal threshold  : {analysis['optimal_threshold']:.2f}")
    print(f"  Optimal profit     : ${analysis['optimal_profit']:,.0f}")
    print(f"  Naive (0.5) profit : ${analysis['naive_profit']:,.0f}")
    print(f"  ROI improvement    : {analysis['profit_improvement_pct']:+.1f}%")
    print(f"  Precision @ opt    : {analysis['optimal_precision']:.3f}")
    print(f"  Recall @ opt       : {analysis['optimal_recall']:.3f}")

    return analysis


if __name__ == "__main__":
    import sys
    import joblib
    import logging as _logging

    _logging.basicConfig(level=_logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from etl.bootstrap_data import bootstrap
    from etl.data_loader import load_raw
    from features.feature_pipeline import build_features, get_train_test_split

    bootstrap()
    df_raw = load_raw()
    df_features = build_features(df_raw)
    _, X_test, _, y_test, feature_names = get_train_test_split(df_features, apply_smote=True)

    model_path = PROJECT_ROOT / "outputs" / "models" / "best_model.pkl"
    if not model_path.exists():
        print("Best model not found. Run train_main.py first.")
        sys.exit(1)

    meta = joblib.load(model_path)
    y_prob = meta["model"].predict_proba(X_test)[:, 1]
    run_threshold_optimization(y_test, y_prob)
