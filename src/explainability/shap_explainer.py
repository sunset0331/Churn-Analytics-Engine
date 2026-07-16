"""
shap_explainer.py
=================
SHAP-based explainability for ChurnGuard's best model.

Generates:
1. Global summary plot (beeswarm) — overall feature impact
2. Global bar chart — mean |SHAP| per feature
3. Per-customer waterfall plot — "why is THIS customer at risk?"

Outputs:
  - outputs/charts/shap_summary_beeswarm.png
  - outputs/charts/shap_summary_bar.png
  - outputs/charts/shap_waterfall_sample_{idx}.png

Also exports SHAP values array to:
  - outputs/insights/shap_values.npy
  - outputs/insights/shap_feature_names.json
"""

import json
import logging
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for server/CI use
import matplotlib.pyplot as plt
import numpy as np
import shap

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"
INSIGHTS_DIR = PROJECT_ROOT / "outputs" / "insights"
MODELS_DIR = PROJECT_ROOT / "outputs" / "models"


# ---------------------------------------------------------------------------
# Core explainer
# ---------------------------------------------------------------------------

class ChurnSHAPExplainer:
    """
    Wraps SHAP TreeExplainer for global and local explanations.
    Supports XGBoost and LightGBM models loaded from the best_model.pkl artifact.
    """

    def __init__(self, model_meta: dict):
        self.model = model_meta["model"]
        self.feature_names = model_meta["feature_names"]
        self.model_name = model_meta["model_name"]
        self.explainer = None
        self.shap_values = None

    def fit(self, X: np.ndarray) -> "ChurnSHAPExplainer":
        """
        Compute SHAP values for the provided data matrix.
        Uses TreeExplainer (fast, exact for tree-based models).
        """
        logger.info(f"Computing SHAP values for {X.shape[0]:,} samples using TreeExplainer ...")
        self.explainer = shap.TreeExplainer(self.model)
        self.shap_values = self.explainer.shap_values(X)

        # For binary classification, LightGBM may return list of 2 arrays
        if isinstance(self.shap_values, list):
            self.shap_values = self.shap_values[1]  # positive class

        logger.info(f"SHAP values computed. Shape: {self.shap_values.shape}")
        return self

    def plot_summary_beeswarm(self, X: np.ndarray, max_display: int = 20) -> Path:
        """SHAP beeswarm summary plot — shows distribution of impact per feature."""
        CHARTS_DIR.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            self.shap_values,
            X,
            feature_names=self.feature_names,
            max_display=max_display,
            show=False,
            plot_type="dot",
        )
        plt.title(f"SHAP Summary — {self.model_name}", fontsize=14, fontweight="bold", pad=15)
        plt.tight_layout()
        out_path = CHARTS_DIR / "shap_summary_beeswarm.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"SHAP beeswarm plot saved → {out_path}")
        return out_path

    def plot_summary_bar(self, max_display: int = 20) -> Path:
        """Global bar chart of mean |SHAP| values."""
        CHARTS_DIR.mkdir(parents=True, exist_ok=True)
        mean_abs = np.abs(self.shap_values).mean(axis=0)
        sorted_idx = mean_abs.argsort()[::-1][:max_display]
        top_features = [self.feature_names[i] for i in sorted_idx]
        top_values = mean_abs[sorted_idx]

        fig, ax = plt.subplots(figsize=(10, 8))
        bars = ax.barh(top_features[::-1], top_values[::-1], color="#e63946", edgecolor="white")
        ax.set_xlabel("Mean |SHAP Value|  (average impact on model output)", fontsize=12)
        ax.set_title(f"Global Feature Importance (SHAP) — {self.model_name}",
                     fontsize=14, fontweight="bold")
        ax.grid(True, axis="x", alpha=0.3)
        # Annotate values
        for bar, val in zip(bars, top_values[::-1]):
            ax.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
                    f"{val:.4f}", va="center", fontsize=9, color="#333")
        fig.tight_layout()
        out_path = CHARTS_DIR / "shap_summary_bar.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        logger.info(f"SHAP bar chart saved → {out_path}")
        return out_path

    def plot_waterfall(self, X: np.ndarray, customer_idx: int = 0) -> Path:
        """Waterfall plot for a single customer (local explanation)."""
        CHARTS_DIR.mkdir(parents=True, exist_ok=True)

        # Build SHAP Explanation object
        explanation = shap.Explanation(
            values=self.shap_values[customer_idx],
            base_values=self.explainer.expected_value
                if not isinstance(self.explainer.expected_value, list)
                else self.explainer.expected_value[1],
            data=X[customer_idx],
            feature_names=self.feature_names,
        )

        plt.figure(figsize=(12, 7))
        shap.plots.waterfall(explanation, max_display=15, show=False)
        plt.title(
            f"SHAP Waterfall — Customer #{customer_idx}  (Local Explanation)",
            fontsize=13, fontweight="bold", pad=20
        )
        plt.tight_layout()
        out_path = CHARTS_DIR / f"shap_waterfall_customer_{customer_idx}.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"SHAP waterfall for customer #{customer_idx} saved → {out_path}")
        return out_path

    def get_top_features(self, n: int = 5) -> list:
        """Return top-N features by mean |SHAP| as a list of (feature, mean_abs_shap) tuples."""
        mean_abs = np.abs(self.shap_values).mean(axis=0)
        sorted_idx = mean_abs.argsort()[::-1][:n]
        return [(self.feature_names[i], round(float(mean_abs[i]), 5)) for i in sorted_idx]

    def save_shap_values(self, X: np.ndarray) -> None:
        """Persist SHAP values and feature names for downstream use (dashboard, notebooks)."""
        INSIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        npy_path = INSIGHTS_DIR / "shap_values.npy"
        np.save(npy_path, self.shap_values)

        feat_path = INSIGHTS_DIR / "shap_feature_names.json"
        with open(feat_path, "w") as f:
            json.dump(self.feature_names, f, indent=2)

        base_val = (
            float(self.explainer.expected_value)
            if not isinstance(self.explainer.expected_value, list)
            else float(self.explainer.expected_value[1])
        )
        meta_path = INSIGHTS_DIR / "shap_meta.json"
        with open(meta_path, "w") as f:
            json.dump({"base_value": base_val, "n_samples": int(self.shap_values.shape[0])}, f, indent=2)

        logger.info(f"SHAP values saved → {npy_path}")

    def explain_customer_text(self, X: np.ndarray, customer_idx: int, threshold: float = 0.5) -> str:
        """
        Generate a plain-language explanation for a single customer.
        Returns a formatted string suitable for display in the dashboard.
        """
        shap_vals = self.shap_values[customer_idx]
        customer_data = X[customer_idx]

        # Sort features by absolute SHAP value
        sorted_idx = np.argsort(np.abs(shap_vals))[::-1]

        lines = []
        lines.append("🔍 **Why is this customer at risk?**\n")
        for rank, i in enumerate(sorted_idx[:5], 1):
            feat = self.feature_names[i]
            val = shap_vals[i]
            raw = customer_data[i]
            direction = "⬆️ increases" if val > 0 else "⬇️ decreases"
            lines.append(
                f"{rank}. **{feat}** = {raw:.2f} → {direction} churn risk "
                f"(SHAP: {val:+.4f})"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from etl.bootstrap_data import bootstrap
    from etl.data_loader import load_raw
    from features.feature_pipeline import build_features, get_train_test_split

    bootstrap()
    df_raw = load_raw()
    df_features = build_features(df_raw)
    _, X_test, _, y_test, _ = get_train_test_split(df_features, apply_smote=True)

    model_path = MODELS_DIR / "best_model.pkl"
    if not model_path.exists():
        print("Best model not found. Run train_main.py first.")
        sys.exit(1)

    meta = joblib.load(model_path)
    explainer = ChurnSHAPExplainer(meta)
    explainer.fit(X_test)
    explainer.plot_summary_beeswarm(X_test)
    explainer.plot_summary_bar()

    # Waterfall plots for a few sample customers
    for idx in [0, 1, 5]:
        explainer.plot_waterfall(X_test, customer_idx=idx)

    explainer.save_shap_values(X_test)

    top_5 = explainer.get_top_features(5)
    print("\n🏆 Top 5 SHAP features:")
    for feat, val in top_5:
        print(f"  {feat}: {val:.5f}")


if __name__ == "__main__":
    main()
