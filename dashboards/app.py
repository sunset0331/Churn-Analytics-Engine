"""
ChurnGuard Streamlit Dashboard
================================
Interactive dashboard for customer churn prediction and explainability.

Views:
  1. Customer Risk Analyser — select or upload a customer → churn probability + SHAP waterfall
  2. Cohort Risk Explorer — segment-level churn risk distribution
  3. Threshold Optimiser — cost-sensitive slider showing recall vs campaign cost trade-off

Run with:
    streamlit run dashboards/app.py
"""

import json
import sys
import io
import os
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
DASHBOARD_DIR = Path(__file__).resolve().parent
CHURNGUARD_DIR = DASHBOARD_DIR.parent          # .../p1/churnguard/
PROJECT_ROOT = CHURNGUARD_DIR.parent           # .../p1/  (where outputs/ and data/ live)
SRC_DIR = CHURNGUARD_DIR / "src"               # .../p1/churnguard/src/
sys.path.insert(0, str(SRC_DIR))

MODELS_DIR = PROJECT_ROOT / "outputs" / "models"
INSIGHTS_DIR = PROJECT_ROOT / "outputs" / "insights"
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"
DATA_DIR = PROJECT_ROOT / "data"



# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ChurnGuard — Customer Churn Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Main background */
.stApp {
    background: linear-gradient(135deg, #0f0f23 0%, #1a1a3e 50%, #0d1b2a 100%);
    color: #e8e8f0;
}

/* Metric cards */
div[data-testid="metric-container"] {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 12px;
    padding: 16px;
    backdrop-filter: blur(10px);
}

div[data-testid="metric-container"] label {
    color: #a0a0c0 !important;
    font-size: 0.85rem !important;
}

div[data-testid="metric-container"] [data-testid="metric-value"] {
    color: #ffffff !important;
    font-weight: 700 !important;
    font-size: 1.8rem !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: rgba(15, 15, 35, 0.95) !important;
    border-right: 1px solid rgba(255,255,255,0.08);
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(255,255,255,0.03);
    border-radius: 12px;
    padding: 4px;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    color: #a0a0c0;
    font-weight: 500;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #e63946, #c1121f) !important;
    color: white !important;
}

/* Cards */
.churn-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 16px;
    padding: 24px;
    margin: 8px 0;
    backdrop-filter: blur(8px);
}

.risk-high {
    border-left: 4px solid #e63946;
    background: rgba(230, 57, 70, 0.08);
}

.risk-medium {
    border-left: 4px solid #e9c46a;
    background: rgba(233, 196, 106, 0.08);
}

.risk-low {
    border-left: 4px solid #2a9d8f;
    background: rgba(42, 157, 143, 0.08);
}

/* Header */
.hero-title {
    font-size: 2.8rem;
    font-weight: 700;
    background: linear-gradient(135deg, #e63946, #ff6b6b, #ffd93d);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.2rem;
}

.hero-subtitle {
    color: #a0a0c0;
    font-size: 1.1rem;
    margin-bottom: 2rem;
}

/* Probability gauge */
.probability-gauge {
    font-size: 3rem;
    font-weight: 800;
    text-align: center;
    padding: 20px;
    border-radius: 16px;
}

/* Slider */
.stSlider [data-baseweb="slider"] {
    padding: 0 !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #e63946, #c1121f);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    padding: 0.5rem 1.5rem;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(230, 57, 70, 0.4);
}

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #1a1a3e; }
::-webkit-scrollbar-thumb { background: #e63946; border-radius: 3px; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached data loaders
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading model...")
def load_model():
    """Load the best model metadata from disk."""
    model_path = MODELS_DIR / "best_model.pkl"
    if not model_path.exists():
        return None
    return joblib.load(model_path)


@st.cache_data(show_spinner="Loading dataset...")
def load_data():
    """Load raw data and engineered features."""
    try:
        from etl.bootstrap_data import bootstrap
        from etl.data_loader import load_raw
        from features.feature_pipeline import build_features

        bootstrap()
        df_raw = load_raw()
        df_features = build_features(df_raw)
        return df_raw, df_features
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None, None


@st.cache_resource(show_spinner="Computing SHAP values...")
def get_shap_explainer(model_meta, X_sample):
    """Create and fit SHAP explainer (cached after first call)."""
    explainer = shap.TreeExplainer(model_meta["model"])
    # Use a sample for speed
    n = min(500, X_sample.shape[0])
    idx = np.random.choice(X_sample.shape[0], n, replace=False)
    shap_vals = explainer.shap_values(X_sample[idx])
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    return explainer, shap_vals, idx


def load_metrics():
    """Load saved metrics JSONs if available."""
    metrics = {}
    for fname in ["baseline_metrics.json", "xgb_metrics.json", "lgbm_metrics.json",
                  "model_comparison.json"]:
        path = PROJECT_ROOT / "outputs" / "metrics" / fname
        if path.exists():
            with open(path) as f:
                metrics[fname.replace(".json", "")] = json.load(f)
    return metrics


def load_threshold_analysis():
    path = INSIGHTS_DIR / "threshold_analysis.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def get_risk_label(prob: float) -> tuple:
    if prob >= 0.65:
        return "HIGH RISK", "#e63946", "risk-high"
    elif prob >= 0.35:
        return "MEDIUM RISK", "#e9c46a", "risk-medium"
    else:
        return "LOW RISK", "#2a9d8f", "risk-low"


def plot_shap_waterfall(explainer, shap_values_row, feature_names, customer_data, expected_val):
    """Generate SHAP waterfall figure for a single customer."""
    exp = shap.Explanation(
        values=shap_values_row,
        base_values=expected_val,
        data=customer_data,
        feature_names=feature_names,
    )
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("#1a1a3e")
    ax.set_facecolor("#1a1a3e")
    shap.plots.waterfall(exp, max_display=12, show=False)
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=130, bbox_inches="tight",
                facecolor="#1a1a3e", edgecolor="none")
    buf.seek(0)
    plt.close(fig)
    return buf


def compute_profit_at_threshold(y_true, y_prob, threshold, clv, campaign_cost, retention_rate=0.30):
    y_pred = (y_prob >= threshold).astype(int)
    tp = ((y_pred == 1) & (y_true == 1)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    revenue = tp * retention_rate * clv
    cost = (tp + fp) * campaign_cost
    return revenue - cost


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown(
        """
        <div style='text-align:center; padding: 20px 0 10px;'>
            <div style='font-size:3rem'>🛡️</div>
            <div style='font-size:1.4rem; font-weight:700; color:#e63946; margin-top:4px;'>ChurnGuard</div>
            <div style='font-size:0.8rem; color:#a0a0c0; margin-top:4px;'>Churn Intelligence Platform</div>
        </div>
        <hr style='border:1px solid rgba(255,255,255,0.1); margin:12px 0;'>
        """,
        unsafe_allow_html=True,
    )

    metrics = load_metrics()
    threshold_data = load_threshold_analysis()

    if metrics.get("model_comparison"):
        models_list = metrics["model_comparison"].get("models", [])
        if models_list:
            best = max(models_list, key=lambda m: m.get("roc_auc", 0))
            st.markdown("**Active Model**")
            st.markdown(
                f"<div style='background:rgba(230,57,70,0.15); border:1px solid #e63946; "
                f"border-radius:8px; padding:12px; margin:8px 0;'>"
                f"<div style='color:#e63946; font-weight:600; font-size:0.9rem'>{best.get('model','').upper()}</div>"
                f"<div style='color:#fff; font-size:1.4rem; font-weight:700;'>AUC {best.get('roc_auc','—'):.3f}</div>"
                f"<div style='color:#a0a0c0; font-size:0.75rem; margin-top:4px;'>"
                f"F1: {best.get('f1','—')} · Recall: {best.get('recall','—')}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

    if threshold_data:
        st.markdown("**Optimal Threshold**")
        st.markdown(
            f"<div style='color:#2a9d8f; font-weight:600; font-size:1.1rem;'>"
            f"{threshold_data['optimal_threshold']:.2f}</div>"
            f"<div style='color:#a0a0c0; font-size:0.75rem;'>"
            f"+{threshold_data['profit_improvement_pct']:.1f}% ROI vs naive 0.5</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<hr style='border:1px solid rgba(255,255,255,0.08); margin:16px 0;'>", unsafe_allow_html=True)
    st.markdown(
        "<div style='color:#a0a0c0; font-size:0.75rem; text-align:center;'>"
        "Built with XGBoost · LightGBM · SHAP<br>📊 ChurnGuard v1.0</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown(
    """
<div class='hero-title'>🛡️ ChurnGuard</div>
<div class='hero-subtitle'>Customer Churn Prediction &amp; Explainability Engine</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Load data + model
# ---------------------------------------------------------------------------
model_meta = load_model()
df_raw, df_features = load_data()

if model_meta is None:
    st.error(
        "⚠️ No trained model found. Please run the training pipeline first:\n\n"
        "```bash\npython src/models/train_main.py\n```"
    )
    st.stop()

if df_raw is None or df_features is None:
    st.error("⚠️ Could not load data. Please run the bootstrap script first.")
    st.stop()

feature_names = model_meta["feature_names"]
model = model_meta["model"]

# Prepare feature matrix (no target)
target_col = "Churn"
X_all = df_features.drop(columns=[target_col]).values
y_all = df_features[target_col].values
y_prob_all = model.predict_proba(X_all)[:, 1]

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab1, tab2, tab3 = st.tabs([
    "🔍 Customer Risk Analyser",
    "📊 Cohort Explorer",
    "⚖️ Threshold Optimiser",
])


# ============================================================
# TAB 1 — CUSTOMER RISK ANALYSER
# ============================================================

with tab1:
    st.markdown("### 🔍 Individual Customer Risk Analysis")
    st.markdown(
        "Select a customer or upload a CSV row to see their churn probability "
        "and the SHAP explanation driving the prediction."
    )

    col_sel, col_upload = st.columns([2, 1])
    with col_sel:
        customer_idx = st.slider(
            "Select customer (index)",
            min_value=0,
            max_value=len(df_raw) - 1,
            value=0,
            step=1,
            key="customer_slider",
        )
    with col_upload:
        uploaded_file = st.file_uploader(
            "Or upload a customer CSV",
            type=["csv"],
            help="Upload a CSV with the same columns as the Telco dataset",
        )

    # Handle upload
    if uploaded_file is not None:
        try:
            from etl.data_loader import load_raw
            from features.feature_pipeline import build_features
            uploaded_df = pd.read_csv(uploaded_file)
            processed = build_features(uploaded_df)
            # Align columns
            missing_cols = set(feature_names) - set(processed.columns)
            for c in missing_cols:
                processed[c] = 0
            X_customer = processed[feature_names].values
            if len(X_customer) > 0:
                prob = model.predict_proba(X_customer[:1])[:, 1][0]
                customer_idx = None
                customer_X = X_customer[:1]
                customer_row = uploaded_df.iloc[0]
            else:
                st.error("Uploaded CSV appears empty.")
                customer_idx = 0
                customer_X = X_all[customer_idx:customer_idx+1]
                prob = y_prob_all[customer_idx]
                customer_row = df_raw.iloc[customer_idx]
        except Exception as e:
            st.warning(f"Could not process uploaded file: {e}. Using selected customer.")
            customer_idx = 0
            customer_X = X_all[customer_idx:customer_idx+1]
            prob = y_prob_all[customer_idx]
            customer_row = df_raw.iloc[customer_idx]
    else:
        customer_X = X_all[customer_idx:customer_idx+1]
        prob = y_prob_all[customer_idx]
        customer_row = df_raw.iloc[customer_idx]

    risk_label, risk_color, risk_class = get_risk_label(prob)

    # ----- Metrics row -----
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.metric("Churn Probability", f"{prob:.1%}")
    with m2:
        tenure_val = customer_row.get("tenure", "—")
        st.metric("Tenure", f"{tenure_val} mo")
    with m3:
        mc_val = customer_row.get("MonthlyCharges", "—")
        st.metric("Monthly Charges", f"${mc_val:.0f}" if isinstance(mc_val, (int, float)) else mc_val)
    with m4:
        contract_val = customer_row.get("Contract", "—")
        st.metric("Contract", contract_val)
    with m5:
        actual_label = "Churned ✓" if customer_row.get("Churn", 0) == 1 else "Retained ✓"
        st.metric("Actual", actual_label)

    # ----- Risk banner -----
    st.markdown(
        f"<div class='churn-card {risk_class}' style='text-align:center; margin:16px 0;'>"
        f"<div style='font-size:2.5rem; font-weight:800; color:{risk_color};'>{prob:.1%}</div>"
        f"<div style='font-size:1.1rem; color:{risk_color}; font-weight:600; letter-spacing:2px;'>{risk_label}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # ----- SHAP waterfall -----
    st.markdown("#### 🔬 SHAP Explanation — Why is this customer flagged?")
    with st.spinner("Computing SHAP values..."):
        try:
            explainer_obj = shap.TreeExplainer(model)
            shap_vals_customer = explainer_obj.shap_values(customer_X)
            if isinstance(shap_vals_customer, list):
                shap_vals_customer = shap_vals_customer[1]
            expected_val = (
                explainer_obj.expected_value[1]
                if isinstance(explainer_obj.expected_value, list)
                else explainer_obj.expected_value
            )

            buf = plot_shap_waterfall(
                explainer_obj,
                shap_vals_customer[0],
                feature_names,
                customer_X[0],
                expected_val,
            )
            st.image(buf, use_column_width=True)

            # Plain-language explanation
            sorted_idx = np.argsort(np.abs(shap_vals_customer[0]))[::-1]
            st.markdown("**Top risk drivers in plain language:**")
            explanation_lines = []
            for rank, i in enumerate(sorted_idx[:5], 1):
                feat = feature_names[i]
                val = shap_vals_customer[0][i]
                raw = customer_X[0][i]
                direction = "🔴 **increases**" if val > 0 else "🟢 **decreases**"
                explanation_lines.append(
                    f"{rank}. `{feat}` = **{raw:.2f}** → {direction} churn risk (SHAP: {val:+.4f})"
                )
            for line in explanation_lines:
                st.markdown(line)
        except Exception as e:
            st.warning(f"SHAP computation encountered an issue: {e}")

    # ----- Customer details expander -----
    with st.expander("📋 Full Customer Profile"):
        profile_df = pd.DataFrame([customer_row]).T
        profile_df.columns = ["Value"]
        st.dataframe(profile_df, use_container_width=True)


# ============================================================
# TAB 2 — COHORT EXPLORER
# ============================================================

with tab2:
    st.markdown("### 📊 Cohort Churn Risk Explorer")
    st.markdown("Analyse churn risk distribution across customer segments.")

    # Attach probabilities to raw df
    df_viz = df_raw.copy()
    df_viz["churn_probability"] = y_prob_all
    df_viz["risk_tier"] = pd.cut(
        y_prob_all, bins=[0, 0.35, 0.65, 1.0],
        labels=["Low (<35%)", "Medium (35–65%)", "High (>65%)"]
    )

    # ----- Summary metrics -----
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Total Customers", f"{len(df_viz):,}")
    with c2:
        high_risk = (y_prob_all >= 0.65).sum()
        st.metric("High Risk", f"{high_risk:,}", delta=f"{high_risk/len(df_viz):.1%}")
    with c3:
        avg_prob = y_prob_all.mean()
        st.metric("Avg Churn Probability", f"{avg_prob:.1%}")
    with c4:
        actual_churn = df_viz["Churn"].sum() if "Churn" in df_viz.columns else 0
        st.metric("Actual Churned", f"{actual_churn:,}")

    # ----- Segment selector -----
    st.markdown("---")
    segment_col = st.selectbox(
        "Segment by:",
        options=["Contract", "InternetService", "PaymentMethod", "gender", "SeniorCitizen"],
        index=0,
    )

    col_a, col_b = st.columns(2)

    with col_a:
        # Box plot of churn probability by segment
        fig_box = px.box(
            df_viz,
            x=segment_col,
            y="churn_probability",
            color=segment_col,
            title=f"Churn Probability Distribution by {segment_col}",
            color_discrete_sequence=px.colors.qualitative.Set2,
            labels={"churn_probability": "Churn Probability"},
        )
        fig_box.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e8e8f0"),
            title_font_size=14,
            showlegend=False,
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with col_b:
        # Average churn probability bar chart
        avg_by_seg = (
            df_viz.groupby(segment_col)["churn_probability"]
            .mean()
            .sort_values(ascending=False)
            .reset_index()
        )
        fig_bar = px.bar(
            avg_by_seg,
            x=segment_col,
            y="churn_probability",
            color="churn_probability",
            color_continuous_scale=["#2a9d8f", "#e9c46a", "#e63946"],
            title=f"Average Churn Risk by {segment_col}",
            labels={"churn_probability": "Avg Churn Probability"},
        )
        fig_bar.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e8e8f0"),
            title_font_size=14,
            showlegend=False,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # ----- Risk tier distribution -----
    st.markdown("#### Risk Tier Distribution")
    tier_counts = df_viz["risk_tier"].value_counts().sort_index()
    fig_pie = px.pie(
        values=tier_counts.values,
        names=tier_counts.index,
        color=tier_counts.index,
        color_discrete_map={
            "Low (<35%)": "#2a9d8f",
            "Medium (35–65%)": "#e9c46a",
            "High (>65%)": "#e63946",
        },
        title="Customer Risk Tier Distribution",
        hole=0.4,
    )
    fig_pie.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8e8f0"),
        title_font_size=14,
    )
    st.plotly_chart(fig_pie, use_container_width=True)

    # ----- Churn risk scatter -----
    st.markdown("#### Monthly Charges vs Tenure — Churn Risk Map")
    fig_scatter = px.scatter(
        df_viz.sample(min(1000, len(df_viz)), random_state=42),
        x="tenure",
        y="MonthlyCharges",
        color="churn_probability",
        color_continuous_scale=["#2a9d8f", "#e9c46a", "#e63946"],
        title="Churn Risk Heatmap (sample of 1,000 customers)",
        labels={
            "tenure": "Tenure (months)",
            "MonthlyCharges": "Monthly Charges ($)",
            "churn_probability": "Churn Risk",
        },
        opacity=0.75,
        size_max=8,
    )
    fig_scatter.update_layout(
        plot_bgcolor="rgba(20,20,50,0.5)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8e8f0"),
        title_font_size=14,
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    # ----- Filtered high-risk table -----
    with st.expander(f"📋 High-Risk Customers (probability ≥ 65%)  [{high_risk:,} customers]"):
        cols_show = ["customerID", "Contract", "tenure", "MonthlyCharges",
                     "InternetService", "churn_probability"]
        cols_show = [c for c in cols_show if c in df_viz.columns]
        high_risk_df = (
            df_viz[df_viz["churn_probability"] >= 0.65][cols_show]
            .sort_values("churn_probability", ascending=False)
            .head(100)
        )
        high_risk_df["churn_probability"] = high_risk_df["churn_probability"].apply(
            lambda x: f"{x:.1%}"
        )
        st.dataframe(high_risk_df, use_container_width=True)


# ============================================================
# TAB 3 — THRESHOLD OPTIMISER
# ============================================================

with tab3:
    st.markdown("### ⚖️ Cost-Sensitive Threshold Optimiser")
    st.markdown(
        "Adjust business assumptions to find the probability threshold that "
        "**maximises expected campaign ROI** rather than just F1 score."
    )

    # ----- Assumption inputs -----
    col_l, col_r = st.columns(2)
    with col_l:
        clv = st.slider(
            "Customer Lifetime Value (CLV) $",
            min_value=200,
            max_value=5000,
            value=1200,
            step=100,
            help="Expected revenue from retaining a single customer",
        )
        campaign_cost = st.slider(
            "Retention Campaign Cost per Customer $",
            min_value=10,
            max_value=500,
            value=80,
            step=10,
        )
    with col_r:
        retention_rate = st.slider(
            "Campaign Retention Success Rate %",
            min_value=5,
            max_value=70,
            value=30,
            step=5,
            help="% of flagged churners who actually stay when contacted",
        ) / 100.0
        n_points = 100

    # ----- Compute threshold sweep -----
    thresholds = np.linspace(0.05, 0.95, n_points)
    profits, precisions, recalls = [], [], []

    from sklearn.metrics import precision_score as ps, recall_score as rs

    for t in thresholds:
        profit = compute_profit_at_threshold(y_all, y_prob_all, t, clv, campaign_cost, retention_rate)
        y_pred_t = (y_prob_all >= t).astype(int)
        if y_pred_t.sum() > 0:
            p = ps(y_all, y_pred_t, zero_division=0)
            r = rs(y_all, y_pred_t, zero_division=0)
        else:
            p, r = 0.0, 0.0
        profits.append(profit)
        precisions.append(p)
        recalls.append(r)

    optimal_idx = int(np.argmax(profits))
    optimal_t = float(thresholds[optimal_idx])
    optimal_profit = profits[optimal_idx]

    naive_profit = compute_profit_at_threshold(y_all, y_prob_all, 0.5, clv, campaign_cost, retention_rate)
    improvement_pct = (
        ((optimal_profit - naive_profit) / abs(naive_profit) * 100)
        if naive_profit != 0 else 0.0
    )

    # ----- KPI row -----
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Optimal Threshold", f"{optimal_t:.2f}")
    with k2:
        st.metric("Optimal Profit", f"${optimal_profit:,.0f}")
    with k3:
        st.metric("Naive 0.5 Profit", f"${naive_profit:,.0f}")
    with k4:
        st.metric("ROI Improvement", f"{improvement_pct:+.1f}%",
                  delta_color="normal" if improvement_pct >= 0 else "inverse")

    # ----- Profit curve -----
    fig_profit = go.Figure()
    fig_profit.add_trace(go.Scatter(
        x=list(thresholds), y=profits,
        mode="lines", name="Expected Profit",
        line=dict(color="#e63946", width=3),
        fill="tozeroy",
        fillcolor="rgba(230,57,70,0.1)",
    ))
    fig_profit.add_vline(
        x=optimal_t, line_dash="dash", line_color="#2a9d8f", line_width=2,
        annotation_text=f"Optimal: {optimal_t:.2f}",
        annotation_font_color="#2a9d8f",
    )
    fig_profit.add_vline(
        x=0.5, line_dash="dash", line_color="#e9c46a", line_width=2,
        annotation_text="Naive: 0.5",
        annotation_font_color="#e9c46a",
    )
    fig_profit.add_hline(y=0, line_color="rgba(255,255,255,0.3)", line_width=1)
    fig_profit.update_layout(
        title="Expected Profit vs Threshold",
        xaxis_title="Probability Threshold",
        yaxis_title="Expected Profit ($)",
        plot_bgcolor="rgba(20,20,50,0.5)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8e8f0"),
        title_font_size=15,
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    st.plotly_chart(fig_profit, use_container_width=True)

    # ----- Precision-Recall vs threshold -----
    fig_pr = go.Figure()
    fig_pr.add_trace(go.Scatter(
        x=list(thresholds), y=precisions,
        mode="lines", name="Precision",
        line=dict(color="#457b9d", width=2.5),
    ))
    fig_pr.add_trace(go.Scatter(
        x=list(thresholds), y=recalls,
        mode="lines", name="Recall",
        line=dict(color="#e63946", width=2.5),
    ))
    fig_pr.add_vline(
        x=optimal_t, line_dash="dash", line_color="#2a9d8f", line_width=2,
        annotation_text=f"Optimal: {optimal_t:.2f}",
        annotation_font_color="#2a9d8f",
    )
    fig_pr.update_layout(
        title="Precision & Recall vs Threshold",
        xaxis_title="Probability Threshold",
        yaxis_title="Score",
        yaxis=dict(range=[0, 1]),
        plot_bgcolor="rgba(20,20,50,0.5)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8e8f0"),
        title_font_size=15,
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    st.plotly_chart(fig_pr, use_container_width=True)

    # ----- Interpretation -----
    st.markdown("---")
    st.markdown(
        f"""
        <div class='churn-card' style='border-left: 4px solid #2a9d8f;'>
        <h4 style='color:#2a9d8f; margin:0 0 12px'>💡 Business Interpretation</h4>
        <p>With CLV = <b>${clv:,}</b>, campaign cost = <b>${campaign_cost:,}</b>, 
        and a retention success rate of <b>{retention_rate:.0%}</b>:</p>
        <ul>
            <li>The <b>optimal threshold is {optimal_t:.2f}</b> — this maximises expected campaign profit.</li>
            <li>At this threshold, every dollar spent on retention campaigns yields 
            <b>{(optimal_profit / max(1, (y_prob_all >= optimal_t).sum() * campaign_cost)):.2f}x return</b>.</li>
            <li>Compared to naively using 0.5 as the cutoff, the optimised threshold 
            {"improves" if improvement_pct >= 0 else "changes"} expected profit by 
            <b>{improvement_pct:+.1f}%</b>.</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown(
    "<hr style='border:1px solid rgba(255,255,255,0.08); margin:32px 0 16px;'>",
    unsafe_allow_html=True
)
st.markdown(
    "<div style='text-align:center; color:#a0a0c0; font-size:0.8rem;'>"
    "ChurnGuard · Built with Streamlit, SHAP, XGBoost &amp; LightGBM · "
    "A portfolio data science project"
    "</div>",
    unsafe_allow_html=True
)
