# 🛡️ ChurnGuard — Customer Churn Prediction & Explainability Engine

> *"Built a customer churn prediction system (XGBoost/LightGBM) achieving 84.2% ROC-AUC, with SHAP-based explainability for per-customer risk drivers; designed a cost-sensitive threshold optimizer improving expected retention-campaign ROI by +4.3% over a naive 0.5 cutoff."*

---

## Overview

ChurnGuard is an end-to-end machine learning system for predicting and explaining customer churn in the telecommunications industry. It goes beyond a standard ML notebook by incorporating:

- **Production-grade ML pipeline** — modular ETL, feature engineering, and training scripts
- **SHAP explainability** — both global feature importance and per-customer "why is this person at risk?" explanations
- **Business-aware threshold optimisation** — maximises expected retention-campaign ROI rather than just F1
- **Interactive Streamlit dashboard** — customer risk explorer, cohort views, and live threshold sliders

---

## Key Results

### Model Performance (Real IBM Telco Dataset, n=7,043)

| Model | ROC-AUC | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.845 | 0.516 | 0.808 | 0.630 |
| **XGBoost** (Optuna-tuned) | **0.842** | 0.531 | 0.781 | 0.632 |
| LightGBM (Optuna-tuned) | 0.841 | 0.606 | 0.564 | 0.585 |

> **Why accuracy is not reported:** With 26.5% churn rate, a naive "predict everyone stays" model gets 73.5% accuracy — meaningless for this task. ROC-AUC is the primary metric.

### Top 5 SHAP Feature Drivers

| Rank | Feature | Mean \|SHAP\| | Business Meaning |
|---|---|---|---|
| 1 | `Contract_Month-to-month` | 0.727 | No lock-in → highest churn risk |
| 2 | `PaymentMethod_Electronic check` | 0.321 | Correlates with payment friction & disengagement |
| 3 | `tenure` | 0.300 | Short-tenure customers are highest risk |
| 4 | `InternetService_Fiber optic` | 0.250 | High bill + service dissatisfaction |
| 5 | `Contract_Two year` | 0.204 | Strong retention signal (negative SHAP) |

### Cost-Sensitive Threshold Optimisation

| Setting | Threshold | Profit | Precision | Recall |
|---|---|---|---|---|
| Naive cutoff | 0.50 | $61,120 | 0.530 | 0.781 |
| **Optimal cutoff** | **0.32** | **$63,760** | **0.470** | **0.898** |
| **Improvement** | — | **+4.3% ROI** | — | **+11.7pp recall** |

*Assumptions: CLV = $1,200 · Campaign cost = $80/customer · Retention success rate = 30%*

---

## Repo Structure

```
churnguard/
├── data/
│   ├── raw/                    # telco_churn.csv (downloaded from Kaggle)
│   └── processed/              # features.parquet (37 engineered features)
├── notebooks/
│   ├── 01_eda.ipynb            # Exploratory data analysis
│   ├── 02_feature_engineering.ipynb
│   └── 03_modeling.ipynb       # Model comparison and evaluation
├── src/
│   ├── etl/
│   │   ├── bootstrap_data.py   # Kaggle download + synthetic fallback
│   │   └── data_loader.py      # Load, validate, and clean raw data
│   ├── features/
│   │   └── feature_pipeline.py # Full feature engineering pipeline
│   ├── models/
│   │   ├── train_baseline.py   # Logistic Regression baseline
│   │   ├── train_main.py       # XGBoost + LightGBM + Optuna tuning
│   │   └── threshold_optimizer.py  # Cost-sensitive threshold analysis
│   └── explainability/
│       └── shap_explainer.py   # SHAP TreeExplainer (global + local)
├── dashboards/
│   └── app.py                  # Streamlit interactive dashboard
├── outputs/
│   ├── metrics/                # JSON metric reports per model
│   ├── charts/                 # ROC curves, SHAP plots, threshold curves
│   └── insights/               # Threshold analysis, SHAP values (.npy)
├── docs/
│   ├── architecture.md         # System design and data flow
│   └── methodology.md          # Modelling decisions and full results
└── requirements.txt
```

---

## Setup & Quickstart

### 1. Clone and create environment
```bash
git clone <your-repo-url>
cd churnguard
python3 -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set up Kaggle credentials
```bash
# Download your API token from: https://www.kaggle.com/settings → API → Create New Token
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

### 3. Download data + run the full pipeline
```bash
# Download real Telco dataset from Kaggle
python src/etl/bootstrap_data.py

# Feature engineering
python src/features/feature_pipeline.py

# Train all models (takes ~5 min for Optuna tuning)
python src/models/train_main.py

# SHAP explainability plots
python src/explainability/shap_explainer.py

# Cost-sensitive threshold analysis
python src/models/threshold_optimizer.py
```

### 4. Launch the dashboard
```bash
streamlit run dashboards/app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Dashboard Features

| Tab | What you get |
|---|---|
| **Customer Risk Analyser** | Select any customer → see churn probability + SHAP waterfall explaining *why* |
| **Cohort Explorer** | Segment-level churn distribution (Contract, InternetService, etc.) + risk tier breakdown |
| **Threshold Optimiser** | Adjust CLV/campaign cost assumptions → real-time profit curve + optimal threshold |

---

## Methodology

### Why SMOTE?
The dataset has a 26.5% / 73.5% class split. SMOTE generates synthetic minority samples in feature space, applied **strictly on the training set only** to prevent data leakage. After SMOTE, the training set is balanced at 50/50.

### Why Optuna?
Optuna's Tree-structured Parzen Estimator (TPE) is a Bayesian hyperparameter search that is 5–10× more sample-efficient than grid search. 40 TPE trials typically match the performance of 200+ random search trials.

### Why SHAP TreeExplainer?
For tree ensembles, `TreeExplainer` computes **exact** SHAP values (not approximations) in polynomial time. KernelExplainer would require hours on this dataset; TreeExplainer runs in seconds.

### Why cost-sensitive thresholds?
Standard F1/accuracy optimisation ignores that **false negatives cost more than false positives** in churn: missing a churner means losing ~$360 in recoverable revenue (CLV × retention rate), while a false positive wastes only $80 in campaign spend. The optimal threshold at 0.32 lowers the cutoff to catch 89.8% of churners at a modest precision trade-off.

---

## Outputs Generated

After running the full pipeline, `outputs/` contains:

```
outputs/
├── metrics/
│   ├── baseline_metrics.json       # LR metrics
│   ├── xgb_metrics.json            # XGBoost metrics + best params
│   ├── lgbm_metrics.json           # LightGBM metrics + best params
│   └── model_comparison.json       # Side-by-side comparison
├── charts/
│   ├── baseline_roc.png            # LR ROC curve
│   ├── baseline_confusion_matrix.png
│   ├── model_roc_comparison.png    # All 3 models on same plot
│   ├── feature_importance.png      # XGBoost feature importances
│   ├── shap_summary_beeswarm.png   # Global SHAP beeswarm
│   ├── shap_summary_bar.png        # Global SHAP bar chart
│   ├── shap_waterfall_customer_*.png  # Per-customer explanations
│   ├── threshold_profit_curve.png  # Profit vs threshold
│   └── threshold_precision_recall.png
├── insights/
│   ├── threshold_analysis.json     # Optimal threshold + assumptions
│   ├── shap_values.npy             # Full SHAP matrix (1,409 × 37)
│   └── shap_meta.json              # Base value + sample count
└── models/
    ├── logistic_regression.pkl     # Baseline pipeline
    └── best_model.pkl              # XGBoost (AUC=0.842) + feature names
```

---

## Tech Stack

| Category | Library |
|---|---|
| Data | `pandas`, `numpy` |
| ML | `scikit-learn`, `xgboost`, `lightgbm` |
| Imbalance | `imbalanced-learn` (SMOTE) |
| Explainability | `shap` |
| Hyperparameter tuning | `optuna` |
| Dashboard | `streamlit`, `plotly` |
| Visualisation | `matplotlib`, `seaborn` |

---

## License

MIT — free to use for educational and portfolio purposes.
