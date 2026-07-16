# ChurnGuard Architecture

## System Overview

ChurnGuard is a production-style ML pipeline for customer churn prediction with explainability. It is designed as a modular system where each component can be run independently or as part of a full pipeline.

```
┌─────────────────────────────────────────────────────────────────┐
│                          DATA LAYER                             │
│  Kaggle API → data/raw/telco_churn.csv (7,043 rows, 21 cols)   │
│  Synthetic fallback if Kaggle unavailable                        │
└─────────────────────┬───────────────────────────────────────────┘
                       │
┌─────────────────────▼───────────────────────────────────────────┐
│                    FEATURE ENGINEERING                           │
│  - Binary encoding (Yes/No → 0/1)                               │
│  - Internet addon encoding                                       │
│  - Tenure buckets (0-12, 13-24, 25-48, 49-72 months)           │
│  - Interaction: monthly_charges × tenure                         │
│  - One-hot: Contract, InternetService, PaymentMethod            │
│  - SMOTE oversampling on training set (50/50 balance)           │
│  Output: data/processed/features.parquet (7,043 × 37 features) │
└─────────────────────┬───────────────────────────────────────────┘
                       │
┌─────────────────────▼───────────────────────────────────────────┐
│                     MODEL TRAINING                               │
│                                                                  │
│  ┌─────────────────┐  ┌─────────────────┐  ┌────────────────┐  │
│  │ Logistic Regr.  │  │    XGBoost      │  │   LightGBM     │  │
│  │ (Baseline)      │  │ (40 Optuna      │  │ (40 Optuna     │  │
│  │ class_weight=   │  │  trials, CV=5)  │  │  trials, CV=5) │  │
│  │ balanced        │  │                 │  │                │  │
│  │ AUC: 0.845      │  │  AUC: 0.842     │  │  AUC: 0.841   │  │
│  └─────────────────┘  └────────┬────────┘  └────────────────┘  │
│                                │ Best model saved               │
└────────────────────────────────┼────────────────────────────────┘
                                 │
┌────────────────────────────────▼────────────────────────────────┐
│                    EXPLAINABILITY LAYER                          │
│                                                                  │
│  SHAP TreeExplainer                                              │
│  ├── Global: beeswarm summary plot (top-20 features)            │
│  ├── Global: bar chart of mean |SHAP| values                    │
│  └── Local: waterfall plot per customer                         │
│                                                                  │
│  Top drivers: tenure, MonthlyCharges, Contract type,            │
│               TotalCharges, InternetService                     │
└─────────────────────┬───────────────────────────────────────────┘
                       │
┌─────────────────────▼───────────────────────────────────────────┐
│               COST-SENSITIVE THRESHOLD OPTIMIZER                 │
│                                                                  │
│  Assumptions: CLV=$1,200 | Campaign cost=$80 | Retention=30%    │
│  Sweeps thresholds 0.05→0.95 to maximise expected profit        │
│  Naive 0.5 cutoff → Optimised threshold                         │
└─────────────────────┬───────────────────────────────────────────┘
                       │
┌─────────────────────▼───────────────────────────────────────────┐
│                    STREAMLIT DASHBOARD                           │
│                                                                  │
│  Tab 1: Customer Risk Analyser                                   │
│    └── Select customer → probability + SHAP waterfall           │
│  Tab 2: Cohort Explorer                                          │
│    └── Segment distributions, risk tier breakdown               │
│  Tab 3: Threshold Optimiser                                      │
│    └── Interactive sliders for CLV/cost → profit curve          │
└─────────────────────────────────────────────────────────────────┘
```

## Data Flow

```
bootstrap_data.py → telco_churn.csv
                         ↓
data_loader.py → cleaned DataFrame (7,043 rows)
                         ↓
feature_pipeline.py → features.parquet (7,043 × 37)
                         ↓
       ┌─────────────────┴─────────────────┐
  train_baseline.py               train_main.py
  (LogisticRegression)     (XGBoost + LightGBM + Optuna)
       └─────────────────┬─────────────────┘
                         ↓
                best_model.pkl
                         ↓
         ┌───────────────┴────────────────┐
   shap_explainer.py          threshold_optimizer.py
   (SHAP values + plots)      (profit curve + optimal threshold)
         └───────────────┬────────────────┘
                         ↓
                   dashboards/app.py
                   (Streamlit UI)
```

## Key Design Decisions

### Why SMOTE on train set only?
SMOTE is applied strictly to the training set before fitting, never to the test set. This prevents data leakage and ensures evaluation metrics reflect real-world imbalanced performance.

### Why Optuna over GridSearchCV?
Optuna uses Tree-structured Parzen Estimator (TPE) — a Bayesian approach that is far more sample-efficient than grid search. 40 trials with TPE outperforms 200+ random search trials.

### Why cost-sensitive thresholds?
Accuracy and even F1 are poor objectives when misclassification costs are asymmetric. Missing a churner (FN) costs CLV; falsely flagging a retained customer (FP) costs campaign budget. The threshold optimiser explicitly models this trade-off.

### Why SHAP TreeExplainer?
TreeExplainer computes exact SHAP values (not approximations) for tree-based models in O(TLD²) time. For XGBoost/LightGBM, it is orders of magnitude faster than KernelExplainer.
