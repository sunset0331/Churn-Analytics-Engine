# ChurnGuard Methodology

## 1. Problem Framing

Customer churn prediction is a binary classification problem:
- **Positive class (1):** Customer churns within the observation window
- **Negative class (0):** Customer is retained

**Why accuracy is the wrong metric:**  
The Telco dataset has ~26.5% churn — a naive "predict everyone stays" model achieves 73.5% accuracy. We optimise ROC-AUC, Precision/Recall and a cost-sensitive business metric instead.

---

## 2. Dataset

| Property | Value |
|---|---|
| Source | IBM Telco Customer Churn (Kaggle: `blastchar/telco-customer-churn`) |
| Rows | 7,043 |
| Features | 21 raw → 37 engineered |
| Churn rate | 26.5% (1,869 churned / 5,174 retained) |
| Missing values | 11 rows with blank `TotalCharges` → imputed as `MonthlyCharges × tenure` |

---

## 3. Feature Engineering

### Binary encoding
All `Yes/No` columns (`Partner`, `Dependents`, `PhoneService`, `PaperlessBilling`) are mapped to `1/0`. Compatible with both classic `object` dtype and pandas 2.x `StringDtype`.

### Internet add-on encoding
Columns like `OnlineSecurity`, `TechSupport` etc. have three states: `Yes`, `No`, `No internet service`. The last is treated as `No (0)` — the customer simply doesn't have the product.

### Tenure buckets
```
0–12 months   → new customer
13–24 months  → early retention risk
25–48 months  → medium-term
49–72 months  → long-term / loyal
```

### Interaction features
| Feature | Rationale |
|---|---|
| `charges_x_tenure` | Total revenue exposure — high charges × long tenure signals high CLV |
| `avg_monthly_charge` | `TotalCharges / (tenure + 1)` — smoothed average handles new customers |
| `charges_per_year` | Annualised billing amount |
| `tenure_norm` | `tenure / 72` — normalised 0–1 for linear model compatibility |

### One-hot encoding
`Contract`, `InternetService`, `PaymentMethod`, `MultipleLines`, `gender`, `tenure_bucket` — all one-hot encoded with no dropped baseline (tree models handle this natively).

---

## 4. Class Imbalance Handling

Two strategies are used and compared:

| Strategy | Mechanism | Applied in |
|---|---|---|
| **SMOTE** | Synthetic minority oversampling in feature space | `train_main.py`, `train_baseline.py` |
| **class_weight='balanced'** | Inverse-frequency loss weighting | Logistic Regression only |

SMOTE is applied strictly on the **training fold only**, never on the test set or any validation data used for evaluation.

After SMOTE:
- Training set: 8,278 samples (50% churn / 50% retained)
- Test set: 1,409 samples (26.5% churn — real-world distribution)

---

## 5. Model Selection & Tuning

### Logistic Regression (Baseline)
- Scaled features (StandardScaler)
- `class_weight='balanced'`, `C=0.1`, `solver='lbfgs'`
- Fast to train; provides an interpretable linear baseline

### XGBoost / LightGBM (Main Models)
Both tuned with **Optuna** (Tree-structured Parzen Estimator):
- **40 trials** per model
- **StratifiedKFold (k=5)** cross-validation on training set
- Objective: maximise mean CV ROC-AUC
- Hyperparameters searched: `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`, imbalance handling

---

## 6. Evaluation Results

### Test Set Performance (real Telco data, n=1,409)

| Model | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | **0.845** | 0.516 | 0.808 | 0.630 |
| XGBoost | 0.842 | 0.531 | 0.781 | 0.632 |
| LightGBM | 0.841 | 0.606 | 0.564 | 0.585 |

**Key observations:**
- All three models achieve similar AUC (~0.84), confirming the dataset signal is well-captured
- LR and XGBoost favour high recall (catch more churners) while LightGBM is more conservative
- For retention campaigns, **recall > precision** — it's worse to miss a churner than to over-flag a loyal customer

---

## 7. SHAP Explainability

### Global Feature Importance (mean |SHAP|)

| Rank | Feature | Mean |SHAP| |
|---|---|---|
| 1 | `Contract_Month-to-month` | 0.72719 |
| 2 | `PaymentMethod_Electronic check` | 0.32115 |
| 3 | `tenure` | 0.30033 |
| 4 | `InternetService_Fiber optic` | 0.24959 |
| 5 | `Contract_Two year` | 0.20362 |

**Interpretation:**
- **Month-to-month contract** is the single strongest churn signal — these customers have no lock-in
- **Electronic check** payment correlates with churn — possibly a proxy for financial distress or disengagement
- **Short tenure** (low value) pushes churn probability up — new customers are highest risk
- **Fiber optic** users churn more despite (or because of) higher bills — service satisfaction issues
- **Two-year contracts** strongly reduce churn — the negative SHAP means it pushes prediction toward "retained"

### Local Explanations
SHAP waterfall plots show exactly which features pushed a specific customer's prediction above/below the base rate (26.5%). These are generated interactively in the dashboard for any selected customer.

---

## 8. Cost-Sensitive Threshold Optimisation

### Business Assumptions
| Parameter | Value |
|---|---|
| Customer Lifetime Value (CLV) | $1,200 |
| Retention campaign cost | $80 per customer |
| Campaign retention success rate | 30% |

### Profit Function
```
Expected profit = (TP × retention_rate × CLV) − ((TP + FP) × campaign_cost)
```

### Results

| Threshold | Expected Profit | Precision | Recall |
|---|---|---|---|
| 0.50 (naive) | $61,120 | ~0.53 | ~0.78 |
| **0.32 (optimal)** | **$63,760** | **0.470** | **0.898** |

**+4.3% ROI improvement** over the naive 0.5 cutoff.

The optimal threshold is lower than 0.5 because the cost of missing a churner (losing $1,200 CLV × 30% = $360 net opportunity) outweighs the cost of falsely flagging a retained customer ($80 wasted campaign spend). This asymmetry justifies a more aggressive flagging strategy.
