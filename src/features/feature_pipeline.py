"""
feature_pipeline.py
===================
Transforms raw Telco churn data into a model-ready feature matrix.

Steps:
1. Drop customerID
2. Tenure buckets (categorical grouping)
3. Binary Yes/No → 0/1
4. Internet add-on columns → 0/1 (No internet service → 0)
5. One-hot encode Contract, InternetService, PaymentMethod, MultipleLines, gender
6. Interaction features: monthly_charges * tenure, charges_per_year
7. Recency-style features: normalised tenure
8. Handle class imbalance: compare SMOTE vs class-weight strategy

Returns X_train, X_test, y_train, y_test and saves processed features.
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# ---------------------------------------------------------------------------
# Column definitions
# ---------------------------------------------------------------------------
BINARY_COLS = [
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
    "SeniorCitizen",
]

INTERNET_ADDON_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

CATEGORICAL_COLS = [
    "Contract",
    "InternetService",
    "PaymentMethod",
    "MultipleLines",
    "gender",
]

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]

TENURE_BINS = [0, 12, 24, 48, 72]
TENURE_LABELS = ["0-12mo", "13-24mo", "25-48mo", "49-72mo"]


# ---------------------------------------------------------------------------
# Individual transform steps
# ---------------------------------------------------------------------------

def encode_binary(df: pd.DataFrame) -> pd.DataFrame:
    """Map Yes/No → 1/0 for binary columns."""
    for col in BINARY_COLS:
        if col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].map({"Yes": 1, "No": 0}).astype(int)
    return df


def encode_internet_addons(df: pd.DataFrame) -> pd.DataFrame:
    """
    Internet addon columns: Yes → 1, No → 0, No internet service → 0.
    """
    for col in INTERNET_ADDON_COLS:
        if col in df.columns:
            df[col] = df[col].map(
                {"Yes": 1, "No": 0, "No internet service": 0, "No phone service": 0}
            ).fillna(0).astype(int)
    return df


def add_tenure_buckets(df: pd.DataFrame) -> pd.DataFrame:
    """Add tenure_bucket column (ordinal string label)."""
    df["tenure_bucket"] = pd.cut(
        df["tenure"],
        bins=TENURE_BINS,
        labels=TENURE_LABELS,
        right=True,
        include_lowest=True,
    ).astype(str)
    return df


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Interaction and derived features:
    - charges_x_tenure: MonthlyCharges * tenure (spend signal)
    - avg_monthly_charge: TotalCharges / (tenure + 1) (smoothed average)
    - charges_per_year: MonthlyCharges * 12
    - tenure_norm: tenure / 72 (normalised 0-1)
    """
    df["charges_x_tenure"] = df["MonthlyCharges"] * df["tenure"]
    df["avg_monthly_charge"] = df["TotalCharges"] / (df["tenure"] + 1)
    df["charges_per_year"] = df["MonthlyCharges"] * 12
    df["tenure_norm"] = df["tenure"] / 72.0
    return df


def one_hot_encode(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode categorical columns (drop first to avoid multicollinearity)."""
    cats_present = [c for c in CATEGORICAL_COLS if c in df.columns]
    if "tenure_bucket" in df.columns:
        cats_present.append("tenure_bucket")
    df = pd.get_dummies(df, columns=cats_present, drop_first=False, dtype=int)
    return df


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all transformation steps and return the feature DataFrame
    (including the target column 'Churn').
    """
    df = df.copy()

    # Drop customerID — not a feature
    df = df.drop(columns=["customerID"], errors="ignore")

    df = encode_binary(df)
    df = encode_internet_addons(df)
    df = add_tenure_buckets(df)
    df = add_interaction_features(df)
    df = one_hot_encode(df)

    # Ensure all columns are numeric
    df = df.apply(pd.to_numeric, errors="coerce").fillna(0)

    return df


def get_train_test_split(
    df_features: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
    apply_smote: bool = True,
):
    """
    Split into train/test and optionally apply SMOTE to the training set.

    Returns:
        X_train, X_test, y_train, y_test (numpy arrays),
        feature_names (list of str)
    """
    target = "Churn"
    X = df_features.drop(columns=[target]).values
    y = df_features[target].values
    feature_names = [c for c in df_features.columns if c != target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    logger.info(
        f"Split: {X_train.shape[0]:,} train / {X_test.shape[0]:,} test  |  "
        f"Churn rate train={y_train.mean():.1%}  test={y_test.mean():.1%}"
    )

    if apply_smote:
        logger.info("Applying SMOTE to training set ...")
        smote = SMOTE(random_state=random_state)
        X_train, y_train = smote.fit_resample(X_train, y_train)
        logger.info(
            f"After SMOTE: {X_train.shape[0]:,} train samples "
            f"(churn rate: {y_train.mean():.1%})"
        )

    return X_train, X_test, y_train, y_test, feature_names


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from etl.data_loader import load_raw

    df_raw = load_raw()
    df_features = build_features(df_raw)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "features.parquet"
    df_features.to_parquet(out_path, index=False)
    logger.info(f"Feature matrix saved → {out_path}  shape={df_features.shape}")

    # Quick stats
    print(f"\nFeature matrix shape: {df_features.shape}")
    print(f"Churn rate: {df_features['Churn'].mean():.1%}")
    print(f"\nFeature names ({len(df_features.columns)-1}):")
    for c in df_features.columns:
        if c != "Churn":
            print(f"  {c}")


if __name__ == "__main__":
    main()
