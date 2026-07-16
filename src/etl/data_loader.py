"""
data_loader.py
==============
Loads and validates the raw Telco churn CSV into a clean pandas DataFrame.
Handles type casting, whitespace in TotalCharges, and schema validation.
"""

import logging
from pathlib import Path
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "telco_churn.csv"

# Expected columns (minimal required set)
REQUIRED_COLUMNS = {
    "customerID",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Contract",
    "Churn",
}

BINARY_YES_NO_COLS = [
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
    "Churn",
]

INTERNET_ADDON_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "MultipleLines",
]


def load_raw(path: Path = RAW_CSV) -> pd.DataFrame:
    """
    Load raw CSV and return a validated DataFrame.

    Steps:
    - Read CSV
    - Fix TotalCharges (spaces → NaN → forward-fill with MonthlyCharges*tenure)
    - Encode Churn as binary integer (1 = churned)
    - Validate required columns exist
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Raw data not found at {path}. "
            "Run `python src/etl/bootstrap_data.py` first."
        )

    logger.info(f"Loading raw data from {path} ...")
    df = pd.read_csv(path)
    logger.info(f"Loaded {len(df):,} rows × {len(df.columns)} columns.")

    # ------------------------------------------------------------------
    # Schema validation
    # ------------------------------------------------------------------
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Raw CSV is missing required columns: {missing}")

    # ------------------------------------------------------------------
    # Fix TotalCharges — some rows have " " (whitespace) instead of a number
    # ------------------------------------------------------------------
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    n_missing_tc = df["TotalCharges"].isna().sum()
    if n_missing_tc > 0:
        logger.info(
            f"Imputing {n_missing_tc} missing TotalCharges "
            "with MonthlyCharges * tenure"
        )
        mask = df["TotalCharges"].isna()
        df.loc[mask, "TotalCharges"] = (
            df.loc[mask, "MonthlyCharges"] * df.loc[mask, "tenure"]
        )

    # ------------------------------------------------------------------
    # Encode Churn as binary integer
    # Works with both classic object dtype and pandas 2.x StringDtype
    # ------------------------------------------------------------------
    churn_raw = df["Churn"].astype(str).str.strip()
    df["Churn"] = churn_raw.str.lower().map({"yes": 1, "no": 0, "1": 1, "0": 0}).astype(int)

    # ------------------------------------------------------------------
    # Standardise SeniorCitizen to int (sometimes loaded as float or string)
    # ------------------------------------------------------------------
    if "SeniorCitizen" in df.columns:
        df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce").fillna(0).astype(int)

    n_churned = int(df["Churn"].sum())
    churn_rate = n_churned / len(df) * 100
    logger.info(
        f"Data loaded successfully. Churn rate: {churn_rate:.1f}%  "
        f"({n_churned:,} churned / {len(df):,} total)"
    )
    return df


def load_processed(path: Path = None) -> pd.DataFrame:
    """Load processed (feature-engineered) data."""
    if path is None:
        path = PROJECT_ROOT / "data" / "processed" / "features.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Processed data not found at {path}. "
            "Run `python src/features/feature_pipeline.py` first."
        )
    logger.info(f"Loading processed data from {path} ...")
    return pd.read_parquet(path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    df = load_raw()
    print(df.head())
    print(df.dtypes)
