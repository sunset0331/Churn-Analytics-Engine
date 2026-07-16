"""
bootstrap_data.py
=================
Downloads the Telco Customer Churn dataset from Kaggle (primary source).
Synthetic data is a last-resort fallback ONLY if:
  - The Kaggle download fails AND
  - The --synthetic flag is explicitly passed

Usage:
    python src/etl/bootstrap_data.py                  # Download from Kaggle
    python src/etl/bootstrap_data.py --force          # Re-download even if file exists
    python src/etl/bootstrap_data.py --synthetic      # Force synthetic (testing only)

Kaggle credentials:
    The script expects ~/.kaggle/kaggle.json to exist with:
        {"username": "<your-username>", "key": "<your-api-key>"}
    Get yours from: https://www.kaggle.com/settings → API → Create New Token
"""

import os
import sys
import shutil
import logging
import zipfile
import numpy as np
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_CSV = RAW_DATA_DIR / "telco_churn.csv"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

KAGGLE_DATASET = "blastchar/telco-customer-churn"
# The actual filename inside the Kaggle zip
KAGGLE_FILENAME_INSIDE_ZIP = "WA_Fn-UseC_-Telco-Customer-Churn.csv"


# ---------------------------------------------------------------------------
# Kaggle download  (PRIMARY path)
# ---------------------------------------------------------------------------

def try_kaggle_download() -> bool:
    """
    Download the real Telco Customer Churn dataset from Kaggle.
    Returns True on success, False on any failure.
    """
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        logger.error(
            f"Kaggle credentials not found at {kaggle_json}.\n"
            "  → Go to https://www.kaggle.com/settings → API → 'Create New Token'\n"
            "  → This downloads kaggle.json — move it to ~/.kaggle/kaggle.json\n"
            "  → Then re-run this script."
        )
        return False

    # Ensure permissions are correct (Kaggle API enforces this)
    kaggle_json.chmod(0o600)

    try:
        # kaggle v2.2+ uses a pre-instantiated singleton at kaggle.api
        import kaggle
        api = kaggle.api
        api.authenticate()
        logger.info(f"✅ Kaggle authenticated successfully (kaggle v{kaggle.__version__})")
        logger.info(f"📥 Downloading dataset '{KAGGLE_DATASET}' ...")

        RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

        # Download files (unzip=True extracts automatically)
        api.dataset_download_files(
            KAGGLE_DATASET,
            path=str(RAW_DATA_DIR),
            unzip=True,
            quiet=False,
        )

        # The extracted file might have the long IBM name — rename to canonical
        candidate_names = [
            KAGGLE_FILENAME_INSIDE_ZIP,
            "telco_churn.csv",
            "Telco-Customer-Churn.csv",
        ]
        found = None
        for name in candidate_names:
            candidate = RAW_DATA_DIR / name
            if candidate.exists():
                found = candidate
                break

        if found is None:
            # Fallback: look for any CSV in raw dir
            csvs = list(RAW_DATA_DIR.glob("*.csv"))
            if csvs:
                found = csvs[0]
                logger.warning(f"Expected filename not found; using {found.name}")
            else:
                logger.error("Download appeared to succeed but no CSV file found.")
                return False

        if found != OUTPUT_CSV:
            shutil.copy2(found, OUTPUT_CSV)
            if found.name != OUTPUT_CSV.name:
                found.unlink()  # Remove the differently-named copy

        # Quick validation
        df_check = pd.read_csv(OUTPUT_CSV, nrows=5)
        logger.info(
            f"✅ Dataset downloaded and saved → {OUTPUT_CSV}\n"
            f"   Columns: {list(df_check.columns)[:6]} ... ({len(df_check.columns)} total)"
        )
        return True

    except ImportError:
        logger.error(
            "The 'kaggle' package is not installed. Run:\n"
            "  pip install kaggle"
        )
        return False

    except Exception as exc:
        logger.error(f"Kaggle download failed: {exc}")
        return False


# ---------------------------------------------------------------------------
# Synthetic data  (FALLBACK — last resort only)
# ---------------------------------------------------------------------------

def generate_synthetic_data(n_records: int = 7043, random_state: int = 42) -> pd.DataFrame:
    """
    Generate realistic synthetic Telco-style customer records.
    Mirrors the schema and statistical distributions of the real dataset.
    This is a FALLBACK only — real data is strongly preferred.
    """
    logger.warning(
        "⚠️  Generating SYNTHETIC data. This is a fallback because the Kaggle "
        "download failed. Results will not match real-world statistics."
    )
    rng = np.random.default_rng(random_state)

    gender = rng.choice(["Male", "Female"], size=n_records)
    senior_citizen = rng.choice([0, 1], size=n_records, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], size=n_records, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], size=n_records, p=[0.30, 0.70])
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_records, p=[0.55, 0.21, 0.24],
    )
    tenure = np.where(
        contract == "Month-to-month", rng.integers(1, 24, size=n_records),
        np.where(contract == "One year", rng.integers(12, 48, size=n_records),
                 rng.integers(24, 72, size=n_records)),
    )
    phone_service = rng.choice(["Yes", "No"], size=n_records, p=[0.90, 0.10])
    multiple_lines = np.where(
        phone_service == "No", "No phone service",
        rng.choice(["Yes", "No"], size=n_records, p=[0.42, 0.58]),
    )
    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"], size=n_records, p=[0.34, 0.44, 0.22]
    )

    def internet_addon(prob_yes: float) -> np.ndarray:
        return np.array([
            "No internet service" if svc == "No"
            else rng.choice(["Yes", "No"], p=[prob_yes, 1 - prob_yes])
            for svc in internet_service
        ])

    online_security = internet_addon(0.29)
    online_backup = internet_addon(0.34)
    device_protection = internet_addon(0.34)
    tech_support = internet_addon(0.29)
    streaming_tv = internet_addon(0.38)
    streaming_movies = internet_addon(0.39)

    paperless_billing = rng.choice(["Yes", "No"], size=n_records, p=[0.59, 0.41])
    payment_method = rng.choice(
        ["Electronic check", "Mailed check",
         "Bank transfer (automatic)", "Credit card (automatic)"],
        size=n_records, p=[0.34, 0.23, 0.22, 0.21],
    )

    base_charge = np.where(internet_service == "No", 20.0,
                           np.where(internet_service == "Fiber optic", 70.0, 45.0))
    monthly_charges = np.round(
        (base_charge + rng.uniform(-5, 30, size=n_records)).clip(18.0, 120.0), 2
    )
    total_charges = np.round(
        (monthly_charges * tenure + rng.uniform(-50, 50, size=n_records)).clip(0), 2
    )

    churn_logit = (
        -1.5
        + 1.5 * (contract == "Month-to-month").astype(float)
        - 0.5 * (contract == "Two year").astype(float)
        + 0.8 * (internet_service == "Fiber optic").astype(float)
        - 0.03 * tenure
        + 0.02 * (monthly_charges - 65)
        + rng.normal(0, 0.5, size=n_records)
    )
    churn_prob = 1 / (1 + np.exp(-churn_logit))
    churn = np.where(rng.random(n_records) < churn_prob, "Yes", "No")

    df = pd.DataFrame({
        "customerID": [f"SYNTH-{i:07d}" for i in range(1, n_records + 1)],
        "gender": gender, "SeniorCitizen": senior_citizen,
        "Partner": partner, "Dependents": dependents,
        "tenure": tenure, "PhoneService": phone_service,
        "MultipleLines": multiple_lines, "InternetService": internet_service,
        "OnlineSecurity": online_security, "OnlineBackup": online_backup,
        "DeviceProtection": device_protection, "TechSupport": tech_support,
        "StreamingTV": streaming_tv, "StreamingMovies": streaming_movies,
        "Contract": contract, "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method, "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges, "Churn": churn,
    })
    churn_rate = (df["Churn"] == "Yes").mean() * 100
    logger.info(f"Synthetic data generated — {len(df):,} rows, churn rate: {churn_rate:.1f}%")
    return df


# ---------------------------------------------------------------------------
# Main bootstrap entry point
# ---------------------------------------------------------------------------

def bootstrap(force_download: bool = False, force_synthetic: bool = False) -> Path:
    """
    Bootstrap the dataset with the following priority:
      1. Use existing file (if present and not forced to re-download)
      2. Download from Kaggle (PRIMARY)
      3. Generate synthetic data (LAST RESORT — only if --synthetic passed or download failed
         and there's truly no data)

    Args:
        force_download: Re-download even if OUTPUT_CSV exists.
        force_synthetic: Skip Kaggle and use synthetic data (for testing only).

    Returns:
        Path to the final CSV file.
    """
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Use cached file
    if OUTPUT_CSV.exists() and not force_download and not force_synthetic:
        size_mb = OUTPUT_CSV.stat().st_size / 1024 / 1024
        logger.info(
            f"✅ Dataset already exists at {OUTPUT_CSV} ({size_mb:.2f} MB) — skipping download.\n"
            "   Pass --force to re-download."
        )
        return OUTPUT_CSV

    # 2. Synthetic (test mode)
    if force_synthetic:
        logger.warning("--synthetic flag detected. Generating synthetic data (not real Kaggle data).")
        df = generate_synthetic_data()
        df.to_csv(OUTPUT_CSV, index=False)
        logger.info(f"Synthetic dataset saved → {OUTPUT_CSV}  ({len(df):,} rows)")
        return OUTPUT_CSV

    # 3. Kaggle download (PRIMARY path)
    logger.info("Attempting Kaggle download (primary data source) ...")
    success = try_kaggle_download()

    if success and OUTPUT_CSV.exists():
        size_mb = OUTPUT_CSV.stat().st_size / 1024 / 1024
        logger.info(f"🎉 Real Kaggle data ready: {OUTPUT_CSV} ({size_mb:.2f} MB)")
        return OUTPUT_CSV

    # 4. True last resort — synthetic fallback
    logger.error(
        "❌ Kaggle download failed and no existing data found.\n"
        "   Falling back to SYNTHETIC data. Model results will be approximate.\n"
        "   To fix: ensure ~/.kaggle/kaggle.json is present and run again."
    )
    df = generate_synthetic_data()
    df.to_csv(OUTPUT_CSV, index=False)
    logger.warning(f"Synthetic fallback data saved → {OUTPUT_CSV}")
    return OUTPUT_CSV


def is_synthetic() -> bool:
    """Returns True if the current dataset is synthetic (not real Kaggle data)."""
    if not OUTPUT_CSV.exists():
        return False
    df = pd.read_csv(OUTPUT_CSV, nrows=3)
    return df["customerID"].astype(str).str.startswith("SYNTH-").all()


if __name__ == "__main__":
    force = "--force" in sys.argv
    synthetic = "--synthetic" in sys.argv
    path = bootstrap(force_download=force, force_synthetic=synthetic)

    if is_synthetic():
        print(f"\n⚠️  WARNING: Using SYNTHETIC data at: {path}")
        print("   For real results, set up ~/.kaggle/kaggle.json and re-run.")
    else:
        print(f"\n✅ Real Kaggle data ready at: {path}")

    # Show quick stats
    df = pd.read_csv(path)
    print(f"\n📊 Dataset stats:")
    print(f"   Rows    : {len(df):,}")
    print(f"   Columns : {len(df.columns)}")
    churn_col = "Churn"
    if churn_col in df.columns:
        churn_vals = df[churn_col].astype(str).str.strip()
        n_churned = churn_vals.str.lower().isin(["yes", "1"]).sum()
        churn_rate = n_churned / len(df)
        print(f"   Churn   : {churn_rate:.1%}  ({n_churned:,} churned)")
