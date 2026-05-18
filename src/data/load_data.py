"""
load_data.py — Data loading utilities.

Responsible for reading raw data from disk and providing basic
dataset diagnostics. This module does NOT transform the data —
separation of concerns is key in production ML systems.

PROFESSOR NOTE:
  The dataset uses 7 transaction features that together represent
  both static cardholder attributes (age) and dynamic behavioral
  signals (velocity, device trust). This mix is intentional:
  fraud detection requires both "who you are" and "what you're doing".
"""

import pandas as pd
import logging
from pathlib import Path
from src.config.config import DATA_PATH, TARGET

logger = logging.getLogger(__name__)


def load_raw_data(path: Path = None) -> pd.DataFrame:
    """
    Load the raw creditcard CSV from disk.

    Args:
        path: Optional override path. Defaults to config DATA_PATH.

    Returns:
        pd.DataFrame with all raw columns.

    Raises:
        FileNotFoundError: If the CSV does not exist at the given path.
    """
    if path is None:
        path = DATA_PATH

    if not Path(path).exists():
        raise FileNotFoundError(
            f"Dataset not found at: {path}\n"
            "Download 'Credit Card Fraud Detection Dataset (10k)' from Kaggle "
            "and place the CSV at data/raw/creditcard.csv"
        )

    logger.info(f"Loading data from: {path}")
    df = pd.read_csv(path)
    logger.info(f"  Rows: {len(df):,}  |  Columns: {df.shape[1]}")
    return df


def describe_dataset(df: pd.DataFrame) -> None:
    """
    Print a full EDA summary of the raw dataset.

    This is intentionally verbose — useful when first exploring the data
    or presenting findings to a professor / stakeholder.

    IMBALANCE DISCUSSION:
      Credit card fraud datasets are severely imbalanced. Typically only
      0.1%–2% of transactions are fraudulent. This has critical consequences:

      1. A naive model that always predicts "safe" achieves 99%+ accuracy —
         but catches zero fraud. This is why accuracy is a misleading metric.

      2. Standard training without correction will cause the model to ignore
         the minority class (fraud) entirely, since misclassifying a fraud
         costs the same as misclassifying a legitimate transaction during
         gradient descent.

      3. Solutions: class_weight='balanced' (re-weights loss function) or
         SMOTE (synthetic minority oversampling). We use class_weight here
         to avoid generating synthetic data, which can introduce artifacts.
    """
    print("\n" + "═" * 60)
    print("  DATASET OVERVIEW")
    print("═" * 60)

    print(f"\n📐 Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")

    print("\n📋 Column Types:")
    print(df.dtypes.to_string())

    print("\n❓ Missing Values:")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("  ✅ No missing values detected.")
    else:
        print(missing[missing > 0].to_string())

    print("\n⚖️  Class Distribution (Target: is_fraud):")
    counts = df[TARGET].value_counts()
    fraud_pct = df[TARGET].mean() * 100
    print(f"  Legitimate : {counts.get(0, 0):,}  ({100 - fraud_pct:.2f}%)")
    print(f"  Fraud      : {counts.get(1, 0):,}  ({fraud_pct:.2f}%)")
    imbalance_ratio = counts.get(0, 1) / counts.get(1, 1)
    print(f"  Imbalance Ratio: {imbalance_ratio:.1f}:1  → class_weight='balanced' required")

    print("\n📊 Feature Statistics:")
    print(df.describe().round(3).to_string())

    print("\n🔍 Feature Importance Context:")
    feature_notes = {
        "amount":             "Transaction amount. Larger amounts are higher-risk targets.",
        "transaction_hour":   "Hour of day. Fraud spikes at night (23:00–05:00).",
        "foreign_transaction":"Binary. Foreign transactions have elevated fraud risk.",
        "location_mismatch":  "Binary. Cardholder transacting far from home = red flag.",
        "device_trust_score": "0–1 score. Low scores indicate unfamiliar or suspicious devices.",
        "velocity_last_24h":  "Transaction count in 24h. Sudden bursts signal card testing.",
        "cardholder_age":     "Age proxy for behavioral baseline. Outliers may signal identity theft.",
    }
    for feat, note in feature_notes.items():
        print(f"  {feat:<25} → {note}")
    print("═" * 60)