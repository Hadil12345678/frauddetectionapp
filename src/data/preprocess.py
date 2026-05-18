import pandas as pd
import logging

logger = logging.getLogger(__name__)

# ───────────────────────────────────────────────
# 🔥 FEATURE ENGINEERING
# ───────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # High amount risk
    df["high_risk_amount"] = (df["amount"] > 500).astype(int)

    # Night transaction
    df["night_transaction"] = df["transaction_hour"].apply(
        lambda h: 1 if (h >= 23 or h <= 5) else 0
    )

    # Velocity
    df["suspicious_velocity"] = (df["velocity_last_24h"] > 3).astype(int)

    # Global risk score
    df["risk_score"] = (
        df["high_risk_amount"]
        + df["night_transaction"]
        + df["suspicious_velocity"]
        + df["foreign_transaction"]
        + df["location_mismatch"]
    )

    return df


# ───────────────────────────────────────────────
# 🔥 TRAINING PREPROCESSING
# ───────────────────────────────────────────────

def preprocess_training(df: pd.DataFrame):
    """
    Used ONLY in train.py
    """

    df = df.copy()

    # Remove useless column
    if "transaction_id" in df.columns:
        df = df.drop("transaction_id", axis=1)

    # Feature engineering
    df = engineer_features(df)

    # Encode categorical
    if "merchant_category" in df.columns:
        df = pd.get_dummies(df, columns=["merchant_category"], drop_first=True)

    return df


# ───────────────────────────────────────────────
# 🔥 INFERENCE PREPROCESSING (API)
# ───────────────────────────────────────────────

def preprocess_inference(data: dict, columns: list):
    """
    Used in predict.py
    Ensures exact same structure as training
    """

    df = pd.DataFrame([data])

    # Remove ID if present
    if "transaction_id" in df.columns:
        df = df.drop("transaction_id", axis=1)

    # Feature engineering
    df = engineer_features(df)

    # Encode categorical
    df = pd.get_dummies(df)

    # 🔥 CRITICAL: align with training columns
    df = df.reindex(columns=columns, fill_value=0)

    return df