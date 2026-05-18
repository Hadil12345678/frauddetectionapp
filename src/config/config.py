"""
config.py — Central configuration for the Fraud Detection System.

All paths, feature names, and hyperparameters are defined here so that
changing a value in one place propagates across the entire codebase.
This is a core principle of production ML systems: no hardcoded magic values.
"""

from pathlib import Path

# ─── Project Root ──────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# ─── Paths ─────────────────────────────────────────────────────────────────────
DATA_PATH  = BASE_DIR / "data" / "raw" / "creditcard.csv"
MODELS_DIR = BASE_DIR / "models"

# ─── Feature Groups ────────────────────────────────────────────────────────────
# Numerical features that will be StandardScaled
NUMERICAL_FEATURES = [
    "amount",             # Transaction amount in USD
    "transaction_hour",   # Hour of day (0–23)
    "device_trust_score", # Continuous score 0.0–1.0
    "velocity_last_24h",  # Count of transactions in the last 24 hours
    "cardholder_age",     # Age of the cardholder
]

# Binary (0/1) features — already in the correct scale, no scaling needed
BINARY_FEATURES = [
    "foreign_transaction",  # 1 if transaction is in a foreign country
    "location_mismatch",    # 1 if transaction location ≠ cardholder's home location
]

# Engineered features created during preprocessing
ENGINEERED_FEATURES = [
    "high_risk_amount",    # 1 if amount > $500
    "night_transaction",   # 1 if transaction is between 11 PM – 5 AM
    "suspicious_velocity", # 1 if velocity_last_24h > 3
    "risk_score",          # Composite 0–5 risk indicator
]

# Full feature set fed into the model
ALL_FEATURES = NUMERICAL_FEATURES + BINARY_FEATURES + ENGINEERED_FEATURES

# ─── Target ────────────────────────────────────────────────────────────────────
TARGET = "is_fraud"

# ─── Split & Reproducibility ───────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE    = 0.20   # 80% train / 20% test