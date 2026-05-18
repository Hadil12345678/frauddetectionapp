import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import logging

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ─── PATH SETUP ────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.config import RANDOM_STATE, MODELS_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─── THRESHOLD OPTIMIZATION ────────────────────────────────────────────────────

def find_optimal_threshold(model, X_val, y_val):
    proba = model.predict_proba(X_val)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_val, proba)

    f1_scores = np.where(
        (precisions[:-1] + recalls[:-1]) == 0,
        0.0,
        2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1]),
    )

    best_idx = int(np.argmax(f1_scores))
    best_threshold = float(thresholds[best_idx])

    logger.info(
        "Optimal threshold: %.4f | Precision=%.4f | Recall=%.4f",
        best_threshold,
        precisions[best_idx],
        recalls[best_idx],
    )

    return best_threshold

# ─── MODELS ───────────────────────────────────────────────────────────────────

def train_logistic_regression(X_train, y_train):
    logger.info("Training Logistic Regression...")
    model = LogisticRegression(
        class_weight="balanced",
        C=0.1,
        max_iter=1000,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train):
    logger.info("Training Random Forest...")
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=10,
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    return model

# ─── SAVE ─────────────────────────────────────────────────────────────────────

def save_artifacts(model, scaler, threshold):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODELS_DIR / "model.pkl")
    joblib.dump(scaler, MODELS_DIR / "scaler.pkl")
    # Compatibility with backend loader filename
    joblib.dump(scaler, MODELS_DIR / "scaler_ml.pkl")
    joblib.dump(threshold, MODELS_DIR / "threshold.pkl")
    joblib.dump(X.columns.tolist(), MODELS_DIR / "columns.pkl")
    # Compatibility with backend loader filename
    joblib.dump(X.columns.tolist(), MODELS_DIR / "features.pkl")

    logger.info("Models saved in %s", MODELS_DIR)

# ─── MAIN PIPELINE ─────────────────────────────────────────────────────────────

if __name__ == "__main__":

    logger.info("Starting training...")

    # ✅ LOAD DATA
    DATA_PATH = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    logger.info(f"Dataset shape: {df.shape}")

    # ✅ DROP USELESS COLUMN
    if "transaction_id" in df.columns:
        df = df.drop("transaction_id", axis=1)

    # ✅ HANDLE CATEGORICAL
    if "merchant_category" in df.columns:
        df = pd.get_dummies(df, columns=["merchant_category"], drop_first=True)

    # ✅ TARGET
    TARGET = "is_fraud"

    if TARGET not in df.columns:
        raise ValueError(f"Target '{TARGET}' not found")

    X = df.drop(TARGET, axis=1)
    y = df[TARGET]

    # ✅ SPLIT
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    logger.info(f"Train size: {len(X_train)} | Val size: {len(X_val)}")

    # ✅ SCALE
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # ✅ TRAIN
    train_logistic_regression(X_train_scaled, y_train)
    rf_model = train_random_forest(X_train_scaled, y_train)

    # ✅ THRESHOLD
    threshold = find_optimal_threshold(rf_model, X_val_scaled, y_val)
    joblib.dump(X.columns.tolist(), MODELS_DIR / "columns.pkl")
    # ✅ SAVE
    save_artifacts(rf_model, scaler, threshold)

    logger.info("Training completed successfully!")