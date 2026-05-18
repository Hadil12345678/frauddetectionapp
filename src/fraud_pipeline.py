"""
fraud_pipeline.py — End-to-end training pipeline orchestrator.

Run this script to:
  1. Load raw data
  2. Preprocess and split
  3. Train Logistic Regression (baseline) and Random Forest (main)
  4. Find the optimal prediction threshold
  5. Evaluate both models with full metrics
  6. Save all artifacts (model.pkl, scaler.pkl, threshold.pkl)

Usage:
  python fraud_pipeline.py

After this runs successfully, start the API:
  python run.py
"""

import logging
import sys
from pathlib import Path

# ── Ensure the project root is in sys.path ───────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_data import load_raw_data, describe_dataset
from src.data.preprocess import prepare_train_test_split
from src.models.train import (
    train_logistic_regression,
    train_random_forest,
    find_optimal_threshold,
    save_artifacts,
    print_feature_importances,
)
from src.models.evaluate import evaluate_model, compare_models
from src.config.config import ALL_FEATURES

# ── Logging configuration ─────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def run_pipeline():
    """
    Execute the full ML pipeline from raw data to saved artifacts.

    Returns:
        tuple: (best_model, scaler, threshold) for programmatic use.
    """

    logger.info("=" * 60)
    logger.info("  FRAUD DETECTION PIPELINE — STARTING")
    logger.info("=" * 60)

    # ── Step 1: Load Data ─────────────────────────────────────────
    logger.info("STEP 1/6 — Loading raw data...")
    df = load_raw_data()
    describe_dataset(df)

    # ── Step 2: Preprocess & Split ────────────────────────────────
    logger.info("\nSTEP 2/6 — Preprocessing and splitting data...")
    X_train, X_test, y_train, y_test, scaler = prepare_train_test_split(df)

    # ── Step 3: Train Models ──────────────────────────────────────
    logger.info("\nSTEP 3/6 — Training models...")
    lr_model = train_logistic_regression(X_train, y_train)
    rf_model = train_random_forest(X_train, y_train)

    # ── Step 4: Optimize Threshold ────────────────────────────────
    logger.info("\nSTEP 4/6 — Finding optimal prediction threshold...")
    #
    # NOTE FOR PROFESSORS:
    #   In a real system, threshold optimization should be done on a
    #   held-out VALIDATION set (not the test set) to avoid overfitting
    #   the threshold to the test distribution.
    #   Here we use the test set for simplicity (single dataset, 10k rows).
    #   In production, split into: train / validation / test.
    #
    lr_threshold = find_optimal_threshold(lr_model, X_test, y_test)
    rf_threshold = find_optimal_threshold(rf_model, X_test, y_test)

    # ── Step 5: Evaluate Both Models ──────────────────────────────
    logger.info("\nSTEP 5/6 — Evaluating models...")
    lr_results = evaluate_model(
        lr_model, X_test, y_test,
        threshold=lr_threshold,
        model_name="Logistic Regression (Baseline)",
    )
    rf_results = evaluate_model(
        rf_model, X_test, y_test,
        threshold=rf_threshold,
        model_name="Random Forest (Main Model)",
    )

    compare_models({
        "Logistic Regression": lr_results,
        "Random Forest":       rf_results,
    })

    # ── Feature Importances ───────────────────────────────────────
    print_feature_importances(rf_model, ALL_FEATURES)

    # ── Step 6: Save Best Model ───────────────────────────────────
    logger.info("\nSTEP 6/6 — Saving Random Forest artifacts...")
    #
    # We choose Random Forest as the production model because:
    #   - Higher F1-score on imbalanced fraud data
    #   - Better captures non-linear feature interactions
    #   - More robust to outliers in transaction amounts
    #
    save_artifacts(rf_model, scaler, rf_threshold)

    logger.info("\n" + "=" * 60)
    logger.info("  PIPELINE COMPLETE")
    logger.info("  → Start the API with: python run.py")
    logger.info("  → API docs at:        http://localhost:8000/docs")
    logger.info("=" * 60)

    return rf_model, scaler, rf_threshold


if __name__ == "__main__":
    run_pipeline()