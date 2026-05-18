"""
evaluate.py — Model evaluation with full metrics reporting.

PROFESSOR NOTE — Why These Metrics?
  In fraud detection, the choice of evaluation metric is as important as the
  model itself. Here is why standard accuracy fails and what we use instead:

  ┌─────────────────┬──────────────────────────────────────────────────────────┐
  │ Metric          │ What it measures                                         │
  ├─────────────────┼──────────────────────────────────────────────────────────┤
  │ Accuracy        │ (TP+TN)/(Total)  — MISLEADING with imbalanced data.      │
  │                 │   Predicting "safe" always = 99% accuracy, 0% fraud caught│
  │                 │                                                           │
  │ Recall          │ TP / (TP + FN)  — "Of all real frauds, what % caught?"   │
  │ (Sensitivity)   │   THE MOST IMPORTANT metric. Missing fraud = real loss.  │
  │                 │                                                           │
  │ Precision       │ TP / (TP + FP)  — "Of all flagged txns, what % real?"   │
  │                 │   Too many false alarms → customer friction, costs        │
  │                 │                                                           │
  │ F1-Score        │ 2*P*R/(P+R)  — Harmonic mean of Precision and Recall     │
  │                 │   Best single metric for imbalanced classification.       │
  │                 │                                                           │
  │ ROC-AUC         │ Area under the ROC curve. Measures ranking ability.      │
  │                 │   1.0 = perfect, 0.5 = random guessing.                  │
  │                 │                                                           │
  │ PR-AUC          │ Area under Precision-Recall curve.                        │
  │                 │   More informative than ROC-AUC for imbalanced data.     │
  └─────────────────┴──────────────────────────────────────────────────────────┘
"""

import numpy as np
import pandas as pd
import logging
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_recall_curve,
    auc,
)

logger = logging.getLogger(__name__)


def evaluate_model(
    model,
    X_test: "pd.DataFrame",
    y_test: "pd.Series",
    threshold: float = 0.5,
    model_name: str = "Model",
) -> dict:
    """
    Full evaluation of a trained fraud detection model.

    Args:
        model:      Trained sklearn classifier with predict_proba().
        X_test:     Preprocessed test features.
        y_test:     True labels for test set.
        threshold:  Decision threshold (use optimized value, not default 0.5).
        model_name: Display name for the report header.

    Returns:
        dict with all key metrics (for programmatic comparison).
    """
    print(f"\n{'═' * 62}")
    print(f"  📋 EVALUATION REPORT: {model_name}")
    print(f"{'═' * 62}")

    # ── Predictions ───────────────────────────────────────────────
    # ALWAYS use predict_proba, then apply threshold manually.
    # Never use model.predict() for imbalanced fraud detection —
    # it uses the hardcoded 0.5 threshold internally.
    proba  = model.predict_proba(X_test)[:, 1]
    y_pred = (proba >= threshold).astype(int)

    # ── Classification Report ─────────────────────────────────────
    print(f"\n📊 Classification Report  (threshold = {threshold:.4f})")
    print(classification_report(
        y_test, y_pred,
        target_names=["Legitimate (0)", "Fraud (1)"],
        digits=4,
    ))

    # ── Confusion Matrix ──────────────────────────────────────────
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    print("🔢 Confusion Matrix:")
    print(f"  ┌──────────────────────────┬──────────────────────────┐")
    print(f"  │                          │     Predicted            │")
    print(f"  │   Actual                 │  Safe         Fraud      │")
    print(f"  ├──────────────────────────┼──────────────────────────┤")
    print(f"  │  Safe  (0)               │  TN={tn:<7}    FP={fp:<7}   │")
    print(f"  │  Fraud (1)               │  FN={fn:<7}    TP={tp:<7}   │")
    print(f"  └──────────────────────────┴──────────────────────────┘")

    print(f"\n  ✅ True Negatives  (Correctly blocked safe):  {tn:>6,}")
    print(f"  ⚠️  False Positives (Incorrectly flagged safe): {fp:>6,}  ← false alarm")
    print(f"  🚨 False Negatives (Missed fraud):             {fn:>6,}  ← CRITICAL COST")
    print(f"  ✅ True Positives  (Correctly caught fraud):   {tp:>6,}")

    # ── Key Metrics ───────────────────────────────────────────────
    recall     = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1         = (2 * precision * recall / (precision + recall)
                  if (precision + recall) > 0 else 0.0)
    roc_auc    = roc_auc_score(y_test, proba)

    precisions_curve, recalls_curve, _ = precision_recall_curve(y_test, proba)
    pr_auc = auc(recalls_curve, precisions_curve)

    print(f"\n📈 Summary Metrics:")
    print(f"  {'Metric':<30} {'Value':>10}")
    print(f"  {'─' * 42}")
    print(f"  {'Recall  (Fraud Caught Rate)':<30} {recall:>10.4f}  ← maximize this")
    print(f"  {'Precision':<30} {precision:>10.4f}")
    print(f"  {'F1-Score':<30} {f1:>10.4f}")
    print(f"  {'ROC-AUC':<30} {roc_auc:>10.4f}")
    print(f"  {'PR-AUC (imbalance-robust)':<30} {pr_auc:>10.4f}")

    # ── Business Impact ───────────────────────────────────────────
    total_fraud = tp + fn
    print(f"\n💼 Business Impact:")
    print(f"  Of {total_fraud} total frauds in the test set:")
    print(f"  ✅ Caught:  {tp} ({recall*100:.1f}%)")
    print(f"  ❌ Missed:  {fn} ({(fn/total_fraud)*100:.1f}%)")

    return {
        "recall":    round(recall,    4),
        "precision": round(precision, 4),
        "f1":        round(f1,        4),
        "roc_auc":   round(roc_auc,   4),
        "pr_auc":    round(pr_auc,    4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def compare_models(results: dict) -> None:
    """
    Side-by-side comparison of multiple evaluated models.

    Args:
        results: dict mapping model_name → metrics dict from evaluate_model().
    """
    print(f"\n{'═' * 62}")
    print("  🏆 MODEL COMPARISON")
    print(f"{'═' * 62}")

    df = pd.DataFrame(results).T
    display_cols = ["recall", "precision", "f1", "roc_auc", "pr_auc"]
    print(df[display_cols].round(4).to_string())

    best_f1    = df["f1"].idxmax()
    best_recall = df["recall"].idxmax()
    print(f"\n  Best F1-Score  : {best_f1}")
    print(f"  Best Recall    : {best_recall}")
    print(f"\n  ⭐ Recommended for production: {best_f1}")
    print(f"     (Highest F1 balances catching fraud without too many false alarms)")