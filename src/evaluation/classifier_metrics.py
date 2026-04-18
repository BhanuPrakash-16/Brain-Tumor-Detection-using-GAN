"""
Classifier evaluation metrics:
  - Accuracy, Precision, Recall, F1-score
  - Confusion matrix (visualisation)
  - Baseline vs Augmented comparison
"""
import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)

from src.utils.config import CLASS_NAMES, NUM_CLASSES, OUTPUTS_DIR
from src.utils.helpers import plot_confusion_matrix, plot_accuracy_comparison


def evaluate_classifier(model, X_val: np.ndarray, y_val: np.ndarray,
                        model_name: str = "classifier") -> dict:
    """
    Evaluate a classifier on validation data.

    Args:
        model: trained Keras classifier
        X_val: validation images, shape (N, H, W, 1), normalised [0,1]
        y_val: validation labels, integer class indices
        model_name: identifier for saving outputs

    Returns:
        dict with accuracy, per-class metrics, confusion matrix
    """
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    # ── Predictions ──
    y_pred_probs = model.predict(X_val, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # ── Accuracy ──
    accuracy = accuracy_score(y_val, y_pred) * 100.0
    print(f"\n[INFO] {model_name} Accuracy: {accuracy:.2f}%")

    # ── Classification report ──
    report = classification_report(
        y_val, y_pred, target_names=CLASS_NAMES, output_dict=True
    )
    report_str = classification_report(
        y_val, y_pred, target_names=CLASS_NAMES
    )
    print(f"\n{report_str}")

    # Save report
    report_path = os.path.join(OUTPUTS_DIR, f"{model_name}_report.txt")
    with open(report_path, "w") as f:
        f.write(f"Model: {model_name}\n")
        f.write(f"Accuracy: {accuracy:.2f}%\n\n")
        f.write(report_str)
    print(f"[INFO] Report saved → {report_path}")

    # ── Confusion matrix ──
    cm = confusion_matrix(y_val, y_pred)
    cm_path = os.path.join(OUTPUTS_DIR, f"{model_name}_confusion_matrix.png")
    plot_confusion_matrix(
        cm, CLASS_NAMES, cm_path,
        title=f"Confusion Matrix — {model_name}"
    )

    return {
        "accuracy": accuracy,
        "report": report,
        "confusion_matrix": cm,
        "y_pred": y_pred,
        "y_pred_probs": y_pred_probs,
    }


def compare_models(baseline_results: dict, augmented_results: dict):
    """
    Print and visualise comparison between baseline and augmented models.
    """
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    b_acc = baseline_results["accuracy"]
    a_acc = augmented_results["accuracy"]
    improvement = a_acc - b_acc

    print("\n" + "=" * 60)
    print("  MODEL COMPARISON")
    print("=" * 60)
    print(f"  Baseline Accuracy:  {b_acc:.2f}%")
    print(f"  Augmented Accuracy: {a_acc:.2f}%")
    print(f"  Improvement:        {improvement:+.2f}%")
    print("=" * 60)

    # ── Bar chart ──
    plot_accuracy_comparison(
        b_acc, a_acc,
        save_path=os.path.join(OUTPUTS_DIR, "accuracy_comparison.png")
    )

    # ── Per-class comparison ──
    print("\n  Per-class F1 comparison:")
    print(f"  {'Class':<15} {'Baseline':>10} {'Augmented':>10} {'Diff':>10}")
    print(f"  {'-'*45}")

    for cls_name in CLASS_NAMES:
        b_f1 = baseline_results["report"].get(cls_name, {}).get("f1-score", 0) * 100
        a_f1 = augmented_results["report"].get(cls_name, {}).get("f1-score", 0) * 100
        diff = a_f1 - b_f1
        print(f"  {cls_name:<15} {b_f1:>9.2f}% {a_f1:>9.2f}% {diff:>+9.2f}%")

    # ── Save comparison to file ──
    comp_path = os.path.join(OUTPUTS_DIR, "model_comparison.txt")
    with open(comp_path, "w") as f:
        f.write("MODEL COMPARISON\n")
        f.write(f"Baseline Accuracy:  {b_acc:.2f}%\n")
        f.write(f"Augmented Accuracy: {a_acc:.2f}%\n")
        f.write(f"Improvement:        {improvement:+.2f}%\n\n")
        f.write("Per-class F1:\n")
        for cls_name in CLASS_NAMES:
            b_f1 = baseline_results["report"].get(cls_name, {}).get("f1-score", 0) * 100
            a_f1 = augmented_results["report"].get(cls_name, {}).get("f1-score", 0) * 100
            f.write(f"  {cls_name}: {b_f1:.2f}% → {a_f1:.2f}%\n")

    print(f"\n[INFO] Comparison saved → {comp_path}")
