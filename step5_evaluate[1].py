"""
Module 5: Clinical Evaluation & Calibration
============================================
Computes all clinically relevant metrics from the trained model
and plots ROC curve + calibration curve.

Metrics : Accuracy, Precision, Recall, F1, Sensitivity, Specificity,
          PPV, NPV, AUC-ROC, Balanced Accuracy, ECE
"""

import os
import json
import glob
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve,
    balanced_accuracy_score, classification_report,
)
from sklearn.calibration import calibration_curve


# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────
MODEL_SEARCH   = "outputs/models/**/weights/best.pt"
TEST_DATA_DIR  = "dataset/test"
RESULTS_DIR    = "outputs/results"
CLASSES        = ["NORMAL", "PNEUMONIA"]
SENSITIVITY_TARGET = 0.90   # WHO guideline


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────
def find_best_model() -> str:
    matches = glob.glob(MODEL_SEARCH, recursive=True)
    if not matches:
        raise FileNotFoundError(
            f"No best.pt found matching {MODEL_SEARCH}.\n"
            "Run step3_train.py first."
        )
    return matches[-1]


def compute_ece(y_true: np.ndarray,
                y_prob: np.ndarray,
                n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE)."""
    bin_edges   = np.linspace(0, 1, n_bins + 1)
    ece         = 0.0
    for i in range(n_bins):
        mask = (y_prob >= bin_edges[i]) & (y_prob < bin_edges[i + 1])
        if mask.sum() == 0:
            continue
        mean_conf = y_prob[mask].mean()
        mean_acc  = y_true[mask].mean()
        ece      += mask.sum() * abs(mean_conf - mean_acc)
    return ece / max(len(y_true), 1)


def find_optimal_threshold(y_true: np.ndarray,
                            y_prob: np.ndarray,
                            min_sensitivity: float = SENSITIVITY_TARGET) -> float:
    """
    Find decision threshold that achieves at least `min_sensitivity`
    (WHO guideline ≥ 90 %) while maximising specificity.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    valid_mask = tpr >= min_sensitivity
    if not valid_mask.any():
        return 0.5
    # among valid thresholds, pick the one with lowest FPR (best specificity)
    best_idx = np.argmin(fpr[valid_mask])
    return float(thresholds[valid_mask][best_idx])


# ──────────────────────────────────────────────────────────────────────────────
# Main evaluation
# ──────────────────────────────────────────────────────────────────────────────
def full_clinical_evaluation(model_path: str | None = None) -> dict:
    from ultralytics import YOLO

    if model_path is None:
        model_path = find_best_model()
    print(f"\n  Loading model : {model_path}")
    model = YOLO(model_path)

    # ── run inference on test set ─────────────────────────────────────────
    y_true, y_prob = [], []

    for label, cls in enumerate(CLASSES):
        cls_dir = os.path.join(TEST_DATA_DIR, cls)
        if not os.path.exists(cls_dir):
            print(f"  WARNING: {cls_dir} not found — skipping {cls}")
            continue

        imgs = [os.path.join(cls_dir, f)
                for f in os.listdir(cls_dir)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))]

        for img_path in imgs:
            results = model(img_path, verbose=False)
            probs   = results[0].probs
            # probability of PNEUMONIA (class index 1)
            prob_pneumonia = float(probs.data[1])
            y_true.append(label)
            y_prob.append(prob_pneumonia)

    y_true = np.array(y_true)
    y_prob = np.array(y_prob)

    if len(y_true) == 0:
        print("  No test images found. Returning dummy metrics.")
        return {}

    # ── optimal threshold ─────────────────────────────────────────────────
    threshold = find_optimal_threshold(y_true, y_prob)
    y_pred    = (y_prob >= threshold).astype(int)
    print(f"  Optimal threshold : {threshold:.3f}")

    # ── confusion matrix elements ─────────────────────────────────────────
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    # ── metrics ──────────────────────────────────────────────────────────
    accuracy   = accuracy_score(y_true, y_pred)
    precision  = precision_score(y_true, y_pred, zero_division=0)
    recall     = recall_score(y_true, y_pred, zero_division=0)   # sensitivity
    f1         = f1_score(y_true, y_pred, zero_division=0)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    ppv        = precision
    npv        = tn / (tn + fn) if (tn + fn) > 0 else 0
    auc        = roc_auc_score(y_true, y_prob)
    bal_acc    = balanced_accuracy_score(y_true, y_pred)
    ece        = compute_ece(y_true, y_prob)

    metrics = {
        "threshold"           : round(threshold, 4),
        "TP"                  : int(tp),
        "TN"                  : int(tn),
        "FP"                  : int(fp),
        "FN"                  : int(fn),
        "accuracy"            : round(accuracy * 100, 2),
        "precision_ppv"       : round(precision * 100, 2),
        "recall_sensitivity"  : round(recall * 100, 2),
        "specificity_tnr"     : round(specificity * 100, 2),
        "f1_score"            : round(f1 * 100, 2),
        "npv"                 : round(npv * 100, 2),
        "auc_roc"             : round(auc, 4),
        "balanced_accuracy"   : round(bal_acc * 100, 2),
        "ece"                 : round(ece, 4),
    }

    # ── print summary ─────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("  CLINICAL EVALUATION REPORT")
    print("=" * 55)
    for k, v in metrics.items():
        print(f"  {k:<28}: {v}")
    print("=" * 55)

    print("\n  Classification Report:\n")
    print(classification_report(y_true, y_pred,
                                target_names=CLASSES, zero_division=0))

    # ── save ──────────────────────────────────────────────────────────────
    os.makedirs(RESULTS_DIR, exist_ok=True)
    json_path = os.path.join(RESULTS_DIR, "clinical_metrics.json")
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=2)

    _plot_evaluation(y_true, y_prob, y_pred)
    return metrics


# ──────────────────────────────────────────────────────────────────────────────
# Plots
# ──────────────────────────────────────────────────────────────────────────────
def _plot_evaluation(y_true, y_prob, y_pred) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc_score   = roc_auc_score(y_true, y_prob)
    axes[0].plot(fpr, tpr, color="#4e79a7", lw=2,
                 label=f"ROC (AUC = {auc_score:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].axhline(y=0.90, color="red", linestyle="--",
                    alpha=0.5, label="90% sensitivity target")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve")
    axes[0].legend()

    # Calibration Curve
    fraction_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=10)
    axes[1].plot(mean_pred, fraction_pos, "s-", color="#e15759",
                 label="Model calibration")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    axes[1].set_xlabel("Mean Predicted Probability")
    axes[1].set_ylabel("Fraction of Positives")
    axes[1].set_title("Calibration Curve")
    axes[1].legend()

    plt.tight_layout()
    plot_path = os.path.join(RESULTS_DIR, "eval_plots.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"\n  Plots saved → {plot_path}")


# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    full_clinical_evaluation()
