"""
Module 3: Model Training with K-Fold Cross Validation
======================================================
Trains YOLOv8n-cls using 5-Fold Stratified Cross Validation.

Input  : Preprocessed dataset (dataset_preprocessed/)
Output : Trained model weights + kfold_results.json
"""

import os
import json
import shutil
import numpy as np
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from ultralytics import YOLO


# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────
DATA_DIR       = "dataset_preprocessed"
OUTPUT_DIR     = "outputs/models"
MODEL_NAME     = "pneumonia_model"
BASE_MODEL     = "yolov8n-cls.pt"    # pre-trained ImageNet weights

EPOCHS         = 10
IMG_SIZE       = 224
BATCH_SIZE     = 32
N_FOLDS        = 5
CLASSES        = ["NORMAL", "PNEUMONIA"]


# ──────────────────────────────────────────────────────────────────────────────
# Helper — build a YOLO-compatible dataset split folder
# ──────────────────────────────────────────────────────────────────────────────
def _build_fold_dataset(
    all_images: list[str],
    all_labels: list[int],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    fold_dir: str,
) -> None:
    """Copy images into train/ and val/ sub-folders for one fold."""
    for split, indices in [("train", train_idx), ("val", val_idx)]:
        for cls in CLASSES:
            os.makedirs(os.path.join(fold_dir, split, cls), exist_ok=True)

    for idx in train_idx:
        src  = all_images[idx]
        cls  = CLASSES[all_labels[idx]]
        dst  = os.path.join(fold_dir, "train", cls, os.path.basename(src))
        shutil.copy2(src, dst)

    for idx in val_idx:
        src  = all_images[idx]
        cls  = CLASSES[all_labels[idx]]
        dst  = os.path.join(fold_dir, "val", cls, os.path.basename(src))
        shutil.copy2(src, dst)


# ──────────────────────────────────────────────────────────────────────────────
# Main training function
# ──────────────────────────────────────────────────────────────────────────────
def run_kfold_training() -> dict:
    """
    Run 5-Fold Cross Validation training and return results dict.
    Returns:
        dict with per-fold accuracy and mean ± std.
    """
    # ── collect all image paths & labels ──────────────────────────────────────
    all_images, all_labels = [], []
    for label, cls in enumerate(CLASSES):
        cls_dir = os.path.join(DATA_DIR, cls)
        if not os.path.exists(cls_dir):
            print(f"WARNING: {cls_dir} not found, skipping.")
            continue
        for fname in os.listdir(cls_dir):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                all_images.append(os.path.join(cls_dir, fname))
                all_labels.append(label)

    all_images = np.array(all_images)
    all_labels = np.array(all_labels)
    print(f"  Total images : {len(all_images)}")
    print(f"  Classes      : {dict(zip(CLASSES, np.bincount(all_labels)))}")

    # ── stratified K-Fold ────────────────────────────────────────────────────
    skf     = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    results = {"folds": [], "mean_accuracy": 0.0, "std_accuracy": 0.0}
    fold_accuracies = []

    for fold, (train_idx, val_idx) in enumerate(
        skf.split(all_images, all_labels), start=1
    ):
        print(f"\n{'='*55}")
        print(f"  FOLD {fold}/{N_FOLDS}  — train:{len(train_idx)}  val:{len(val_idx)}")
        print("=" * 55)

        fold_dir  = f"outputs/fold_{fold}_data"
        save_name = f"{MODEL_NAME}_fold{fold}"

        # build dataset for this fold
        _build_fold_dataset(all_images, all_labels,
                            train_idx, val_idx, fold_dir)

        # train
        model   = YOLO(BASE_MODEL)
        metrics = model.train(
            data    = fold_dir,
            epochs  = EPOCHS,
            imgsz   = IMG_SIZE,
            batch   = BATCH_SIZE,
            project = OUTPUT_DIR,
            name    = save_name,
            verbose = False,
        )

        top1_acc = float(metrics.results_dict.get("metrics/accuracy_top1", 0))
        fold_accuracies.append(top1_acc)
        results["folds"].append({"fold": fold, "top1_accuracy": top1_acc})
        print(f"  Fold {fold} Top-1 Accuracy : {top1_acc:.4f}")

        # clean up fold data to save disk space
        shutil.rmtree(fold_dir, ignore_errors=True)

    results["mean_accuracy"] = float(np.mean(fold_accuracies))
    results["std_accuracy"]  = float(np.std(fold_accuracies))

    print(f"\n{'='*55}")
    print(f"  K-Fold Complete")
    print(f"  Mean Accuracy : {results['mean_accuracy']:.4f}")
    print(f"  Std  Accuracy : {results['std_accuracy']:.4f}")
    print("=" * 55)

    # save results
    out_path = os.path.join(OUTPUT_DIR, "kfold_results.json")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved → {out_path}")

    return results


def train_final_model() -> str:
    """
    Train the final model on the full preprocessed dataset (no CV).
    Returns path to best.pt weights.
    """
    print("\n  Training final model on full dataset...")
    model   = YOLO(BASE_MODEL)
    model.train(
        data    = "dataset",
        epochs  = EPOCHS,
        imgsz   = IMG_SIZE,
        batch   = BATCH_SIZE,
        project = "outputs/models",
        name    = MODEL_NAME,
    )
    best_pt = f"outputs/models/{MODEL_NAME}/weights/best.pt"
    print(f"  Final model saved → {best_pt}")
    return best_pt


# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run_kfold_training()
    train_final_model()
