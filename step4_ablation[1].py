"""
Module 4: Ablation Study
========================
Proves each preprocessing component adds independent value by training
four configurations and comparing Top-1 accuracy.

Configs:
  1. Baseline  — raw images only
  2. CLAHE     — contrast enhancement only
  3. CLAHE+ROI — contrast + region-of-interest
  4. Full      — CLAHE + ROI + lung segmentation  (full pipeline)

Input  : Raw dataset  (dataset/)
Output : ablation_results.json + ablation_chart.png
"""

import os
import json
import shutil
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO
from step2_preprocess import apply_clahe, extract_roi, segment_lungs
import cv2


# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────
RAW_DATA_DIR   = "dataset"
ABLATION_DIR   = "outputs/ablation_data"
RESULTS_DIR    = "outputs/ablation"
BASE_MODEL     = "yolov8n-cls.pt"   # nano — faster for comparison
EPOCHS         = 5
IMG_SIZE       = 224
BATCH_SIZE     = 32
CLASSES        = ["NORMAL", "PNEUMONIA"]

CONFIGS = {
    "baseline":      {"clahe": False, "roi": False, "segment": False},
    "clahe":         {"clahe": True,  "roi": False, "segment": False},
    "clahe_roi":     {"clahe": True,  "roi": True,  "segment": False},
    "full_pipeline": {"clahe": True,  "roi": True,  "segment": True},
}


# ──────────────────────────────────────────────────────────────────────────────
# Apply preprocessing according to config flags
# ──────────────────────────────────────────────────────────────────────────────
def preprocess_image(img: np.ndarray, cfg: dict) -> np.ndarray:
    if cfg["clahe"]:
        img = apply_clahe(img)
    if cfg["roi"]:
        img = extract_roi(img)
    if cfg["segment"]:
        img = segment_lungs(img)
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE))


def prepare_config_dataset(config_name: str, cfg: dict) -> str:
    """Build a temporary YOLO dataset for one configuration."""
    dest_root = os.path.join(ABLATION_DIR, config_name)
    if os.path.exists(dest_root):
        shutil.rmtree(dest_root)

    for split in ["train", "val"]:
        for cls in CLASSES:
            src_dir = os.path.join(RAW_DATA_DIR, split, cls)
            dst_dir = os.path.join(dest_root, split, cls)
            os.makedirs(dst_dir, exist_ok=True)

            if not os.path.exists(src_dir):
                continue

            for fname in os.listdir(src_dir):
                if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                img = cv2.imread(os.path.join(src_dir, fname))
                if img is None:
                    continue
                img = preprocess_image(img, cfg)
                cv2.imwrite(os.path.join(dst_dir, fname), img)

    return dest_root


# ──────────────────────────────────────────────────────────────────────────────
# Run all four configurations
# ──────────────────────────────────────────────────────────────────────────────
def run_ablation() -> dict:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    results = {}

    for config_name, cfg in CONFIGS.items():
        print(f"\n{'='*55}")
        print(f"  Config : {config_name.upper()}")
        print(f"  Flags  : {cfg}")
        print("=" * 55)

        dataset_path = prepare_config_dataset(config_name, cfg)

        model   = YOLO(BASE_MODEL)
        metrics = model.train(
            data    = dataset_path,
            epochs  = EPOCHS,
            imgsz   = IMG_SIZE,
            batch   = BATCH_SIZE,
            project = RESULTS_DIR,
            name    = config_name,
            verbose = False,
        )

        top1_acc = float(metrics.results_dict.get("metrics/accuracy_top1", 0))
        results[config_name] = top1_acc
        print(f"  Top-1 Accuracy : {top1_acc:.4f}")

        # clean temp data
        shutil.rmtree(dataset_path, ignore_errors=True)

    # ── save JSON ──────────────────────────────────────────────────────────
    json_path = os.path.join(RESULTS_DIR, "ablation_results.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    # ── plot bar chart ─────────────────────────────────────────────────────
    _plot_ablation(results)

    print(f"\n  Ablation complete. Results → {json_path}")
    return results


def _plot_ablation(results: dict) -> None:
    labels   = list(results.keys())
    values   = [v * 100 for v in results.values()]
    colours  = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2"]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, values, color=colours, width=0.5, edgecolor="white")

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.3,
                f"{val:.2f}%",
                ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_ylim(70, 105)
    ax.set_ylabel("Top-1 Accuracy (%)", fontsize=12)
    ax.set_title("Ablation Study — Preprocessing Configurations", fontsize=14)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(
        ["Baseline\n(Raw)", "CLAHE\nOnly", "CLAHE\n+ ROI", "Full\nPipeline"],
        fontsize=11,
    )
    ax.axhline(y=95, color="red", linestyle="--", alpha=0.4, label="95% target")
    ax.legend()
    plt.tight_layout()

    chart_path = os.path.join(RESULTS_DIR, "ablation_chart.png")
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"  Chart saved → {chart_path}")


# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run_ablation()
