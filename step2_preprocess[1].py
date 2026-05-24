"""
Module 2: Image Preprocessing Pipeline
=======================================
Enhances raw chest X-ray images using:
  2a. CLAHE  — Contrast Limited Adaptive Histogram Equalization
  2b. ROI    — Region of Interest extraction
  2c. Lung Segmentation

Input  : Raw JPEG/PNG X-ray images  (dataset/train/)
Output : Preprocessed 224×224 RGB images  (dataset_preprocessed/)
"""

import os
import cv2
import numpy as np

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────
INPUT_DIR  = "dataset/train"
OUTPUT_DIR = "dataset_preprocessed"
IMG_SIZE   = 224          # YOLO classification standard
CLASSES    = ["NORMAL", "PNEUMONIA"]

CLAHE_CLIP_LIMIT    = 2.0
CLAHE_TILE_GRID     = (8, 8)


# ──────────────────────────────────────────────────────────────────────────────
# 2a. CLAHE Enhancement
# ──────────────────────────────────────────────────────────────────────────────
def apply_clahe(img: np.ndarray) -> np.ndarray:
    """
    Apply CLAHE on the L-channel of LAB colour space.
    Expands effective pixel range (~57 → ~147) for better feature detection.
    """
    lab   = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT,
                             tileGridSize=CLAHE_TILE_GRID)
    l_eq  = clahe.apply(l)
    merged = cv2.merge((l_eq, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


# ──────────────────────────────────────────────────────────────────────────────
# 2b. ROI Extraction
# ──────────────────────────────────────────────────────────────────────────────
def extract_roi(img: np.ndarray) -> np.ndarray:
    """
    Extract the lung region of interest using thresholding + contours.
    Falls back to the full image if no valid ROI is found.
    """
    gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 20, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img

    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)

    # add 5 % padding
    pad_x = int(w * 0.05)
    pad_y = int(h * 0.05)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(img.shape[1], x + w + pad_x)
    y2 = min(img.shape[0], y + h + pad_y)

    return img[y1:y2, x1:x2]


# ──────────────────────────────────────────────────────────────────────────────
# 2c. Lung Segmentation
# ──────────────────────────────────────────────────────────────────────────────
def segment_lungs(img: np.ndarray) -> np.ndarray:
    """
    Simple morphology-based lung segmentation mask applied to the image.
    """
    gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)

    kernel   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask     = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask     = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
    mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

    return cv2.bitwise_and(img, mask_3ch)


# ──────────────────────────────────────────────────────────────────────────────
# Full Pipeline
# ──────────────────────────────────────────────────────────────────────────────
def full_preprocess(img: np.ndarray) -> np.ndarray:
    """Run CLAHE → ROI → Segmentation → resize."""
    img = apply_clahe(img)
    img = extract_roi(img)
    img = segment_lungs(img)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return img


def preprocess_dataset(
    input_dir: str = INPUT_DIR,
    output_dir: str = OUTPUT_DIR,
    mode: str = "full",          # "clahe" | "clahe_roi" | "full"
) -> None:
    """
    Preprocess every image in input_dir and save to output_dir.

    Args:
        input_dir: Root folder containing class sub-folders.
        output_dir: Destination root folder.
        mode: Which preprocessing stages to apply.
    """
    os.makedirs(output_dir, exist_ok=True)
    total, skipped = 0, 0

    for cls in CLASSES:
        src = os.path.join(input_dir, cls)
        dst = os.path.join(output_dir, cls)
        os.makedirs(dst, exist_ok=True)

        if not os.path.exists(src):
            print(f"  WARNING: {src} not found — skipping {cls}")
            continue

        files = [f for f in os.listdir(src)
                 if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        print(f"\n  Processing {cls}: {len(files)} images")

        for fname in files:
            img = cv2.imread(os.path.join(src, fname))
            if img is None:
                skipped += 1
                continue

            if mode == "clahe":
                img = apply_clahe(img)
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            elif mode == "clahe_roi":
                img = apply_clahe(img)
                img = extract_roi(img)
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            else:                        # full
                img = full_preprocess(img)

            cv2.imwrite(os.path.join(dst, fname), img)
            total += 1

    print(f"\n  Preprocessing complete — {total} saved, {skipped} skipped.")


# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    preprocess_dataset(INPUT_DIR, OUTPUT_DIR, mode="full")
