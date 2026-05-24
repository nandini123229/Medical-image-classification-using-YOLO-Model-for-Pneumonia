"""
Module 6: Grad-CAM Explainability
===================================
Generates visual heatmaps showing which lung regions influenced predictions.
Supports GradCAM, GradCAM++, EigenCAM, LayerCAM.

Input  : Trained model weights + chest X-ray image(s)
Output : Heatmap overlay images → heatmaps/ folder
"""

import os
import glob
import cv2
import torch
import numpy as np
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, EigenCAM, LayerCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from ultralytics import YOLO


# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────
MODEL_SEARCH  = "outputs/models/**/weights/best.pt"
OUTPUT_DIR    = "heatmaps"
IMG_SIZE      = 640          # input size for Grad-CAM
CAM_METHOD    = "gradcam"    # gradcam | gradcam++ | eigencam | layercam
CLASSES       = ["NORMAL", "PNEUMONIA"]

SEVERITY_THRESHOLDS = {"mild": 100, "moderate": 170}  # grayscale intensity
SEVERITY_COLORS     = {
    "mild"    : (0, 255, 0),    # green
    "moderate": (255, 255, 0),  # yellow
    "severe"  : (255, 0, 0),    # red
}


# ──────────────────────────────────────────────────────────────────────────────
# Wrapper — ensures GradCAM receives a single tensor (not a tuple)
# ──────────────────────────────────────────────────────────────────────────────
class _YOLOWrapper(nn.Module):
    def __init__(self, model_nn: nn.Module):
        super().__init__()
        self.model = model_nn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.model(x)
        return output[0] if isinstance(output, (tuple, list)) else output


# ──────────────────────────────────────────────────────────────────────────────
# CAM method factory
# ──────────────────────────────────────────────────────────────────────────────
def _get_cam(method: str, model, target_layers):
    methods = {
        "gradcam"  : GradCAM,
        "gradcam++": GradCAMPlusPlus,
        "eigencam" : EigenCAM,
        "layercam" : LayerCAM,
    }
    cls = methods.get(method.lower(), GradCAM)
    return cls(model=model, target_layers=target_layers)


# ──────────────────────────────────────────────────────────────────────────────
# Generate a single heatmap
# ──────────────────────────────────────────────────────────────────────────────
def generate_heatmap(
    image_path: str,
    model_path: str | None = None,
    method: str = CAM_METHOD,
    save_dir: str = OUTPUT_DIR,
) -> str:
    """
    Generate and save a Grad-CAM overlay for one image.

    Returns:
        Path to saved overlay image.
    """
    if model_path is None:
        matches = glob.glob(MODEL_SEARCH, recursive=True)
        if not matches:
            raise FileNotFoundError("No best.pt found. Run step3_train.py first.")
        model_path = matches[-1]

    # load
    yolo_model       = YOLO(model_path)
    original_nn      = yolo_model.model
    wrapped_model    = _YOLOWrapper(original_nn)
    target_layers    = [original_nn.model[-2]]

    # prepare image
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    img_bgr  = cv2.resize(img_bgr, (IMG_SIZE, IMG_SIZE))
    rgb_img  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB) / 255.0
    tensor   = (
        torch.tensor(rgb_img, dtype=torch.float32)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(next(wrapped_model.parameters()).device)
    )
    tensor.requires_grad_(True)

    # CAM
    cam          = _get_cam(method, wrapped_model, target_layers)
    grayscale_cam = cam(input_tensor=tensor)[0]
    overlay      = show_cam_on_image(rgb_img.astype(np.float32),
                                     grayscale_cam, use_rgb=True)

    # save
    os.makedirs(save_dir, exist_ok=True)
    base     = os.path.splitext(os.path.basename(image_path))[0]
    out_path = os.path.join(save_dir, f"{base}_{method}.jpg")
    cv2.imwrite(out_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    print(f"  Heatmap saved → {out_path}")
    return out_path


# ──────────────────────────────────────────────────────────────────────────────
# Severity overlay (coloured bounding boxes by intensity)
# ──────────────────────────────────────────────────────────────────────────────
def generate_severity_overlay(heatmap_path: str,
                               save_dir: str = OUTPUT_DIR) -> str:
    """
    Analyse a Grad-CAM heatmap image and draw severity-coloured bounding boxes.
    """
    img = cv2.imread(heatmap_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read heatmap: {heatmap_path}")

    rgb  = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)

    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2,
    )
    thresh = cv2.bitwise_not(thresh)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    output = rgb.copy()

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 200:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.drawContours(mask, [cnt], -1, 255, -1)
        intensity = cv2.mean(gray, mask=mask)[0]
        prob = round((intensity / 255) * 100, 1)

        if intensity < SEVERITY_THRESHOLDS["mild"]:
            label, color = "Mild", SEVERITY_COLORS["mild"]
        elif intensity < SEVERITY_THRESHOLDS["moderate"]:
            label, color = "Moderate", SEVERITY_COLORS["moderate"]
        else:
            label, color = "Severe", SEVERITY_COLORS["severe"]

        cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)
        cv2.putText(output, f"{label} {prob}%",
                    (x, max(y - 5, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    # legend
    patches = [
        mpatches.Patch(color=np.array(c) / 255, label=s.capitalize())
        for s, c in SEVERITY_COLORS.items()
    ]
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(output)
    ax.legend(handles=patches, loc="lower right", fontsize=9)
    ax.set_title("Pneumonia Severity Map")
    ax.axis("off")

    base     = os.path.splitext(os.path.basename(heatmap_path))[0]
    out_path = os.path.join(save_dir, f"{base}_severity.jpg")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Severity map saved → {out_path}")
    return out_path


# ──────────────────────────────────────────────────────────────────────────────
# Batch generation
# ──────────────────────────────────────────────────────────────────────────────
def batch_generate_heatmaps(
    image_dir: str = "dataset/test",
    n_samples: int = 5,
    model_path: str | None = None,
) -> list[str]:
    """Generate heatmaps for the first `n_samples` images in each class."""
    saved = []
    for cls in CLASSES:
        cls_dir = os.path.join(image_dir, cls)
        if not os.path.exists(cls_dir):
            continue

        imgs = [os.path.join(cls_dir, f)
                for f in os.listdir(cls_dir)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))][:n_samples]

        save_dir = os.path.join(OUTPUT_DIR, cls.lower())
        for img_path in imgs:
            heatmap = generate_heatmap(img_path, model_path,
                                       save_dir=save_dir)
            generate_severity_overlay(heatmap, save_dir=save_dir)
            saved.append(heatmap)

    return saved


# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    batch_generate_heatmaps(n_samples=3)
