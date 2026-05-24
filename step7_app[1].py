"""
Module 7: Gradio Web Application
==================================
End-to-end deployable web demo for the complete pneumonia detection system.

Flow:
  Upload X-ray → Preprocess (CLAHE) → YOLO inference
              → Grad-CAM heatmap → Clinical report

Run:
    python step7_app.py
"""

import os
import glob
import tempfile

import cv2
import numpy as np
import gradio as gr
from ultralytics import YOLO

from step2_preprocess import apply_clahe, extract_roi, segment_lungs
from step6_gradcam    import generate_heatmap


# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────
MODEL_SEARCH  = "outputs/models/**/weights/best.pt"
IMG_SIZE      = 224
CLASSES       = ["NORMAL", "PNEUMONIA"]

HIGH_URGENCY_THRESHOLD   = 0.80   # prob ≥ 80 % → HIGH urgency
MODERATE_URGENCY_THRESHOLD = 0.50


# ──────────────────────────────────────────────────────────────────────────────
# Load model once at startup
# ──────────────────────────────────────────────────────────────────────────────
def _load_model() -> YOLO | None:
    matches = glob.glob(MODEL_SEARCH, recursive=True)
    if not matches:
        print("WARNING: No trained model found. Run step3_train.py first.")
        return None
    model_path = matches[-1]
    print(f"  Model loaded : {model_path}")
    return YOLO(model_path)


MODEL = _load_model()


# ──────────────────────────────────────────────────────────────────────────────
# Core analysis function
# ──────────────────────────────────────────────────────────────────────────────
def analyze(image: np.ndarray):
    """
    Main Gradio handler.
    Args:
        image: RGB numpy array uploaded by user.
    Returns:
        (preprocessed_img, heatmap_img, report_str)
    """
    if image is None:
        return None, None, "Please upload a chest X-ray image."

    if MODEL is None:
        return (
            image,
            None,
            "ERROR: No trained model found.\n"
            "Please run step3_train.py to train the model first.",
        )

    # ── 1. Preprocess ────────────────────────────────────────────────────
    bgr         = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    preprocessed = apply_clahe(bgr)
    preprocessed = extract_roi(preprocessed)
    preprocessed = segment_lungs(preprocessed)
    preprocessed = cv2.resize(preprocessed, (IMG_SIZE, IMG_SIZE))

    # ── 2. Inference ─────────────────────────────────────────────────────
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        cv2.imwrite(tmp.name, preprocessed)
        tmp_path = tmp.name

    results      = MODEL(tmp_path, verbose=False)
    probs        = results[0].probs.data.tolist()
    pred_idx     = int(np.argmax(probs))
    pred_class   = CLASSES[pred_idx]
    confidence   = probs[pred_idx] * 100
    pneumonia_prob = probs[1] * 100

    # ── 3. Grad-CAM ──────────────────────────────────────────────────────
    heatmap_img = None
    try:
        heatmap_path = generate_heatmap(
            tmp_path,
            save_dir=tempfile.gettempdir(),
        )
        heatmap_bgr = cv2.imread(heatmap_path)
        if heatmap_bgr is not None:
            heatmap_img = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    except Exception as exc:
        print(f"  Grad-CAM warning: {exc}")

    os.unlink(tmp_path)

    # ── 4. Urgency ───────────────────────────────────────────────────────
    prob_norm = pneumonia_prob / 100
    if prob_norm >= HIGH_URGENCY_THRESHOLD:
        urgency = "🔴 HIGH — Immediate review recommended"
    elif prob_norm >= MODERATE_URGENCY_THRESHOLD:
        urgency = "🟡 MODERATE — Follow-up recommended"
    else:
        urgency = "🟢 LOW — Routine monitoring"

    # ── 5. Clinical Report ───────────────────────────────────────────────
    report = f"""
╔══════════════════════════════════════════════╗
║          PNEUMONIA DETECTION REPORT          ║
╚══════════════════════════════════════════════╝

  FINDING     : {pred_class}
  CONFIDENCE  : {confidence:.2f}%
  URGENCY     : {urgency}

  Class Probabilities
  ├─ Normal    : {probs[0] * 100:.2f}%
  └─ Pneumonia : {probs[1] * 100:.2f}%

  Model : YOLOv8n-cls (Transfer Learning)
  Input : Preprocessed (CLAHE + ROI + Segmentation)
  XAI   : Grad-CAM heatmap generated

══════════════════════════════════════════════
  ⚠  This tool is for research purposes only.
     Not a substitute for medical diagnosis.
══════════════════════════════════════════════
"""
    preprocessed_rgb = cv2.cvtColor(preprocessed, cv2.COLOR_BGR2RGB)
    return preprocessed_rgb, heatmap_img, report.strip()


# ──────────────────────────────────────────────────────────────────────────────
# Gradio Interface
# ──────────────────────────────────────────────────────────────────────────────
def build_interface() -> gr.Blocks:
    with gr.Blocks(title="Pneumonia Detection — YOLO + Grad-CAM",
                   theme=gr.themes.Soft()) as demo:

        gr.Markdown(
            """
            # 🫁 Pneumonia Detection System
            ### Medical Image Classification using Transfer Learning (YOLOv8 + Grad-CAM)
            ---
            Upload a **chest X-ray** image. The system will:
            1. Preprocess the image (CLAHE contrast enhancement)
            2. Classify as **Normal** or **Pneumonia**
            3. Generate a **Grad-CAM** explainability heatmap
            4. Produce a **clinical report** with confidence and urgency level
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                inp_image  = gr.Image(type="numpy", label="Upload Chest X-Ray")
                btn_analyze = gr.Button("🔍 Analyse", variant="primary")
                gr.Examples(
                    examples=[],          # add sample image paths here if available
                    inputs=inp_image,
                )

            with gr.Column(scale=2):
                with gr.Row():
                    out_preprocessed = gr.Image(label="Preprocessed Image")
                    out_heatmap      = gr.Image(label="Grad-CAM Heatmap")
                out_report = gr.Textbox(label="Clinical Report",
                                        lines=20, max_lines=25)

        btn_analyze.click(
            fn=analyze,
            inputs=[inp_image],
            outputs=[out_preprocessed, out_heatmap, out_report],
        )

        gr.Markdown(
            """
            ---
            **Disclaimer:** This tool is intended for academic research and educational
            purposes only. It is **not** a certified medical device and should **not**
            replace professional radiological diagnosis.
            """
        )

    return demo


# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = build_interface()
    app.launch(share=False, server_port=7860)
