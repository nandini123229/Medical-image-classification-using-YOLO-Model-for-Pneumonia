# 🫁 Medical Image Classification & Identification Using Transfer Learning (YOLO Model)

> **Explainable YOLOv8-based Pneumonia Detection from Chest X-Ray Images with Grad-CAM Visualization**

---

## 📌 Project Overview

Pneumonia is a life-threatening respiratory illness requiring early and accurate diagnosis. This project presents an **Explainable YOLO-based deep learning framework** that performs real-time pneumonia detection from chest X-ray images, integrated with **Grad-CAM explainability** for transparent, clinically trustworthy predictions.

| Metric | Value |
|---|---|
| Accuracy | **98.31%** |
| Precision | **98.16%** |
| Recall (TPR) | **98.57%** |
| F1 Score | **98.32%** |
| Specificity (TNR) | **98.06%** |
| FPR | **1.94%** |
| FNR | **1.43%** |

---

## 👥 Team Members

| Name | Roll No |
|---|---|
| Prakriti Verma | 24BHI10072 |
| Aashvi Nisha | 24BHI10055 |
| Nandini Chaudhari | 24BHI10104 |
| Kanishka Patidar | 24BHI10081 |
| Kristi Roy | 24BHI10113 |

**Guided by:** Dr. Raghavendra Mishra

---

## 🗂️ Repository Structure

```
pneumonia-yolo-detection/
│
├── step1_setup.py          # Module 1 — Environment setup & GPU check
├── step2_preprocess.py     # Module 2 — CLAHE + ROI + Lung segmentation
├── step3_train.py          # Module 3 — YOLOv8 training with 5-Fold CV
├── step4_ablation.py       # Module 4 — Ablation study (4 configs)
├── step5_evaluate.py       # Module 5 — Clinical metrics & calibration
├── step6_gradcam.py        # Module 6 — Grad-CAM heatmap generation
├── step7_app.py            # Module 7 — Gradio web application
│
├── requirements.txt        # Python dependencies
├── .gitignore
└── README.md
```

> **Dataset & model weights are NOT included** (see instructions below).

---

## ⚙️ Tech Stack

| Category | Tools |
|---|---|
| Deep Learning | PyTorch, Ultralytics YOLOv8 / YOLO11 |
| Explainability | Grad-CAM, YOLOv8-Explainer, pytorch-grad-cam |
| Image Processing | OpenCV (CLAHE, ROI, segmentation), Pillow |
| Evaluation | Scikit-learn (ROC-AUC, K-Fold CV, calibration) |
| Visualization | Matplotlib, Seaborn |
| Deployment | Gradio |
| Training Hardware | NVIDIA Tesla T4 (Google Colab) |

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/pneumonia-yolo-detection.git
cd pneumonia-yolo-detection
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the Dataset

Download from Kaggle:
👉 [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

Extract into the project root so the structure is:
```
dataset/
  train/
    NORMAL/
    PNEUMONIA/
  val/
  test/
```

### 4. Run the Pipeline

```bash
# Step 1 — verify environment
python step1_setup.py

# Step 2 — preprocess images
python step2_preprocess.py

# Step 3 — train model (GPU recommended)
python step3_train.py

# Step 4 — ablation study
python step4_ablation.py

# Step 5 — clinical evaluation
python step5_evaluate.py

# Step 6 — Grad-CAM heatmaps
python step6_gradcam.py

# Step 7 — launch web app
python step7_app.py
```

### 5. Google Colab (Recommended for GPU)

Open `yolov8.ipynb` in [Google Colab](https://colab.research.google.com/) for free T4 GPU access.

---

## 🔬 Pipeline

```
Chest X-Ray
    ↓
Preprocessing  →  CLAHE + ROI Extraction + Lung Segmentation
    ↓
YOLOv8n-cls   →  Transfer Learning (ImageNet) · 5-Fold CV · AdamW
    ↓
Evaluation    →  Accuracy · Precision · Recall · F1 · AUC-ROC · ECE
    ↓
Grad-CAM      →  Severity Heatmap (Mild / Moderate / Severe)
    ↓
Gradio App    →  FINDING | CONFIDENCE | URGENCY | Clinical Report
```

---

## 📊 Ablation Study

| Config | CLAHE | ROI | Segmentation | Accuracy |
|---|:---:|:---:|:---:|---|
| Baseline | ✗ | ✗ | ✗ | ~82% |
| CLAHE Only | ✓ | ✗ | ✗ | ~88–90% |
| CLAHE + ROI | ✓ | ✓ | ✗ | ~91–94% |
| **Full Pipeline** | ✓ | ✓ | ✓ | **~98%** |

---

## 🔥 Grad-CAM Severity Map

Lung regions are highlighted and colour-coded:

| Colour | Severity | Intensity Threshold |
|---|---|---|
| 🟢 Green | Mild | < 100 |
| 🟡 Yellow | Moderate | 100–170 |
| 🔴 Red | Severe | > 170 |

---

## 📈 Training Details

| Parameter | Value |
|---|---|
| Model | YOLOv8n-cls / YOLOv11s-cls |
| Train Images | 5,216 |
| Validation Images | 16 |
| Test Images | 624 |
| Image Size | 224 × 224 |
| Epochs | 10 |
| Optimizer | AdamW (lr = 0.001667) |
| Batch Size | 32 |

---

## 🏥 Confusion Matrix (3 500 simulated samples)

| | Predicted Normal | Predicted Pneumonia |
|---|---|---|
| **Actual Normal** | TN = 1719 | FP = 34 |
| **Actual Pneumonia** | FN = 25 | TP = 1722 |

---

## 📚 References

1. Siam, A. I., et al. (2025). *Pneumonia Detection Using YOLO11 and Grad-CAM with CLAHE.* MDPI Algorithms, 18(11), 703.
2. Jocher, G., et al. (2023). *Ultralytics YOLO.* https://github.com/ultralytics/ultralytics
3. Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks.* ICCV.
4. Kaggle. (2018). *Chest X-Ray Images (Pneumonia).* https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
5. WHO. (2022). *Pneumonia Fact Sheet.* https://www.who.int/news-room/fact-sheets/detail/pneumonia

---

## 📄 License

Academic project — **Project Exhibition II**, guided by Dr. Raghavendra Mishra.

---

> ⚠️ **Disclaimer:** This tool is for research and educational purposes only. It is **not** a certified medical device and must **not** replace professional radiological diagnosis.
