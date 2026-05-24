"""
Module 1: Environment Setup & Dependency Verification
======================================================
Verifies all required libraries are installed and checks GPU availability.
Auto-installs missing packages and detects CUDA / XPU support.
"""

import subprocess
import sys
import importlib


REQUIRED_PACKAGES = [
    "ultralytics",
    "opencv-python",
    "numpy",
    "matplotlib",
    "scikit-learn",
    "seaborn",
    "flask",
    "gradio",
    "YOLOv8-Explainer",
    "grad-cam",
    "scipy",
    "pillow",
    "tqdm",
]


def install_package(package: str) -> bool:
    """Install a package using pip. Returns True if successful."""
    try:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", package, "--quiet"]
        )
        return True
    except subprocess.CalledProcessError:
        return False


def check_and_install_dependencies() -> None:
    """Check all required packages and install missing ones."""
    print("=" * 55)
    print("  Checking dependencies...")
    print("=" * 55)

    missing = []
    for pkg in REQUIRED_PACKAGES:
        # normalise package name for importlib (hyphens → underscores)
        import_name = pkg.replace("-", "_").split(">=")[0].split("==")[0].lower()
        # special cases
        special_map = {
            "opencv_python": "cv2",
            "pillow": "PIL",
            "scikit_learn": "sklearn",
            "yolov8_explainer": "yolov8_explainer",
            "grad_cam": "pytorch_grad_cam",
        }
        import_name = special_map.get(import_name, import_name)

        try:
            importlib.import_module(import_name)
            print(f"  [OK]   {pkg}")
        except ImportError:
            print(f"  [--]   {pkg}  → installing...")
            success = install_package(pkg)
            if success:
                print(f"  [OK]   {pkg}  installed")
            else:
                missing.append(pkg)
                print(f"  [ERR]  {pkg}  FAILED")

    if missing:
        print(f"\n  WARNING: Could not install: {', '.join(missing)}")
    else:
        print("\n  All dependencies satisfied.")


def check_gpu() -> None:
    """Detect available GPU (CUDA / Intel Arc XPU / CPU)."""
    print("\n" + "=" * 55)
    print("  GPU / Hardware Detection")
    print("=" * 55)

    try:
        import torch
        print(f"  PyTorch version : {torch.__version__}")

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"  CUDA GPU        : {gpu_name}")
            print(f"  VRAM            : {vram:.1f} GB")
            print("  Device          : cuda:0  [RECOMMENDED]")
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            print("  Intel Arc XPU detected")
            print("  Device          : xpu:0")
        else:
            print("  No GPU found — running on CPU (training will be slow)")
    except ImportError:
        print("  PyTorch not installed yet.")


def setup_output_folders() -> None:
    """Create required output directories."""
    import os
    folders = [
        "dataset",
        "dataset_preprocessed/NORMAL",
        "dataset_preprocessed/PNEUMONIA",
        "outputs/models",
        "outputs/results",
        "outputs/gradcam",
        "outputs/ablation",
        "uploads",
        "heatmaps",
    ]
    print("\n" + "=" * 55)
    print("  Creating output directories...")
    print("=" * 55)
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
        print(f"  [OK]  {folder}/")
    print("\n  Directory setup complete.")


if __name__ == "__main__":
    check_and_install_dependencies()
    check_gpu()
    setup_output_folders()
    print("\n  Environment setup complete. Proceed to step2_preprocess.py\n")
