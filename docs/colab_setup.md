# Google Colab Setup & Smoke Test Notes

This document summarizes the Google Colab (Tesla T4 GPU) setup, Google Drive persistence configuration, and initial pipeline smoke test before running the full training jobs.

---

## Environment Checklist

1. **GPU Acceleration**
   - In Colab: `torch.cuda.is_available()` returns `True` on a Tesla T4 (~15 GB VRAM).
   - Locally: `torch.backends.mps.is_available()` returns `True` on Apple Silicon (MPS).
2. **Google Drive Persistence**
   - Mounts `/content/drive` and writes checkpoints directly to `/content/drive/MyDrive/SiteSentinel/runs` so training state is preserved if a Colab session disconnects.
3. **Key Library Versions**
   - Python 3.11+ (Colab) / 3.13 (local)
   - PyTorch 2.2+
   - Ultralytics 8.3+
   - Roboflow 1.1+
4. **Dataset Split Verification**
   - `train`: 3,500 images + 3,500 YOLO label files
   - `valid`: 1,000 images + 1,000 YOLO label files
   - `test`: 500 images + 500 YOLO label files
   - `data/data.yaml` uses portable relative paths (`path: .`) so it works identically on local machines and in Colab.
5. **1-Epoch Smoke Test (`src/smoke_test.py`)**
   - Runs a quick 1-epoch training and validation pass with `yolov8n.pt` on a subset of the data to verify label loading, class mapping (`0: helmet`, `1: no_helmet`), metric logging, and weight export before launching full training runs.
6. **Resuming Interrupted Colab Runs**
   - Since each epoch writes `weights/last.pt` to Google Drive, an interrupted session can be resumed with:
     ```python
     from ultralytics import YOLO

     model = YOLO("/content/drive/MyDrive/SiteSentinel/runs/run3_final_yolov8s/weights/last.pt")
     model.train(resume=True)
     ```
