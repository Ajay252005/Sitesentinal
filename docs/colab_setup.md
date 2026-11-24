# Checkpoint 2: Google Colab (T4 GPU), Environment & Smoke Test Guide

This guide covers all **7 Checkpoint 2 verification requirements**: GPU verification, Google Drive persistence, library version logging, dataset verification in Colab, the end-to-end `yolov8n` smoke test, Colab session limit handling, and Git repository hygiene.

---

## 7-Point Verification Checklist

1. **GPU is Active**
   - In Colab: `torch.cuda.is_available()` prints `True` and `!nvidia-smi` lists a **Tesla T4 (~15 GB VRAM)**.
   - Locally: `torch.backends.mps.is_available()` is `True` (`Apple Silicon Metal (MPS)`).
2. **Google Drive is Mounted and Writable**
   - Mounts `/content/drive` and creates `/content/drive/MyDrive/SiteSentinel/runs`.
   - Writes `drive_write_test.txt` to Google Drive and reads it back to prove results survive after a session disconnect.
3. **Libraries Installed & Versions Recorded**
   - `ultralytics.checks()` runs without errors.
   - Versions pinned/recorded in `README.md`:
     - Python `3.13.5` (local) / `3.11+` (Colab)
     - PyTorch `2.15.0`
     - Ultralytics `8.4.218`
     - Roboflow `1.7.3`
4. **Dataset in Colab Matches Checkpoint 1**
   - `train`: `3,500` images + `3,500` labels
   - `valid`: `1,000` images + `1,000` labels
   - `test`: `500` images + `500` labels
   - `data.yaml` paths explicitly match the runtime directory (`/content/data` in Colab, `/Users/ajayparmar/SiteSentinal/data` locally).
   - Opens 3 images (`train`, `valid`, `test`) and runs `Image.verify()` to confirm zero file corruption.
5. **Smoke Test (`yolov8n.pt`, 1–2 Epochs)**
   - Runs a real training job (`yolov8n.pt`), verifies `nc=2` (`0: helmet`, `1: no_helmet`), runs validation at the end of the epoch (`Precision`, `Recall`, `mAP50`, `mAP50-95`), verifies `weights/best.pt` and `results.png`, copies the run to persistent storage, and deletes the temporary test run afterwards so it never mixes with Checkpoint 3's baseline.
   - Automated script: [`src/smoke_test.py`](../src/smoke_test.py) (report saved to [`data/smoke_test_report.json`](../data/smoke_test_report.json)).
6. **Colab Session Limits & Resuming Training**
   - Free Colab sessions disconnect after inactivity or daily GPU quota limits.
   - Because all Checkpoint 3 runs write directly to `/content/drive/MyDrive/SiteSentinel/runs/<run_name>`, every epoch saves `weights/last.pt` to Drive.
   - To resume an interrupted training run after reconnecting a T4 GPU:
     ```python
     from ultralytics import YOLO

     model = YOLO("/content/drive/MyDrive/SiteSentinel/runs/baseline_yolov8n/weights/last.pt")
     model.train(resume=True)
     ```
7. **GitHub Repo & First Commit**
   - Folder structure (`data/`, `models/`, `src/`, `docs/`, `notebooks/`, `scripts/`, `assets/`, `README.md`) is in place.
   - `.gitignore` excludes `data/train/`, `data/valid/`, `data/test/`, `*.cache`, `runs/`, `*.pt`, and `.env` / API key files.
   - Zero hardcoded API keys in any code file or notebook cell.
