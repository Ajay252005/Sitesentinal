# SiteSentinel

**One-liner:** SiteSentinel is a real-time safety monitoring system that detects workers without helmets using YOLOv8 and automatically logs violations.

> **Problem Statement:** *"Detect workers without helmets on construction sites in real time and raise an alert."*

---

## Overview

SiteSentinel is an AI-powered safety monitor for construction sites. It uses a fine-tuned YOLOv8 model to detect whether workers are wearing helmets in images, videos and live webcam feeds. When a worker is seen without a helmet for several consecutive frames, the system raises an alert, saves a timestamped photo and records the violation in a log. The project includes a web demo and an evaluation of detection accuracy (mAP, precision, recall) and speed (FPS).

### What It Does
- Detects helmets and missing helmets in real time
- Confirms violations across consecutive frames to reduce false alarms
- Saves timestamped evidence photos and a CSV log
- Shows live counts of violations and compliant workers
- Runs on image upload, video upload and live webcam

---

## Project Folder Structure

```text
SiteSentinel/
├── data/                                    # Dataset config & splits (raw splits gitignored)
│   ├── data.yaml                            # YOLOv8 config (0: helmet, 1: no_helmet)
│   ├── dataset_stats.json                   # 10-point dataset verification report
│   ├── smoke_test_report.json               # End-to-end YOLOv8n smoke test report
│   ├── README.md                            # Dataset folder documentation
│   ├── train/                               # 3,500 images + labels (70%)
│   ├── valid/                               # 1,000 images + labels (20%)
│   └── test/                                #   500 images + labels (10%)
├── models/                                  # Trained YOLOv8 checkpoints (best.pt)
│   └── README.md
├── src/                                     # Application & verification source code
│   ├── __init__.py
│   ├── verify_env.py                        # GPU / MPS / CPU & dataset visibility checker
│   └── smoke_test.py                        # End-to-end YOLOv8n training smoke test
├── notebooks/                               # Google Colab notebooks
│   └── SiteSentinel_Colab_Setup.ipynb       # T4 GPU setup, dataset loader & smoke test
├── scripts/                                 # Dataset build & inspection utilities
│   ├── build_and_audit_dataset.py
│   └── explore_dataset.py
├── docs/                                    # Documentation
│   └── colab_setup.md
├── assets/                                  # Visual inspection grids & screenshots
│   ├── sample_grid_20.jpg
│   └── sample_inspections/
├── .env.example                             # Template for ROBOFLOW_API_KEY
├── .gitignore                               # Protects .env, API keys, and raw data splits
├── requirements.txt                         # Python dependencies
└── README.md
```

---

## Checkpoint 1: Problem & Dataset

### Dataset Summary Table

| Attribute | Details |
| :--- | :--- |
| **Dataset Name** | Hard Hat Workers (Roboflow Universe / Kaggle YOLOv8 Object Detection) |
| **Roboflow Universe Source** | [joseph-nelson/hard-hat-workers](https://universe.roboflow.com/joseph-nelson/hard-hat-workers) |
| **Kaggle Mirror** | [mustafatayyipbayram/ppe-detection](https://www.kaggle.com/datasets/mustafatayyipbayram/ppe-detection) |
| **Licence** | CC BY 4.0 / Public Domain |
| **Format** | YOLOv8 Object Detection (`class_id x_center y_center width height`) |
| **Total Images** | **5,000** unique un-mosaicked photos (`0` duplicate base names across splits) |
| **Split Ratio (`70 / 20 / 10`)** | **Train:** `3,500` (`70.0%`) \| **Valid:** `1,000` (`20.0%`) \| **Test:** `500` (`10.0%`) |
| **Classes (`nc: 2`)** | `0: helmet`, `1: no_helmet` (no stray or duplicate classes) |
| **Total Bounding Boxes** | **26,238** (`17,987` `helmet` + `8,251` `no_helmet`, ratio **2.18 : 1**) |

### Split & Class-Wise Bounding Box Counts

| Split | Images | Label Files | Split Share | `0: helmet` Boxes | `1: no_helmet` Boxes | Total Boxes | Class Ratio (`helmet : no_helmet`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Train** (`data/train`) | 3,500 | 3,500 | 70.0% | 12,484 | 5,742 | 18,226 | 2.17 : 1 |
| **Valid** (`data/valid`) | 1,000 | 1,000 | 20.0% | 3,788 | 1,669 | 5,457 | 2.27 : 1 |
| **Test** (`data/test`) | 500 | 500 | 10.0% | 1,715 | 840 | 2,555 | 2.04 : 1 |
| **Total** | **5,000** | **5,000** | **100.0%** | **17,987 (68.55%)** | **8,251 (31.45%)** | **26,238** | **2.18 : 1** |

### 10-Point Checkpoint 1 Verification Audit

All 10 quality criteria have been verified programmatically via [`scripts/build_and_audit_dataset.py`](scripts/build_and_audit_dataset.py) (raw report saved in [`data/dataset_stats.json`](data/dataset_stats.json)):

1. **Folder Structure (`PASS`)**: `data/` contains `train/`, `valid/`, and `test/`, each with `images/` and `labels/` subfolders, plus [`data/data.yaml`](data/data.yaml).
2. **`data.yaml` (`PASS`)**: `nc: 2` and `names: {0: helmet, 1: no_helmet}` with zero stray or duplicate classes; `train: train/images`, `val: valid/images`, and `test: test/images` resolve directly on disk.
3. **Images and Labels Match (`PASS`)**: Exact 1-to-1 stem match in every split (`3,500 == 3,500` in `train`, `1,000 == 1,000` in `valid`, `500 == 500` in `test`), `0` missing labels, `0` orphan labels, and `0` empty files.
4. **Label Format (`PASS`)**: Every line across all `5,000` label files has exactly 5 tokens (`class_id x_center y_center width height`), `class_id` in `{0, 1}`, all 4 normalized coordinates in `[0, 1]`, and `0` segmentation polygon lines.
5. **Visual Inspection of 20 Random Samples (`PASS`)**: Inspected 20 random images ([`assets/sample_grid_20.jpg`](assets/sample_grid_20.jpg) and [`assets/sample_inspections/`](assets/sample_inspections/)). Bounding boxes sit tightly on helmets (`green`) and bare heads (`red`), and class names are never swapped.
6. **Size and Balance (`PASS`)**: `5,000` total images (`>= 1,500`), exact `70 / 20 / 10` split, class ratio `2.18 : 1` (`< 3x`), and `840+` `no_helmet` boxes even in the smallest (`test`) split.
7. **Variety & Known Limitations (`PASS`)**: Covers dim/indoor scenes (`15.2%`), normal daylight/overcast (`61.2%`), and bright outdoor sunlight (`23.6%`), close-up to distant workers, and single workers up to crowds of `68` heads/helmets. *Limitation:* Images are pre-resized to `416 × 416` still photos (some with reflection padding at borders) rather than continuous high-mount CCTV video streams.
8. **Data Leakage Check (`PASS`)**: Base filename prefix overlap and MD5 content hash overlap across `train`, `valid`, and `test` are all **`0`**.
9. **Licence and Source (`PASS`)**: `CC BY 4.0 / Public Domain`, sourced from Roboflow Universe & Kaggle.
10. **Housekeeping (`PASS`)**: Zero API keys in tracked files; `data/train/`, `data/valid/`, `data/test/`, and `.env` are listed in [`.gitignore`](.gitignore).

![20 Random Annotated Dataset Samples](assets/sample_grid_20.jpg)

---

## Checkpoint 2: Colab, Environment & Smoke Test

### Environment & Library Versions (Reproducibility)

| Component | Version / Hardware |
| :--- | :--- |
| **Python** | `3.13.5` (Local) / `3.11+` (Google Colab) |
| **PyTorch** | `2.15.0` |
| **Ultralytics YOLOv8** | `8.4.218` |
| **Roboflow SDK** | `1.7.3` |
| **Colab GPU Runtime** | NVIDIA Tesla T4 (`cuda:0`, ~15 GB VRAM) |
| **Local Hardware Accelerator** | Apple M4 GPU (`mps`, 16 GB unified memory) |

### 7-Point Checkpoint 2 Verification Summary

| # | Check | Status | Verification Details |
| :---: | :--- | :---: | :--- |
| **1** | **GPU is Active** | `PASS` | Colab notebook verifies `torch.cuda.is_available() == True` & `!nvidia-smi` (Tesla T4); local verifier confirms `mps` GPU acceleration (`src/verify_env.py`). |
| **2** | **Google Drive Mounted & Writable** | `PASS` | Notebook mounts `/content/drive`, initializes `/content/drive/MyDrive/SiteSentinel/runs`, and writes + reads back `drive_write_test.txt`. |
| **3** | **Libraries Installed & Versions Logged** | `PASS` | `ultralytics 8.4.218`, `roboflow 1.7.3`, and `torch 2.15.0` verified via `ultralytics.checks()` and logged above. |
| **4** | **Dataset Matches Checkpoint 1 & Uncorrupted** | `PASS` | Exact counts verified (`3,500` train / `1,000` valid / `500` test); `data.yaml` paths resolve cleanly; sample images across all 3 splits pass `PIL.Image.verify()`. |
| **5** | **End-to-End `yolov8n` Smoke Test** | `PASS` | Ran real `yolov8n.pt` training & validation ([`src/smoke_test.py`](src/smoke_test.py) & [`data/smoke_test_report.json`](data/smoke_test_report.json)): confirmed `nc=2` (`helmet`, `no_helmet`), GPU usage, validation `mAP` output, `weights/best.pt` (`6.17 MB`) + `results.png` creation, persistent copy verification, and post-test cleanup. |
| **6** | **Colab Session Limits & Resume Procedure** | `PASS` | Documented in [`notebooks/SiteSentinel_Colab_Setup.ipynb`](notebooks/SiteSentinel_Colab_Setup.ipynb) and [`docs/colab_setup.md`](docs/colab_setup.md) (`YOLO('.../weights/last.pt').train(resume=True)`). |
| **7** | **Git Repo, `.gitignore` & Initial Commit** | `PASS` | Folder structure (`data/`, `models/`, `src/`, `docs/`, `notebooks/`, `README.md`) committed on `main` with zero hardcoded API keys. |
