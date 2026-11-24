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
│   ├── checkpoint3_results.json             # 3-run training & validation mAP report
│   ├── checkpoint3_audit.json               # 8-point Checkpoint 3 verification audit
│   ├── README.md                            # Dataset folder documentation
│   ├── train/                               # 3,500 images + labels (70%)
│   ├── valid/                               # 1,000 images + labels (20%)
│   └── test/                                #   500 images + labels (10%)
├── models/                                  # Trained YOLOv8 checkpoints
│   ├── best.pt                              # Final fine-tuned YOLOv8s weights (21.45 MB)
│   └── README.md
├── src/                                     # Application & training source code
│   ├── __init__.py
│   ├── verify_env.py                        # GPU / MPS / CPU & dataset visibility checker
│   ├── smoke_test.py                        # End-to-end YOLOv8n training smoke test
│   ├── train.py                             # CLI trainer (--mode scratch|baseline|final)
│   └── verify_checkpoint3.py                # 8-point Checkpoint 3 & inference verifier
├── notebooks/                               # Google Colab notebooks
│   ├── SiteSentinel_Colab_Setup.ipynb       # Checkpoint 2: T4 GPU setup & smoke test
│   └── SiteSentinel_Colab_Training.ipynb    # Checkpoint 3: 3-run training & Drive export
├── scripts/                                 # Dataset build & experiment utilities
│   ├── build_and_audit_dataset.py
│   ├── explore_dataset.py
│   └── run_checkpoint3.py
├── docs/                                    # Documentation
│   ├── colab_setup.md
│   └── training_notes.md                    # Complete 8-point Checkpoint 3 notes & args table
├── assets/                                  # Visual inspection grids & training curves
│   ├── sample_grid_20.jpg
│   ├── checkpoint3_training_curves.png
│   ├── checkpoint3_val_predictions_16.jpg
│   ├── checkpoint3_external_predictions.jpg
│   └── sample_inspections/
├── .env.example                             # Template for ROBOFLOW_API_KEY
├── .gitignore                               # Protects .env, API keys, runs/, and raw splits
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

![20 Random Annotated Dataset Samples](assets/sample_grid_20.jpg)

---

## Checkpoint 2: Colab, Environment & Smoke Test

| Component | Version / Hardware |
| :--- | :--- |
| **Python** | `3.13.5` (Local) / `3.11+` (Google Colab) |
| **PyTorch** | `2.15.0` |
| **Ultralytics YOLOv8** | `8.4.218` |
| **Roboflow SDK** | `1.7.3` |
| **Colab GPU Runtime** | NVIDIA Tesla T4 (`cuda:0`, ~15 GB VRAM) |
| **Local Hardware Accelerator** | Apple M4 GPU (`mps`, 16 GB unified memory) |

---

## Checkpoint 3: Baseline, Scratch Ablation & Final Model Training

Detailed training notes and the full 8-point verification audit are in [`docs/training_notes.md`](docs/training_notes.md). All metrics below are evaluated on the **1,000-image validation set (`data/valid`, `5,457` boxes)** so that the **500-image test set (`data/test`)** remains untouched for Checkpoint 4.

### 3-Run Validation Comparison Table (`data/valid`: 1,000 Images, 5,457 Boxes)

| Run | Model | Pretrained | Epochs | Training Time (T4) | Model Size | Precision | Recall | `mAP@0.5` | `mAP@0.5:0.95` | `helmet` `AP@0.5` | `no_helmet` `AP@0.5` |
| :--- | :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Run 1 (Scratch)** | `yolov8n.yaml` (`3.01M`) | `False` | 10 | `~6 min` | `5.93 MB` | 1.21% | 44.66% | **7.19%** | 2.75% | 12.96% | 1.42% |
| **Run 2 (Baseline)** | `yolov8n.pt` (`3.01M`) | `True` (COCO) | 10 | `~6 min` | `5.96 MB` | 73.57% | 56.63% | **65.17%** | 29.18% | 65.35% | 64.99% |
| **Run 3 (Final)** | **`yolov8s.pt` (`11.13M`)** | **`True` (COCO)** | **60** | **`~42 min`** | **`21.45 MB`** | **88.50%** | **76.73%** | **85.92%** | **47.27%** | **86.34%** | **85.50%** |

### Hyperparameter Comparison (`args.yaml` Reproducibility Table)

| Setting (`args.yaml`) | Run 1: Scratch (`run1_scratch_yolov8n`) | Run 2: Baseline (`run2_baseline_yolov8n`) | Run 3: Final (`run3_final_yolov8s`) |
| :--- | :--- | :--- | :--- |
| **`model` / `pretrained`** | `yolov8n.yaml` / `False` | `yolov8n.pt` / `True` | `yolov8s.pt` / `True` |
| **`epochs` / `patience`** | `10` / `100` | `10` / `100` | **`60` / `15`** |
| **`imgsz` / `batch`** | `416` / `32` | `640` / `32` | **`640` / `32`** |
| **`optimizer` / `lr0` / `cos_lr`** | `AdamW` / `0.002` / `False` | `AdamW` / `0.0015` / `False` | **`AdamW` / `0.001` / `True`** |
| **`mosaic` / `close_mosaic` / `mixup`** | `1.0` / `10` / `0.0` | `1.0` / `10` / `0.0` | **`1.0` / `10` / `0.1`** |
| **`seed`** | `0` | `0` | `0` |

### Training Curves & Overfitting Check

![Checkpoint 3 Training Curves & 3-Run mAP Comparison](assets/checkpoint3_training_curves.png)

### Visual Inference Verification on Unseen Validation & External Images (`models/best.pt`)

Loaded `models/best.pt` (`model.names == {0: 'helmet', 1: 'no_helmet'}`) and verified detections on 16 unseen validation images (`37` `helmet` boxes in green, `34` `no_helmet` boxes in red) as well as external out-of-dataset construction photography:

![16 Unseen Validation Image Predictions](assets/checkpoint3_val_predictions_16.jpg)

![External Out-of-Dataset Construction Photo Prediction](assets/checkpoint3_external_predictions.jpg)
