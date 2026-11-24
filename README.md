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

![SiteSentinel Real-Time Detection Demo](docs/realtime_demo.gif)

---

## Project Folder Structure

```text
SiteSentinel/
├── data/                                    # Dataset config & splits (raw splits gitignored)
│   ├── data.yaml                            # YOLOv8 config (0: helmet, 1: no_helmet)
│   ├── dataset_stats.json                   # 10-point dataset verification report
│   ├── smoke_test_report.json               # End-to-end YOLOv8n smoke test report
│   ├── checkpoint3_results.json             # 3-run validation mAP report
│   ├── checkpoint3_audit.json               # 8-point Checkpoint 3 verification audit
│   ├── checkpoint4_test_evaluation.json     # Held-out test set evaluation & failure analysis
│   ├── checkpoint5_realtime_benchmark.json  # 8-point real-time FPS, 6-condition & stability report
│   ├── README.md                            # Dataset folder documentation
│   ├── train/                               # 3,500 images + labels (70%)
│   ├── valid/                               # 1,000 images + labels (20%)
│   └── test/                                #   500 images + labels (10%)
├── models/                                  # Trained YOLOv8 checkpoints
│   ├── best.pt                              # Final fine-tuned YOLOv8s weights (21.45 MB)
│   └── README.md
├── src/                                     # Application, training & evaluation source code
│   ├── __init__.py
│   ├── verify_env.py                        # GPU / MPS / CPU & dataset visibility checker
│   ├── smoke_test.py                        # End-to-end YOLOv8n training smoke test
│   ├── train.py                             # CLI trainer (--mode scratch|baseline|final)
│   ├── verify_checkpoint3.py                # 8-point Checkpoint 3 & inference verifier
│   ├── evaluate_test.py                     # Checkpoint 4: Test set evaluation & failure analysis
│   └── detect_realtime.py                   # Checkpoint 5: Real-time webcam & video detector with E2E FPS HUD
├── notebooks/                               # Google Colab notebooks
│   ├── SiteSentinel_Colab_Setup.ipynb       # Checkpoint 2: T4 GPU setup & smoke test
│   └── SiteSentinel_Colab_Training.ipynb    # Checkpoint 3: 3-run training & Drive export
├── scripts/                                 # Dataset build & experiment utilities
│   ├── build_and_audit_dataset.py
│   ├── explore_dataset.py
│   ├── run_checkpoint3.py
│   └── benchmark_realtime.py                # Checkpoint 5: 2-video, 6-condition, CPU/MPS & stability benchmark
├── docs/                                    # Documentation & evaluation plots
│   ├── colab_setup.md
│   ├── training_notes.md
│   ├── evaluation_and_failure_analysis.md   # Full Checkpoint 4 evaluation & failure analysis
│   ├── realtime_detection.md                # Full Checkpoint 5 8-point real-time FPS report
│   ├── realtime_demo.gif                    # Animated real-time detection demo GIF
│   ├── confusion_matrix.png                 # Held-out test set confusion matrix
│   ├── confusion_matrix_normalized.png      # Normalized test set confusion matrix
│   ├── PR_curve.png                         # Held-out test set Precision-Recall curve
│   ├── F1_curve.png                         # Held-out test set F1-Confidence curve
│   ├── training_curves.png                  # Training loss & validation mAP curves
│   ├── failure_analysis_grid_8.jpg          # 8 failure case studies (GT vs. Prediction)
│   ├── realtime_conditions_grid.jpg         # 6-condition real-time HUD comparison
│   ├── realtime_threshold_comparison.jpg    # Confidence threshold comparison (0.3 vs 0.5 vs 0.7)
│   └── failure_examples/                    # Individual failure_01.jpg .. failure_08.jpg
├── assets/                                  # Visual inspection grids, videos & training curves
│   ├── sample_grid_20.jpg
│   ├── sample_construction_video.mp4
│   ├── sample_construction_video_annotated.mp4
│   ├── sample_field_inspection_video.mp4
│   ├── sample_field_inspection_video_annotated.mp4
│   ├── realtime_demo.gif
│   ├── checkpoint3_training_curves.png
│   ├── checkpoint3_val_predictions_16.jpg
│   ├── checkpoint3_external_predictions.jpg
│   ├── failure_analysis_grid_8.jpg
│   ├── realtime_conditions_grid.jpg
│   └── realtime_threshold_comparison.jpg
├── .env.example                             # Template for ROBOFLOW_API_KEY
├── .gitignore                               # Protects .env, API keys, runs/, and raw splits
├── requirements.txt                         # Python dependencies
└── README.md
```

---

## Checkpoint 1: Problem & Dataset

| Attribute | Details |
| :--- | :--- |
| **Dataset Name** | Hard Hat Workers (Roboflow Universe / Kaggle YOLOv8 Object Detection) |
| **Roboflow Universe Source** | [joseph-nelson/hard-hat-workers](https://universe.roboflow.com/joseph-nelson/hard-hat-workers) |
| **Kaggle Mirror** | [mustafatayyipbayram/ppe-detection](https://www.kaggle.com/datasets/mustafatayyipbayram/ppe-detection) |
| **Licence** | CC BY 4.0 / Public Domain |
| **Total Images & Split (`70/20/10`)** | **5,000** unique images (`3,500` Train / `1,000` Valid / `500` Test, `0` data leakage) |
| **Classes (`nc: 2`)** | `0: helmet` (`17,987` boxes, `68.55%`), `1: no_helmet` (`8,251` boxes, `31.45%`, ratio **2.18 : 1**) |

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
| **Python / PyTorch** | Python `3.13.5` (Local) / `3.11+` (Colab) \| PyTorch `2.15.0` |
| **Ultralytics / Roboflow** | Ultralytics YOLOv8 `8.4.218` \| Roboflow `1.7.3` |
| **Hardware Accelerators** | NVIDIA Tesla T4 (`cuda:0`, 15 GB VRAM in Colab) \| Apple M4 GPU (`mps`, 16 GB locally) |

---

## Checkpoint 3: Baseline, Scratch Ablation & Final Model Training (Validation Set)

Detailed training notes and the `args.yaml` reproducibility table are in [`docs/training_notes.md`](docs/training_notes.md).

| Run | Model | Pretrained | Epochs | Training Time (T4) | Model Size | Val Precision | Val Recall | Val `mAP@0.5` | Val `mAP@0.5:0.95` | Val `helmet` `AP@0.5` | Val `no_helmet` `AP@0.5` |
| :--- | :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Run 1 (Scratch)** | `yolov8n.yaml` (`3.01M`) | `False` | 10 | `~6 min` | `5.93 MB` | 1.21% | 44.66% | **7.19%** | 2.75% | 12.96% | 1.42% |
| **Run 2 (Baseline)** | `yolov8n.pt` (`3.01M`) | `True` (COCO) | 10 | `~6 min` | `5.96 MB` | 73.57% | 56.63% | **65.17%** | 29.18% | 65.35% | 64.99% |
| **Run 3 (Final)** | **`yolov8s.pt` (`11.13M`)** | **`True` (COCO)** | **60** | **`~42 min`** | **`21.45 MB`** | **88.50%** | **76.73%** | **85.92%** | **47.27%** | **86.34%** | **85.50%** |

![Checkpoint 3 Training Curves & 3-Run mAP Comparison](docs/training_curves.png)

---

## Checkpoint 4: Held-Out Test Set Evaluation & Failure Analysis

All three models were evaluated on the **held-out 500-image Test Set (`data/test`, `2,555` ground-truth boxes: `1,715` `helmet` + `840` `no_helmet`)** via [`src/evaluate_test.py`](src/evaluate_test.py) (full report in [`docs/evaluation_and_failure_analysis.md`](docs/evaluation_and_failure_analysis.md)).

| Run | Model & Settings (`split=test`) | Pretrained | Epochs | Test Precision | Test Recall | Test F1 | Test `mAP@0.5` | Test `mAP@0.5:0.95` | `helmet` `AP@0.5` | `no_helmet` `AP@0.5` |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Run 1 (Scratch)** | `yolov8n.yaml` (`imgsz=416, batch=32, AdamW`) | `False` | 10 | 1.15% | 42.82% | 2.24% | **6.84%** | 2.47% | 12.82% | 0.85% |
| **Run 2 (Baseline)** | `yolov8n.pt` (`imgsz=640, batch=32, AdamW`) | `True` (COCO) | 10 | 71.05% | 57.10% | 63.32% | **64.57%** | 28.47% | 66.74% | 62.41% |
| **Run 3 (Final)** | **`yolov8s.pt` (`models/best.pt`, `imgsz=640, cos_lr=True`)** | **`True` (COCO)** | **60** | **87.23%** | **74.11%** | **80.14%** | **84.03%** | **45.75%** | **86.60%** | **81.45%** |

> **What changed between runs:** Run 1 trained `yolov8n` (`3.01M` params) from scratch (`pretrained=False`) for 10 epochs; Run 2 initialized `yolov8n` from COCO pretrained weights (`pretrained=True`) for 10 epochs (`+57.73%` `mAP@0.5`); and Run 3 scaled up to `yolov8s` (`11.13M` params) for 60 epochs with cosine LR scheduling (`cos_lr=True`), `close_mosaic=10`, and `mixup=0.1` (`+19.46%` `mAP@0.5` over the baseline).

| Confusion Matrix (`docs/confusion_matrix.png`) | Precision-Recall Curve (`docs/PR_curve.png`) | F1-Confidence Curve (`docs/F1_curve.png`) |
| :---: | :---: | :---: |
| ![Test Set Confusion Matrix](docs/confusion_matrix.png) | ![Test Set PR Curve](docs/PR_curve.png) | ![Test Set F1 Curve](docs/F1_curve.png) |

![8 Failure Case Studies (Ground Truth vs. Prediction)](docs/failure_analysis_grid_8.jpg)

---

## Checkpoint 5: Real-Time Webcam & Video Detection

Implemented in [`src/detect_realtime.py`](src/detect_realtime.py) and verified across two distinct video files, 6 hard site conditions, 3 confidence thresholds, GPU (`mps`) vs. CPU (`cpu`), and a 360-frame memory-leak test in [`scripts/benchmark_realtime.py`](scripts/benchmark_realtime.py) (full report in [`docs/realtime_detection.md`](docs/realtime_detection.md)).

### 1. Honest FPS Table (End-to-End vs. Model-Only Across Hardware & Videos)

- **Headline End-to-End FPS (`E2E FPS`)** includes frame reading, preprocessing, GPU/CPU inference, NMS, OpenCV box + HUD drawing, and output writing.

| Hardware | Model | Input Type & Source | Resolution | `imgsz` | Conf | **Headline End-to-End FPS** | Model-Only Inference FPS (`ms/frame`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Apple M4 (`MPS` GPU)** | **`YOLOv8s` (`models/best.pt`)** | **Video 1 (`sample_construction_video.mp4` + MP4 write)** | `640 × 640` | `640` | `0.35` | **`25.42 FPS`** | `29.72 FPS` (`33.65 ms`) |
| **Apple M4 (`MPS` GPU)** | **`YOLOv8s` (`models/best.pt`)** | **Video 2 (`sample_field_inspection_video.mp4` + MP4 write)** | `800 × 600` | `640` | `0.35` | **`29.26 FPS`** | `35.05 FPS` (`28.53 ms`) |
| **Apple M4 (`MPS` GPU)** | **`YOLOv8s` (`models/best.pt`)** | **Live Stream / Video 1 (no disk MP4 write)** | `640 × 640` | `640` | `0.35` | **`28.82 FPS`** | `31.70 FPS` (`31.55 ms`) |
| **Apple M4 (`MPS` GPU)** | `YOLOv8n` (`Baseline`) | Video 1 (no disk MP4 write) | `640 × 640` | `640` | `0.35` | **`52.87 FPS`** | `62.27 FPS` (`16.06 ms`) |
| **Apple M4 (`CPU-Only`)** | `YOLOv8s` (`models/best.pt`) | Video 1 (CPU sanity check) | `640 × 640` | `640` | `0.35` | **`10.64 FPS`** | `10.75 FPS` (`93.06 ms`) |
| **Apple M4 (`CPU-Only`)** | `YOLOv8n` (`Baseline`) | Video 1 (CPU sanity check) | `640 × 640` | `640` | `0.35` | **`23.44 FPS`** | `23.98 FPS` (`41.70 ms`) |

### 2. Six Hard Conditions Tested (`docs/realtime_conditions_grid.jpg`)

| # | Hard Condition | End-to-End FPS (`MPS`) | `helmet` / `no_helmet` Boxes | Result & Observation |
| :---: | :--- | :---: | :---: | :--- |
| **1** | **Low Light / Dim Room** (`luma 65–92`) | **`28.6 FPS`** | `5` / `0` | Detects helmets in dim indoor settings (`luma ≈ 92`), with lower confidence (`0.44–0.55`) in deep shadow. |
| **2** | **Far Distance (Wide Shot)** | **`23.0 FPS`** | `19` / `8` | Detects workers `15–30 m` away (`no_helmet 0.51–0.78`); tiny heads (`< 10 px`) require `imgsz=960`. |
| **3** | **Side Angle & Back of Head** | **`27.2 FPS`** | `7` / `0` | Accurately detects side-profile and rear-facing hard hats (`helmet 0.47–0.72`). |
| **4** | **Several People at Once (Crowd)** | **`26.5 FPS`** | `21` / `5` | Tracks `6–12` workers simultaneously, separating `helmet` (`green`) from `no_helmet` (`red`). |
| **5** | **Partly Hidden / Occluded Heads** | **`27.2 FPS`** | `21` / `0` | Detects partially occluded workers (`0.35–0.72` conf); misses occur only when `> 60%` of the head is hidden. |
| **6** | **Cap, Hood or Bare Head (No Helmet)** | **`28.0 FPS`** | `9` / `4` | Correctly flags the bare-headed worker in the center as `no_helmet 0.43` (`red`) while detecting adjacent yellow hard hats as `helmet 0.78` and `0.36` (`green`). |

![6 Hard Conditions Real-Time Verification Grid](docs/realtime_conditions_grid.jpg)

### 3. Confidence Threshold Comparison (`0.3` vs. `0.5` vs. `0.7`)

| Confidence Threshold (`--conf`) | End-to-End Video FPS | Video `helmet` / `no_helmet` Boxes | True Positives (100 Test Imgs) | False Alarms — Total FP (`no_helmet` FP) | Missed Boxes — Total FN (`no_helmet` FN) | Precision | Recall | F1-Score | Comparison with Checkpoint 4 F1 Curve |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`0.30`** | **`28.82 FPS`** | `313` / `73` | **343** (`79` `no_helmet`) | `28` (`7` `no_helmet`) | **136** (`57` `no_helmet`) | 92.45% | **71.61%** | **80.71%** | Matches Checkpoint 4's F1 peak (`conf = 0.296`); highest violation recall (`79` caught). |
| **`0.50`** | **`28.38 FPS`** | `196` / `50` | 262 (`53` `no_helmet`) | **`5` (`1` `no_helmet`)** | 217 (`83` `no_helmet`) | **98.13%** | 54.70% | 70.24% | **82% fewer false alarms (`28 → 5`)**, but misses more distant violations. |
| **`0.70`** | **`27.04 FPS`** | `98` / `13` | 107 (`7` `no_helmet`) | **`1` (`0` `no_helmet`)** | 372 (`129` `no_helmet`) | **99.07%** | 22.34% | 36.46% | Too strict: misses `94.9%` (`129 / 136`) of real `no_helmet` violations. |

![Confidence Threshold Comparison: 0.3 vs 0.5 vs 0.7](docs/realtime_threshold_comparison.jpg)
