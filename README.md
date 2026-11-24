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
│   ├── checkpoint6_violation_report.json    # 9-point violation logic & 5-video evaluation report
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
│   ├── detect_realtime.py                   # Checkpoint 5: Real-time webcam & video detector with E2E FPS HUD
│   ├── violation_logic.py                   # Checkpoint 6: Standalone violation state machine & CSV/photo logger
│   └── violation_monitor.py                 # Checkpoint 6: Violation monitoring runner calling violation_logic.py
├── notebooks/                               # Google Colab notebooks
│   ├── SiteSentinel_Colab_Setup.ipynb       # Checkpoint 2: T4 GPU setup & smoke test
│   └── SiteSentinel_Colab_Training.ipynb    # Checkpoint 3: 3-run training & Drive export
├── scripts/                                 # Dataset build & experiment utilities
│   ├── build_and_audit_dataset.py
│   ├── explore_dataset.py
│   ├── run_checkpoint3.py
│   ├── benchmark_realtime.py                # Checkpoint 5: 2-video, 6-condition, CPU/MPS & stability benchmark
│   └── evaluate_violation_logic.py          # Checkpoint 6: 5-video test suite & threshold ablation evaluator
├── docs/                                    # Documentation & evaluation plots
│   ├── colab_setup.md
│   ├── training_notes.md
│   ├── evaluation_and_failure_analysis.md   # Full Checkpoint 4 evaluation & failure analysis
│   ├── realtime_detection.md                # Full Checkpoint 5 8-point real-time FPS report
│   ├── violation_logic.md                   # Full Checkpoint 6 9-point violation logic & accuracy report
│   ├── violations_sample.csv                # Append-only CSV log produced across the 5 test videos
│   ├── violation_evidence_showcase.jpg      # 5 confirmed violation evidence snapshots
│   ├── violation_evidence/                  # Individual timestamped violation evidence photos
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
├── .env.example                             # Template for ROBOFLOW_API_KEY
├── .gitignore                               # Protects .env, API keys, runs/, logs/, violations/, and raw splits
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

| Confusion Matrix (`docs/confusion_matrix.png`) | Precision-Recall Curve (`docs/PR_curve.png`) | F1-Confidence Curve (`docs/F1_curve.png`) |
| :---: | :---: | :---: |
| ![Test Set Confusion Matrix](docs/confusion_matrix.png) | ![Test Set PR Curve](docs/PR_curve.png) | ![Test Set F1 Curve](docs/F1_curve.png) |

![8 Failure Case Studies (Ground Truth vs. Prediction)](docs/failure_analysis_grid_8.jpg)

---

## Checkpoint 5: Real-Time Webcam & Video Detection

Implemented in [`src/detect_realtime.py`](src/detect_realtime.py) and benchmarked in [`scripts/benchmark_realtime.py`](scripts/benchmark_realtime.py) (full report in [`docs/realtime_detection.md`](docs/realtime_detection.md)).

| Hardware | Model | Input Type & Source | Resolution | `imgsz` | Conf | **Headline End-to-End FPS** | Model-Only Inference FPS (`ms/frame`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Apple M4 (`MPS` GPU)** | **`YOLOv8s` (`models/best.pt`)** | **Video 1 (`sample_construction_video.mp4` + MP4 write)** | `640 × 640` | `640` | `0.35` | **`25.42 FPS`** | `29.72 FPS` (`33.65 ms`) |
| **Apple M4 (`MPS` GPU)** | **`YOLOv8s` (`models/best.pt`)** | **Video 2 (`sample_field_inspection_video.mp4` + MP4 write)** | `800 × 600` | `640` | `0.35` | **`29.26 FPS`** | `35.05 FPS` (`28.53 ms`) |
| **Apple M4 (`MPS` GPU)** | `YOLOv8n` (`Baseline`) | Video 1 (no disk MP4 write) | `640 × 640` | `640` | `0.35` | **`52.87 FPS`** | `62.27 FPS` (`16.06 ms`) |
| **Apple M4 (`CPU-Only`)** | `YOLOv8s` (`models/best.pt`) | Video 1 (CPU sanity check) | `640 × 640` | `640` | `0.35` | **`10.64 FPS`** | `10.75 FPS` (`93.06 ms`) |

![6 Hard Conditions Real-Time Verification Grid](docs/realtime_conditions_grid.jpg)

---

## Checkpoint 6: Multi-Frame Violation Logic, Evidence Snapshots & System Evaluation

Implemented in standalone module [`src/violation_logic.py`](src/violation_logic.py), called from [`src/violation_monitor.py`](src/violation_monitor.py), and evaluated across a **5-video labelled test suite (`100.0s` / `1.67 minutes` total)** in [`scripts/evaluate_violation_logic.py`](scripts/evaluate_violation_logic.py) (full 9-point report in [`docs/violation_logic.md`](docs/violation_logic.md)).

### 1. Ground-Truth 5-Video Test Suite Results (`confirm_frames=8, cooldown_frames=45, conf=0.35`)

| Video | Scenario (`20.0s` each, `100.0s` total) | Expected Violations | Actual Alerts & Timestamps | Status |
| :---: | :--- | :---: | :--- | :---: |
| **Video 1** | Everyone wearing a helmet (+ 1-frame flicker at `0:09.0`) | **`0`** | **`0` alerts** | `PASS` |
| **Video 2** | Workers without helmets for a continuous 15s stretch (`0:03–0:18`) | **`1`** (at `~0:03.8`) | **`1` alert at `0:03.8`** (`Frame 38`, no repeated spam) | `PASS` |
| **Video 3** | Takes helmet off (`0:02–0:08`), puts back on (`0:08–0:13`), takes off again (`0:13–0:19`) | **`2`** (at `~0:02.8`, `~0:13.8`) | **`2` alerts at `0:02.8` & `0:13.8`** (quiet while helmet is on) | `PASS` |
| **Video 4** | Multi-person mixed crew across two intervals (`0:02–0:08` & `0:13–0:19`) | **`2`** (at `~0:02.8`, `~0:13.8`) | **`2` alerts at `0:02.8` & `0:13.8`** | `PASS` |
| **Video 5** | Person without helmet walking past quickly (`6` frames = `0.6s` at `0:09.0`) | **`0`** (`6f < 8f`) | **`0` alerts** (brief walk-past filtered out) | `PASS` |

### 2. Violation System Accuracy & Consecutive-Frame Threshold Trade-Off (`1` vs. `5` vs. `8` vs. `15` Frames)

| Threshold (`confirm_frames`) | Window @ `30 FPS` (`10 FPS`) | Conf | True Alerts (`/ 5`) | Missed Violations | False Alarms | **Violation Recall** | **Violation Precision** | **False Alarms / Min** | Why Chosen / Trade-Off |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`1` frame** *(Naive)* | `0.03s` (`0.10s`) | `0.35` | `5` | `0` | `2` | `100.0%` | `71.43%` | `1.20 / min` | Triggers false alarms on 1-frame glare flickers (Video 1) and quick walk-pasts (Video 5). |
| **`5` frames** | `0.17s` (`0.50s`) | `0.35` | `5` | `0` | `1` | `100.0%` | `83.33%` | `0.60 / min` | Suppresses 1-frame flicker, but still false-alarms on the 6-frame quick walk-past (Video 5). |
| **`8` frames (Selected)** | **`0.27s` (`0.80s`)** | **`0.35`** | **`5`** | **`0`** | **`0`** | **`100.0%`** | **`100.0%`** | **`0.00 / min`** | **Selected Default**: sub-second reaction (`0.27s` @ `30 FPS`), `100%` recall (`5/5`), `0` false alarms. |
| **`15` frames** | `0.50s` (`1.50s`) | `0.35` | `5` | `0` | `0` | `100.0%` | `100.0%` | `0.00 / min` | Clean, but nearly doubles reaction latency (`1.50s` @ `10 FPS`) and risks occlusion drop-outs. |

![5 Confirmed Violation Evidence Photos Across the Test Suite](docs/violation_evidence_showcase.jpg)

### 3. Edge Cases & Known System Limitations
- **Caps, Hoods & Soft Hats**: Counted as `no_helmet` violations (`NO_HELMET`).
- **Same-Person Overlapping `helmet` + `no_helmet` Boxes**: Automatically deduplicated via `deduplicate_same_person_boxes()` (`IoU >= 0.45`) in [`src/violation_logic.py`](src/violation_logic.py), keeping only the higher-confidence prediction.
- **Partial Head Occlusion & Low Light**: Handled when `>= 40%` of the head is visible and `luma >= 65`; heavy occlusion (`> 60%`) or extreme darkness (`luma < 45`) can dip single-frame confidence below `0.35` and pause the streak.
- **No Multi-Object Person Re-ID Tracking**: Because the system tracks frame-level violation episodes rather than persistent individual IDs (e.g., ByteTrack/BoT-SORT), a bare-headed worker who leaves the camera view for several seconds and re-enters after the cooldown window expires is logged as a new violation episode.
