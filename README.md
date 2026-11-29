# SiteSentinel: Construction Helmet & PPE Violation Monitor

SiteSentinel is a real-time construction safety monitoring tool that detects workers with and without hard hats using a fine-tuned YOLOv8s detector (84.03% test mAP@0.5), confirms sustained violations over 8 consecutive frames to prevent false alarms, and logs timestamped photo snapshots alongside a CSV record.

[![Live Website](https://img.shields.io/badge/Live%20Website-SiteSentinel%2024%2F7%20Web%20App-brightgreen)](https://ajay252005.github.io/Sitesentinal/)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)](requirements.txt)
[![YOLOv8s](https://img.shields.io/badge/Model-YOLOv8s%20%2B%20ONNX-green)](models/README.md)
[![Test mAP@0.5](https://img.shields.io/badge/Test%20mAP%400.5-84.03%25-brightgreen)](docs/evaluation_and_failure_analysis.md)

**Quick Start:**
- **24/7 Live Web App:** [https://ajay252005.github.io/Sitesentinal/](https://ajay252005.github.io/Sitesentinal/) (runs YOLOv8s + Headgear Verifier + 8-frame violation engine directly in the browser via ONNX Runtime Web)
- **Local Gradio Web App:** `python3 app.py` (opens at `http://127.0.0.1:7860`)
- **Hugging Face Spaces Deployment:** Run `python3 scripts/deploy_hf_space.py` after logging in with `hf auth login`.

---

## Demo

| Real-Time Detection (`src/detect_realtime.py`) | Gradio Web App (`app.py`) |
| :---: | :---: |
| ![Real-Time Detection Demo](docs/realtime_demo.gif) | ![Web App Video Run Demo](docs/webapp_video_run.gif) |

---

## Overview & System Design

### Problem
Construction sites require continuous hard-hat compliance monitoring. Manual CCTV review is tedious and easy to miss, while naive single-frame object detectors trigger false alarms whenever a worker briefly bends down, walks behind scaffolding, or experiences a single frame of motion blur or lighting glare.

### Approach
1. **Deduplicated 2-Class Dataset (5,000 images):** Trained on a clean 70/20/10 split (3,500 train / 1,000 valid / 500 test) with 26,238 bounding boxes across two classes: `0: helmet` (17,987 boxes) and `1: no_helmet` (8,251 boxes).
2. **Model Progression:** We benchmarked a 10-epoch from-scratch YOLOv8n run (6.84% test mAP@0.5), a 10-epoch COCO-pretrained YOLOv8n baseline (64.57% test mAP@0.5), and a 60-epoch cosine-annealed YOLOv8s model (84.03% test mAP@0.5).
3. **Headgear Verification & Pose Tracking:** To prevent non-protective head coverings (turbans, baseball caps, scarves, hoodies) from being mistaken for hard hats, [`src/violation_logic.py`](src/violation_logic.py) pairs YOLOv8s with YOLOv8n-Pose (`models/yolov8n-pose.pt`) for close-up head localization and a 3-class MobileNetV3 headgear classifier (`models/headgear_verifier.pt`, 98.98% validation accuracy).
4. **Multi-Frame Confirmation & Cooldown:** Rather than alerting on every single frame, [`src/violation_logic.py`](src/violation_logic.py) deduplicates overlapping `helmet` and `no_helmet` boxes on the same head (IoU >= 0.45), waits for 8 consecutive violation frames (~0.27s at 30 FPS) on video or a 1-second scan cycle on live webcam before triggering an alert, applies a 45-frame cooldown, and saves an annotated JPEG to `violations/` plus a row in `logs/violations.csv`.
5. **CPU Inference Optimization:** Exporting `models/best.pt` to ONNX Runtime (`models/best.onnx`), running inference at `imgsz=480`, and detecting every 2nd frame (`skip=2`) raises 2-thread CPU throughput from 8.62 FPS to 30.45 FPS (3.53x faster) with only a 0.22% drop in mAP@0.5 and 100% violation recall across the test videos.

### Architecture

```mermaid
flowchart LR
    subgraph Input["1. Video / Camera Input"]
        CAM["Webcam / Site Camera\nUploaded Video or Photo"]
    end

    subgraph Detector["2. Detection & Verification"]
        PRE["Frame Decode & Stride\n(imgsz 640 / 480, skip 1..3)"]
        YOLO["YOLOv8s + Headgear Verifier\nbest.pt (GPU) / best.onnx (CPU)"]
        DEDUP["Same-Head IoU Filter\n(IoU >= 0.45)"]
    end

    subgraph Logic["3. Multi-Frame State Machine"]
        STREAK["Consecutive Frame Counter\n(confirm_frames = 8)"]
        COOL["Episode Latch & Cooldown\n(cooldown_frames = 45,\nclear_frames = 4)"]
    end

    subgraph Output["4. Alert, Evidence & Web UI"]
        HUD["On-Screen Warning Banner\n& Live Counters"]
        PHOTO["Evidence Snapshot\n(violations/*.jpg)"]
        CSV["CSV Violation Log\n(logs/violations.csv)"]
    end

    CAM --> PRE --> YOLO --> DEDUP --> STREAK --> COOL
    COOL -->|"Confirmed"| HUD
    COOL -->|"Save Frame"| PHOTO
    COOL -->|"Append Row"| CSV
```

---

## Model Evaluation (Held-Out Test Set)

Evaluated on the 500-image test split (`data/test`, 2,555 ground-truth boxes) via [`src/evaluate_test.py`](src/evaluate_test.py). Full notes are in [`docs/evaluation_and_failure_analysis.md`](docs/evaluation_and_failure_analysis.md).

| Run | Model & Config | Pretrained | Epochs | Weights Size | Precision | Recall | F1 | Test mAP@0.5 | Test mAP@0.5:0.95 | `helmet` AP@0.5 | `no_helmet` AP@0.5 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Scratch** | `yolov8n.yaml` (3.01M, `imgsz=416`) | No | 10 | 5.93 MB | 1.15% | 42.82% | 2.24% | 6.84% | 2.47% | 12.82% | 0.85% |
| **Baseline** | `yolov8n.pt` (3.01M, `imgsz=640`) | Yes (COCO) | 10 | 5.96 MB | 71.05% | 57.10% | 63.32% | 64.57% | 28.47% | 66.74% | 62.41% |
| **Final** | **`yolov8s.pt` (11.13M, `imgsz=640`, cosine LR)** | **Yes (COCO)** | **60** | **21.45 MB** | **87.23%** | **74.11%** | **80.14%** | **84.03%** | **45.75%** | **86.60%** | **81.45%** |

* **Baseline vs. Final (+19.46% mAP@0.5):** Moving from YOLOv8n (10 epochs) to YOLOv8s (60 epochs with cosine learning rate schedule and mosaic disabled for the final 10 epochs) improved small-head detection and lifted `no_helmet` AP@0.5 from 62.41% to 81.45%.
* **Validation vs. Test Generalization:** Validation mAP@0.5 (85.92%) and test mAP@0.5 (84.03%) are within 1.89 percentage points, showing consistent generalization across splits.

| Confusion Matrix (`conf=0.25`) | Precision-Recall Curve (mAP@0.5 = 84.03%) | F1-Confidence Curve (Peak F1 = 0.80) |
| :---: | :---: | :---: |
| ![Confusion Matrix](docs/confusion_matrix.png) | ![PR Curve](docs/PR_curve.png) | ![F1 Curve](docs/F1_curve.png) |

---

## Inference Speed Optimization

Benchmarked across 210 video frames (including frame decode, detection, violation state machine, HUD rendering, and MP4 encoding) using [`scripts/benchmark_optimizations.py`](scripts/benchmark_optimizations.py). Details are in [`docs/optimization_and_deployment.md`](docs/optimization_and_deployment.md).

| Configuration | Backend & Weights | `imgsz` | Stride | 2-Thread CPU E2E FPS | Speedup | Apple M4 GPU (`mps`) FPS | Test mAP@0.5 | 5-Video Violation Recall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | PyTorch (`best.pt`) | 640 | 1 | 8.62 FPS (114.1 ms) | 1.00x | 27.38 FPS (33.3 ms) | 84.03% | 100.0% (5/5, 0 FA) |
| **Input Size 480** | PyTorch (`best.pt`) | 480 | 1 | 19.27 FPS (48.9 ms) | 2.24x | 32.94 FPS (27.3 ms) | 83.81% (-0.22%) | 100.0% (5/5, 0 FA) |
| **Input Size 416** | PyTorch (`best.pt`) | 416 | 1 | 25.93 FPS (35.7 ms) | 3.01x | 43.61 FPS (19.8 ms) | 82.16% (-1.87%) | 100.0% (5/5, 0 FA) |
| **Input Size 320** | PyTorch (`best.pt`) | 320 | 1 | 33.38 FPS (27.0 ms) | 3.87x | 54.58 FPS (15.3 ms) | 77.85% (-6.18%) | 80.0% (4/5, 1 miss) |
| **Frame Stride 2** | PyTorch (`best.pt`) | 640 | 2 | 24.55 FPS (75.5 ms/call) | 2.85x | 52.90 FPS (31.7 ms/call) | 84.03% | 100.0% (5/5, 0 FA) |
| **Frame Stride 3** | PyTorch (`best.pt`) | 640 | 3 | 35.74 FPS (75.1 ms/call) | 4.15x | 73.39 FPS (31.7 ms/call) | 84.03% | 100.0% (5/5, 0 FA) |
| **ONNX Dynamic** | ONNX Runtime (`best.onnx`) | 640 | 1 | 9.86 FPS (98.2 ms) | 1.14x | CPU only | 84.03% | 100.0% (5/5, 0 FA) |
| **ONNX Static** | ONNX Runtime (`best_640_static.onnx`) | 640 | 1 | 12.27 FPS (78.1 ms) | 1.42x | CPU only | 84.03% | 100.0% (5/5, 0 FA) |
| **Combined (Default CPU)** | **ONNX Runtime (`best.onnx`)** | **480** | **2** | **30.45 FPS** (59.1 ms/call) | **3.53x** | CPU only | **83.81% (-0.22%)** | **100.0% (5/5, 0 FA)** |
| **Combined (Fast CPU)** | ONNX Runtime (`best.onnx`) | 416 | 2 | 37.75 FPS (46.2 ms/call) | 4.38x | CPU only | 82.16% (-1.87%) | 100.0% (5/5, 0 FA) |
| **Combined (Max FPS)** | ONNX Runtime (`best.onnx`) | 416 | 3 | 48.22 FPS (51.5 ms/call) | 5.59x | CPU only | 82.16% (-1.87%) | 100.0% (5/5, 0 FA) |

![Optimization Benchmark Plot](docs/optimization_fps_comparison.png)

---

## Multi-Frame Violation Logic

Evaluated on a 5-video test suite (100 seconds / 1,000 frames total, containing 5 sustained violations) via [`scripts/evaluate_violation_logic.py`](scripts/evaluate_violation_logic.py). Details are in [`docs/violation_logic.md`](docs/violation_logic.md).

| Consecutive Frames (`confirm_frames`) | Window @ 30 FPS (10 FPS) | True Alerts (/ 5) | Missed | False Alarms | Recall | Precision | False Alarms / Min | Behavior on Test Videos |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1 frame** | 0.03s (0.10s) | 5 | 0 | 2 | 100.0% | 71.43% | 1.20 / min | Triggers on 1-frame glare flicker (Video 1) and brief walk-past (Video 5). |
| **5 frames** | 0.17s (0.50s) | 5 | 0 | 1 | 100.0% | 83.33% | 0.60 / min | Filters 1-frame flicker, but triggers on 6-frame walk-past (Video 5). |
| **8 frames (Default)** | **0.27s (0.80s)** | **5** | **0** | **0** | **100.0%** | **100.0%** | **0.00 / min** | **Catches all 5 real violations with 0 false alarms.** |
| **15 frames** | 0.50s (1.50s) | 5 | 0 | 0 | 100.0% | 100.0% | 0.00 / min | Zero false alarms, but adds unnecessary reaction delay. |

![Confirmed Violation Evidence Snapshots](docs/violation_evidence_showcase.jpg)

---

## Failure Analysis

We audited predictions across 50 held-out test images (21 with exact box-level matches and 29 containing at least one false negative or false positive). Full visual examples are in [`docs/evaluation_and_failure_analysis.md`](docs/evaluation_and_failure_analysis.md):

| Error Category | Share of Errors | Root Cause | Mitigation |
| :--- | :---: | :--- | :--- |
| **1. Distant / Tiny Heads (< 25x25 px)** | 48.3% (14 / 29) | At `imgsz=640`, worker heads beyond 25-30 m occupy fewer than 16x16 pixels, dropping confidence below 0.35. | Train/infer at `imgsz=960` or use tiled SAHI inference for wide-angle feeds. |
| **2. Heavy Occlusion (> 60% covered)** | 24.1% (7 / 29) | Scaffolding pipes, crane cables, or workers bending away obscure the helmet dome. | Add cutout/occlusion augmentation and multi-frame tracklet smoothing. |
| **3. Hard Hat vs. Soft Cap / Hood / Turban** | 17.2% (5 / 29) | Yellow/white baseball caps, beanies, or hoods share color and dome curvature with helmets. | Pair detector crops with the 3-class MobileNetV3 headgear verifier and hard-negative training crops. |
| **4. Low Light & Glare** | 10.3% (3 / 29) | Dark indoor shadows or strong spotlight glare wash out helmet rim edges. | Apply CLAHE contrast enhancement and add low-light training samples. |

![Failure Case Studies (Ground Truth vs. Prediction)](docs/failure_analysis_grid_8.jpg)

---

## Setup & Usage

### 1. Clone and Install Dependencies

```bash
git clone https://github.com/Ajay252005/Sitesentinal.git
cd Sitesentinal
python3 -m venv .venv
source .venv/bin/activate

# Production / web app requirements (headless OpenCV + CPU PyTorch + ONNX Runtime):
pip install -r requirements.txt

# Or full local development requirements (desktop OpenCV window + training + ONNX export):
pip install -r requirements-dev.txt
```

### 2. Run the Gradio Web Application

```bash
# Optional: export models/best.pt to models/best.onnx for faster CPU inference
python3 scripts/export_onnx.py --dynamic-only

# Start the web application (Image Upload, Video Upload, Live Webcam)
python3 app.py --port 7860
```

Open `http://127.0.0.1:7860` in your browser:

| Photo Audit Mode | Video Stream Monitor Mode |
| :---: | :---: |
| ![Web App Image Mode](docs/webapp_image_mode.jpg) | ![Web App Video Mode](docs/webapp_video_mode.jpg) |

### 3. Run Command-Line Scripts

```bash
# Real-time webcam or video detection with live FPS overlay
python3 src/detect_realtime.py --source assets/sample_construction_video.mp4 --model models/best.pt --imgsz 480 --skip 2 --save-video runs/out.mp4

# Multi-frame violation monitor (saves snapshots to violations/ and logs to logs/violations.csv)
python3 src/violation_monitor.py --source assets/violation_test_set/video4_multi_person_mixed.mp4 --conf 0.35 --confirm-frames 8 --cooldown-frames 45
```

### 4. Run Evaluation & Benchmark Scripts

```bash
# Test set evaluation (500 test images)
python3 src/evaluate_test.py

# 5-video violation logic evaluation
python3 scripts/evaluate_violation_logic.py

# Web app integration tests
python3 src/test_webapp.py

# Speed and accuracy optimization benchmarks
python3 scripts/benchmark_optimizations.py all
```

---

## Limitations

1. **Lighting Bias:** The dataset mainly contains daytime and well-lit indoor construction sites. Accuracy drops in very dark scenes, heavy rain/fog, or infrared feeds.
2. **Distant Workers (< 25x25 px):** Workers more than 25-30 m from a wide-angle camera occupy very few pixels, particularly if `imgsz` is lowered below 480.
3. **Frame-Level Episode Tracking:** The violation monitor tracks consecutive `no_helmet` frames with IoU deduplication and a 45-frame cooldown, but does not perform persistent multi-camera person re-identification across long camera exits.
4. **CPU Cloud Hosting Throughput:** Free Hugging Face Spaces provide 2 vCPUs without a GPU. The ONNX + `imgsz=480` + `skip=2` profile runs video uploads reliably, while live webcam streaming depends on browser network latency.

---

## Repository Structure

```text
SiteSentinel/
├── app.py                                   # Gradio web app entrypoint
├── requirements.txt                         # Web app / cloud deployment dependencies
├── requirements-dev.txt                     # Local development & training dependencies
├── packages.txt                             # Debian system packages for cloud deployment
├── models/
│   ├── best.pt                              # Fine-tuned YOLOv8s weights (84.03% test mAP@0.5)
│   ├── headgear_verifier.pt                 # 3-class MobileNetV3 headgear verifier weights
│   ├── yolov8n-pose.pt                      # YOLOv8n-Pose weights for close-up head tracking
│   └── README.md
├── src/
│   ├── app.py                               # Gradio web interface (Photo, Video, Webcam modes)
│   ├── violation_logic.py                   # Multi-frame state machine, headgear verifier, CSV/photo logger
│   ├── violation_monitor.py                 # CLI runner for multi-frame violation monitoring
│   ├── detect_realtime.py                   # Real-time webcam and video detection script
│   ├── evaluate_test.py                     # Held-out test split evaluator and failure analysis
│   ├── train.py                             # YOLOv8 training script (--mode scratch | baseline | final)
│   ├── test_webapp.py                       # Automated web app test suite
│   ├── verify_checkpoint3.py                # Training run artifact and inference verifier
│   ├── smoke_test.py                        # 1-epoch training pipeline smoke test
│   └── verify_env.py                        # Hardware and dataset environment check
├── scripts/
│   ├── export_onnx.py                       # Exports models/best.pt to ONNX format
│   ├── benchmark_optimizations.py           # FPS and accuracy optimization benchmark
│   ├── deploy_hf_space.py                   # Deploys the Gradio app to Hugging Face Spaces
│   ├── evaluate_violation_logic.py          # 5-video violation threshold evaluation
│   ├── benchmark_realtime.py                # Real-time video and lighting condition benchmark
│   ├── train_headgear_verifier.py           # Trains the 3-class MobileNetV3 headgear classifier
│   └── build_and_audit_dataset.py           # Dataset split builder and duplicate check
├── notebooks/
│   ├── SiteSentinel_Colab_Setup.ipynb       # Google Colab setup and smoke test notebook
│   └── SiteSentinel_Colab_Training.ipynb    # Google Colab YOLOv8 training notebook
├── data/                                    # data.yaml and JSON evaluation reports
└── docs/
    ├── colab_setup.md                       # Colab environment setup notes
    ├── training_notes.md                    # Training runs and validation results
    ├── evaluation_and_failure_analysis.md   # Test set evaluation and failure case studies
    ├── realtime_detection.md                # Real-time FPS and condition benchmarks
    ├── violation_logic.md                   # Multi-frame violation logic evaluation
    ├── webapp_guide.md                      # Web application guide and test notes
    └── optimization_and_deployment.md       # ONNX optimization and deployment guide
```
