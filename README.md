# SiteSentinel — Real-Time Construction Safety & Helmet Violation Monitor

**One-line description:** Real-time construction-site safety monitor that detects workers with and without helmets using fine-tuned **YOLOv8s (`84.03%` test `mAP@0.5`)**, confirms violations across **8 consecutive frames** to eliminate false alarms, and logs timestamped photo evidence and CSV records.

[![Live Demo on Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face%20Spaces-SiteSentinel%20Live%20Demo-yellow)](https://huggingface.co/spaces/ajayparmar/SiteSentinel)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)](requirements.txt)
[![YOLOv8s](https://img.shields.io/badge/Model-YOLOv8s%20%2B%20ONNX-green)](models/README.md)
[![Test mAP@0.5](https://img.shields.io/badge/Test%20mAP%400.5-84.03%25-brightgreen)](docs/evaluation_and_failure_analysis.md)

> **Live Demo & Local Launch:**
> - **Hugging Face Space:** [https://huggingface.co/spaces/ajayparmar/SiteSentinel](https://huggingface.co/spaces/ajayparmar/SiteSentinel) *(Deploy/update from this repo with `python3 scripts/deploy_hf_space.py`; on free CPU Spaces, **Video Upload** is the primary reliable mode and Live Webcam is a bonus mode.)*
> - **Run Locally in One Command:** `python3 app.py` → opens at `http://127.0.0.1:7860`

---

## Demo GIF

| Real-Time Detection & FPS HUD (`src/detect_realtime.py`) | Gradio Web App: Multi-Frame Violation Alerting (`app.py`) |
| :---: | :---: |
| ![SiteSentinel Real-Time Detection Demo](docs/realtime_demo.gif) | ![SiteSentinel Web App Video Run Demo](docs/webapp_video_run.gif) |

---

## Problem, Approach & Architecture

### Problem
Construction sites require continuous personal protective equipment (PPE) compliance, specifically hard-hat usage. Manual CCTV monitoring is error-prone, while naive single-frame object detectors trigger frequent false alarms whenever a worker briefly bends down, passes behind scaffolding, or experiences a 1-frame motion-blur/glare flicker.

### Approach
1. **Curated 2-Class Dataset (`5,000` images, `0` leakage):** We trained on a deduplicated `70 / 20 / 10` split (`3,500` Train / `1,000` Valid / `500` Test) containing `26,238` bounding boxes across two classes: `0: helmet` (`17,987` boxes) and `1: no_helmet` (`8,251` boxes).
2. **Transfer Learning & Capacity Scaling:** We compared a 10-epoch from-scratch `YOLOv8n` ablation (`6.84%` test `mAP@0.5`), a 10-epoch pretrained `YOLOv8n` baseline (`64.57%` test `mAP@0.5`), and a 60-epoch cosine-annealed `YOLOv8s` final detector (**`84.03%` test `mAP@0.5`**).
3. **Strict Headgear Verifier & Dynamic Pose Head Tracking:** To ensure non-helmet head coverings (turbans, baseball caps, mufflers/scarves, hoodies) are never misclassified as safety helmets—and to track close-up moving subjects on a live webcam—[`src/violation_logic.py`](src/violation_logic.py) combines YOLOv8s with **YOLOv8n-Pose (`models/yolov8n-pose.pt`)** and a resolution-equalized 3-class **MobileNetV3 Headgear Verifier (`models/headgear_verifier.pt`, `98.98%` validation accuracy)**.
4. **Temporal Multi-Frame Violation State Machine & 1-Second Live Webcam Scan:** Instead of alerting on a single frame, [`src/violation_logic.py`](src/violation_logic.py) resolves overlapping `helmet`/`no_helmet` boxes on the same head (`IoU >= 0.45`), requires **8 consecutive frames** (`~0.27s` at `30 FPS`) on video streams or a **1.0-second real-time scan cycle** on the live webcam to confirm a violation, latches the episode with a cooldown to prevent duplicate alert spam, and saves a timestamped JPEG (`violations/`) plus an append-only CSV record (`logs/violations.csv`).
5. **CPU & Edge Speed Optimization:** Exporting `models/best.pt` to **ONNX Runtime (`models/best.onnx`)**, lowering inference resolution to `imgsz=480`, and running YOLO on every 2nd frame (`skip=2`) boosts 2-thread CPU speed from **`8.62 FPS` to `30.45 FPS` (`3.53×` faster)** with only a `-0.22%` `mAP@0.5` difference and `100%` violation recall.

### System Architecture Diagram

```mermaid
flowchart LR
    subgraph Input["1. Video / Camera Input"]
        CAM["Site Camera / Webcam\nUploaded Video / Photo"]
    end

    subgraph Detector["2. YOLOv8s / ONNX Detector"]
        PRE["Frame Decode & Stride\n(imgsz 640 / 480, skip 1..3)"]
        YOLO["Fine-Tuned YOLOv8s\nbest.pt (GPU) / best.onnx (CPU)"]
        DEDUP["Same-Head IoU Dedup\n(IoU >= 0.45 conflict filter)"]
    end

    subgraph Logic["3. Multi-Frame Violation Engine"]
        STREAK["Consecutive Frame Counter\n(confirm_frames = 8)"]
        COOL["Episode Latch & Cooldown\n(cooldown_frames = 45,\nclear_frames = 4)"]
    end

    subgraph Output["4. Alert, Evidence & Web UI"]
        HUD["Red On-Screen Warning Banner\n& Live Telemetry Counters"]
        PHOTO["Timestamped Evidence Photo\n(violations/*.jpg)"]
        CSV["Append-Only CSV Log\n(logs/violations.csv)"]
    end

    CAM --> PRE --> YOLO --> DEDUP --> STREAK --> COOL
    COOL -->|"Violation Confirmed"| HUD
    COOL -->|"Save Frame"| PHOTO
    COOL -->|"Append Row"| CSV
```

---

## Results Table (Baseline vs. Final Model)

### Held-Out Test Set Evaluation (`data/test`: `500` Unseen Images, `2,555` Ground-Truth Boxes)

Evaluated on `split="test"` via [`src/evaluate_test.py`](src/evaluate_test.py) (full analysis in [`docs/evaluation_and_failure_analysis.md`](docs/evaluation_and_failure_analysis.md)):

| Run | Model & Configuration | Pretrained | Epochs | Model Size | Test Precision | Test Recall | Test F1 | **Test `mAP@0.5`** | **Test `mAP@0.5:0.95`** | `helmet` `AP@0.5` | `no_helmet` `AP@0.5` |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Run 1 (Scratch)** | `yolov8n.yaml` (`3.01M`, `imgsz=416`) | `False` | 10 | `5.93 MB` | 1.15% | 42.82% | 2.24% | **6.84%** | 2.47% | 12.82% | 0.85% |
| **Run 2 (Baseline)** | `yolov8n.pt` (`3.01M`, `imgsz=640`) | `True` (COCO) | 10 | `5.96 MB` | 71.05% | 57.10% | 63.32% | **64.57%** | 28.47% | 66.74% | 62.41% |
| **Run 3 (Final)** | **`yolov8s.pt` (`11.13M`, `imgsz=640, cos_lr`)** | **`True` (COCO)** | **60** | **`21.45 MB`** | **87.23%** | **74.11%** | **80.14%** | **84.03%** | **45.75%** | **86.60%** | **81.45%** |

* **Why Final beats Baseline by `+19.46%` `mAP@0.5` (`+17.28%` `mAP@0.5:0.95`):** Scaling from `YOLOv8n` (`3.01M` params, 10 epochs) to `YOLOv8s` (`11.13M` params, 60 epochs with cosine learning-rate decay and mosaic disable in the final 10 epochs) improved small-head feature extraction and tightened bounding-box regression, lifting `no_helmet` AP@0.5 by **`+19.04%`** (`62.41% → 81.45%`).
* **Validation vs. Test Consistency:** Validation `mAP@0.5` (`85.92%`, Checkpoint 3) and held-out Test `mAP@0.5` (`84.03%`, Checkpoint 4) are within **`1.89%`**, confirming zero data leakage and strong generalization.

| Test Confusion Matrix (`conf=0.25`) | Precision-Recall Curve (`mAP@0.5 = 84.03%`) | F1-Confidence Curve (`Peak F1 = 0.80`) |
| :---: | :---: | :---: |
| ![Confusion Matrix](docs/confusion_matrix.png) | ![PR Curve](docs/PR_curve.png) | ![F1 Curve](docs/F1_curve.png) |

---

## FPS Optimization Table (Before and After Each Change)

Benchmarked across `210` video frames with full end-to-end violation monitoring, HUD rendering, and MP4 encoding via [`scripts/benchmark_optimizations.py`](scripts/benchmark_optimizations.py) (full report in [`docs/optimization_and_deployment.md`](docs/optimization_and_deployment.md) and [`data/checkpoint8_optimization.json`](data/checkpoint8_optimization.json)):

| Optimization Step | Backend & Weights | `imgsz` | Frame Stride | **2-Thread CPU E2E FPS** *(HF Free Space Profile)* | **Speedup vs. Baseline** | **Apple M4 GPU (`mps`) E2E FPS** | Held-Out Test `mAP@0.5` | 5-Video Violation Recall (`Prec`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Baseline (Before Optimization)** | PyTorch (`best.pt`) | `640` | Every frame (`1`) | **`8.62 FPS`** (`114.1 ms`) | **`1.00×`** | **`27.38 FPS`** (`33.3 ms`) | `84.03%` | `100.0%` (`5/5`, `0` FA) |
| **2a. Reduce Input Size (`480`)** | PyTorch (`best.pt`) | `480` | Every frame (`1`) | **`19.27 FPS`** (`48.9 ms`) | **`2.24×`** | **`32.94 FPS`** (`27.3 ms`) | `83.81%` (`-0.22%`) | `100.0%` (`5/5`, `0` FA) |
| **2b. Reduce Input Size (`416`)** | PyTorch (`best.pt`) | `416` | Every frame (`1`) | **`25.93 FPS`** (`35.7 ms`) | **`3.01×`** | **`43.61 FPS`** (`19.8 ms`) | `82.16%` (`-1.87%`) | `100.0%` (`5/5`, `0` FA) |
| **2c. Reduce Input Size (`320`)** | PyTorch (`best.pt`) | `320` | Every frame (`1`) | **`33.38 FPS`** (`27.0 ms`) | **`3.87×`** | **`54.58 FPS`** (`15.3 ms`) | `77.85%` (`-6.18%`) | `80.0%` (`4/5`, `1` miss) |
| **3a. Detect Every 2nd Frame (`skip=2`)** | PyTorch (`best.pt`) | `640` | Every 2nd (`2`) | **`24.55 FPS`** (`75.5 ms/call`) | **`2.85×`** | **`52.90 FPS`** (`31.7 ms/call`) | `84.03%` | `100.0%` (`5/5`, `0` FA) |
| **3b. Detect Every 3rd Frame (`skip=3`)** | PyTorch (`best.pt`) | `640` | Every 3rd (`3`) | **`35.74 FPS`** (`75.1 ms/call`) | **`4.15×`** | **`73.39 FPS`** (`31.7 ms/call`) | `84.03%` | `100.0%` (`5/5`, `0` FA) |
| **4a. Export to ONNX (Dynamic Shape)** | ONNX Runtime (`best.onnx`) | `640` | Every frame (`1`) | **`9.86 FPS`** (`98.2 ms`) | **`1.14×`** | — *(CPU ONNX)* | `84.03%` (`0.00%` loss) | `100.0%` (`5/5`, `0` FA) |
| **4b. Export to ONNX (Static `640×640`)** | ONNX Runtime (`best_640_static.onnx`) | `640` | Every frame (`1`) | **`12.27 FPS`** (`78.1 ms`) | **`1.42×`** | — *(CPU ONNX)* | `84.03%` (`0.00%` loss) | `100.0%` (`5/5`, `0` FA) |
| **5a. Combined (`ONNX + 480 + skip=2`) ★ Default CPU** | **ONNX Runtime (`best.onnx`)** | **`480`** | **Every 2nd (`2`)** | **`30.45 FPS`** (`59.1 ms/call`) | **`3.53×`** | — *(CPU ONNX)* | **`83.81%` (`-0.22%`)** | **`100.0%` (`5/5`, `0` FA)** |
| **5b. Combined (`ONNX + 416 + skip=2`)** | ONNX Runtime (`best.onnx`) | `416` | Every 2nd (`2`) | **`37.75 FPS`** (`46.2 ms/call`) | **`4.38×`** | — *(CPU ONNX)* | `82.16%` (`-1.87%`) | `100.0%` (`5/5`, `0` FA) |
| **5c. Combined (`ONNX + 416 + skip=3`)** | ONNX Runtime (`best.onnx`) | `416` | Every 3rd (`3`) | **`48.22 FPS`** (`51.5 ms/call`) | **`5.59×`** | — *(CPU ONNX)* | `82.16%` (`-1.87%`) | `100.0%` (`5/5`, `0` FA) |

![Checkpoint 8 Optimization Benchmark Plot](docs/optimization_fps_comparison.png)

---

## Multi-Frame Violation Logic Evaluation (Checkpoint 6)

Evaluated across a **5-video labelled ground-truth suite (`100.0s` / `1,000` frames total, `5` real sustained violations)** via [`scripts/evaluate_violation_logic.py`](scripts/evaluate_violation_logic.py) (full report in [`docs/violation_logic.md`](docs/violation_logic.md)):

| Consecutive Frames (`confirm_frames`) | Window @ `30 FPS` (`10 FPS`) | True Alerts (`/ 5`) | Missed | False Alarms | **Violation Recall** | **Violation Precision** | **False Alarms / Min** | Behavior on Test Suite |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`1` frame** *(Naive)* | `0.03s` (`0.10s`) | `5` | `0` | `2` | `100.0%` | `71.43%` | `1.20 / min` | False-alarms on 1-frame glare flicker (Video 1) and brief walk-past (Video 5). |
| **`5` frames** | `0.17s` (`0.50s`) | `5` | `0` | `1` | `100.0%` | `83.33%` | `0.60 / min` | Filters 1-frame flicker, but still triggers on 6-frame walk-past (Video 5). |
| **`8` frames (Selected Default)** | **`0.27s` (`0.80s`)** | **`5`** | **`0`** | **`0`** | **`100.0%`** | **`100.0%`** | **`0.00 / min`** | **Catches all 5 real violations with 0 false alarms.** |
| **`15` frames** | `0.50s` (`1.50s`) | `5` | `0` | `0` | `100.0%` | `100.0%` | `0.00 / min` | Zero false alarms, but doubles reaction latency. |

![Confirmed Violation Evidence Snapshots](docs/violation_evidence_showcase.jpg)

---

## Failure Analysis

We audited predictions across **50 held-out test images** (`21` images with `100%` exact box-level match; `29` images containing at least one false negative or false positive) and grouped every error into 4 root-cause categories (full 8-case visual analysis in [`docs/evaluation_and_failure_analysis.md`](docs/evaluation_and_failure_analysis.md)):

| Error Category | Share of Audited Errors | Root Cause | Concrete Mitigation |
| :--- | :---: | :--- | :--- |
| **1. Distant / Tiny or Crowded Heads (`< 25×25 px`)** | **48.3%** (`14 / 29`) | At `imgsz=640`, worker heads beyond `25–30 m` occupy `< 16×16 px` (`2×2` cells on the `P3/8` stride map), dropping confidence below `0.35`. | Train/infer at `imgsz=960` or add a YOLOv8 `P2/4` high-resolution detection head or SAHI sliced inference for wide-angle CCTV feeds. |
| **2. Heavy Occlusion / Extreme Profiles (`> 60%` occluded)** | **24.1%** (`7 / 29`) | Scaffolding pipes, crane cables, or workers bending directly away hide both the crown and chin strap. | Add targeted occlusion/cutout augmentation and multi-frame tracklet smoothing (ByteTrack). |
| **3. Hard Hat vs. Soft Cap / Hood / Turban Confusion** | **17.2%** (`5 / 29`) | Bright yellow/white baseball caps, knit beanies, or hard hats worn over hoodies share color and dome curvature with helmets. | Add `300–500` hard-negative training crops of caps, beanies, hoods, and turbans labelled as `no_helmet`. |
| **4. Low Light, Motion Blur & High-Contrast Glare** | **10.3%** (`3 / 29`) | Underground/indoor shadows or specular floodlight glare wash out helmet rim edges. | Apply CLAHE contrast normalization and add low-light/night construction imagery. |

![8 Failure Case Studies (Ground Truth vs. Prediction)](docs/failure_analysis_grid_8.jpg)

---

## Setup and Run Instructions

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/ajayparmar/SiteSentinel.git
cd SiteSentinel
python3 -m venv .venv
source .venv/bin/activate

# For the Gradio web app or headless server/cloud deployment (uses opencv-python-headless + CPU torch + ONNX Runtime):
pip install -r requirements.txt

# Or for full local development (training, ONNX export, and desktop OpenCV GUI window with --show):
pip install -r requirements-dev.txt
```

### 2. Export ONNX Model & Launch the Web App

```bash
# Export models/best.pt -> models/best.onnx (already supported automatically on CPU)
python3 scripts/export_onnx.py --dynamic-only

# Start the 3-mode Gradio web app (Image Upload, Video Upload, Live Webcam)
python3 app.py --port 7860
```

Then open **`http://127.0.0.1:7860`** in your browser:

| Mode 1: Image Upload & Sidebar Telemetry | Mode 2: Video Upload & Multi-Frame Violation Log |
| :---: | :---: |
| ![Web App Image Mode](docs/webapp_image_mode.jpg) | ![Web App Video Mode](docs/webapp_video_mode.jpg) |

### 3. Run Real-Time CLI Scripts (`detect_realtime.py` & `violation_monitor.py`)

```bash
# Real-time webcam or video detection with live FPS HUD (supports .pt or .onnx, --imgsz, and --skip):
python3 src/detect_realtime.py --source assets/sample_construction_video.mp4 --model models/best.onnx --imgsz 480 --skip 2 --save-video runs/out.mp4

# Multi-frame violation monitor (8-frame confirmation, 45-frame cooldown, saves photos to violations/ and rows to logs/violations.csv):
python3 src/violation_monitor.py --source assets/violation_test_set/video4_multi_person_mixed.mp4 --conf 0.35 --confirm-frames 8 --cooldown-frames 45
```

### 4. Reproduce Benchmarks & Verification Suites

```bash
# Checkpoint 4: Held-out test set evaluation (500 test images)
python3 src/evaluate_test.py

# Checkpoint 6: 5-video labelled violation logic & false-alarm evaluation
python3 scripts/evaluate_violation_logic.py

# Checkpoint 7: 9-point automated Gradio web app verification suite
python3 src/test_webapp.py

# Checkpoint 8: Before/after FPS optimization, accuracy & violation trade-off benchmark
python3 scripts/benchmark_optimizations.py all
```

### 5. Deploy to Hugging Face Spaces

```bash
hf auth login
python3 scripts/deploy_hf_space.py
```

---

## Limitations

1. **Single Daylight-Biased Dataset:** The model was trained on `5,000` images from the Hard Hat Workers dataset, which consists primarily of daytime and well-lit indoor construction sites. Accuracy degrades on night scenes, heavy rain/fog, or infrared CCTV feeds.
2. **Small / Distant Heads (`< 25×25 px`):** Workers more than `25–30 m` from a wide-angle camera occupy very few pixels, especially when `imgsz` is reduced below `480` (`imgsz=320` drops test `mAP@0.5` from `84.03%` to `77.85%`).
3. **Visually Similar Headgear:** Brightly colored baseball caps, hoods, or turbans can occasionally be misclassified as `helmet` (or vice versa at low confidence thresholds).
4. **Frame-Level Episode Tracking vs. Multi-Camera Re-ID:** The violation engine tracks consecutive `no_helmet` frames and applies same-head IoU deduplication (`IoU >= 0.45`) and a 45-frame cooldown, but does not assign persistent person IDs across long camera exits or multiple cameras.
5. **Free Hugging Face Space CPU Throughput:** Free Hugging Face Spaces run on `2 vCPU` without a GPU. Using our optimized `ONNX + imgsz=480 + skip=2` pipeline improves CPU speed by `3.53×`, making **Video Upload** the most reliable mode on free Spaces while **Live Webcam** remains a bonus mode subject to browser WebRTC/HTTP round-trip latency.

---

## Repository Structure & Documentation Index

```text
SiteSentinel/
├── app.py                                   # Root Gradio web app entrypoint (Hugging Face Spaces & local)
├── requirements.txt                         # Production/Spaces dependencies (opencv-python-headless, onnxruntime, cpu torch)
├── requirements-dev.txt                     # Local dev/training dependencies (GUI opencv, onnx exporter, roboflow)
├── packages.txt                             # Debian system packages for Hugging Face Spaces (libgl1, libglib2.0-0)
├── models/
│   ├── best.pt                              # Final fine-tuned YOLOv8s weights (21.45 MB, 84.03% test mAP@0.5)
│   └── README.md
├── src/
│   ├── app.py                               # 3-mode Gradio web app with ONNX/PyTorch auto-selection & speed controls
│   ├── violation_logic.py                   # Multi-frame confirmation, cooldown, IoU dedup, photo & CSV logger
│   ├── violation_monitor.py                 # CLI runner for multi-frame violation monitoring
│   ├── detect_realtime.py                   # Real-time webcam & video detector with E2E FPS HUD & frame skipping
│   ├── evaluate_test.py                     # Held-out test split (500 images) evaluator & failure analyzer
│   ├── train.py                             # YOLOv8 trainer (--mode scratch | baseline | final)
│   ├── test_webapp.py                       # 9-point automated web app test suite
│   ├── verify_checkpoint3.py                # 8-point Checkpoint 3 training audit
│   ├── smoke_test.py                        # 1-epoch pipeline smoke test
│   └── verify_env.py                        # Hardware & dataset environment verifier
├── scripts/
│   ├── export_onnx.py                       # Exports models/best.pt -> models/best.onnx (dynamic) & static ONNX
│   ├── benchmark_optimizations.py           # Checkpoint 8 before/after FPS, mAP & violation benchmark suite
│   ├── deploy_hf_space.py                   # Stages & deploys the Gradio Space to Hugging Face
│   ├── evaluate_violation_logic.py          # Checkpoint 6 5-video violation benchmark & threshold ablation
│   ├── benchmark_realtime.py                # Checkpoint 5 2-video, 6-condition & stability benchmark
│   └── build_and_audit_dataset.py           # Checkpoint 1 10-point dataset builder & leakage auditor
├── notebooks/
│   ├── SiteSentinel_Colab_Setup.ipynb       # Checkpoint 2 Colab T4 setup & smoke test notebook
│   └── SiteSentinel_Colab_Training.ipynb    # Checkpoint 3 Colab T4 3-run training notebook
├── data/                                    # data.yaml + JSON verification reports for Checkpoints 1–8
└── docs/                                    # Detailed technical reports, plots, screenshots & demo GIFs
    ├── colab_setup.md                       # Checkpoint 2 report
    ├── training_notes.md                    # Checkpoint 3 report
    ├── evaluation_and_failure_analysis.md   # Checkpoint 4 report
    ├── realtime_detection.md                # Checkpoint 5 report
    ├── violation_logic.md                   # Checkpoint 6 report
    ├── webapp_guide.md                      # Checkpoint 7 report
    └── optimization_and_deployment.md       # Checkpoint 8 report
```
