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
│   ├── checkpoint3_results.json             # 3-run validation mAP report
│   ├── checkpoint3_audit.json               # 8-point Checkpoint 3 verification audit
│   ├── checkpoint4_test_evaluation.json     # Held-out test set evaluation & failure analysis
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
│   └── evaluate_test.py                     # Checkpoint 4: Test set evaluation & failure analysis
├── notebooks/                               # Google Colab notebooks
│   ├── SiteSentinel_Colab_Setup.ipynb       # Checkpoint 2: T4 GPU setup & smoke test
│   └── SiteSentinel_Colab_Training.ipynb    # Checkpoint 3: 3-run training & Drive export
├── scripts/                                 # Dataset build & experiment utilities
│   ├── build_and_audit_dataset.py
│   ├── explore_dataset.py
│   └── run_checkpoint3.py
├── docs/                                    # Documentation & evaluation plots
│   ├── colab_setup.md
│   ├── training_notes.md
│   ├── evaluation_and_failure_analysis.md   # Full Checkpoint 4 evaluation & failure analysis
│   ├── confusion_matrix.png                 # Held-out test set confusion matrix
│   ├── confusion_matrix_normalized.png      # Normalized test set confusion matrix
│   ├── PR_curve.png                         # Held-out test set Precision-Recall curve
│   ├── F1_curve.png                         # Held-out test set F1-Confidence curve
│   ├── training_curves.png                  # Training loss & validation mAP curves
│   ├── failure_analysis_grid_8.jpg          # 8 failure case studies (GT vs. Prediction)
│   └── failure_examples/                    # Individual failure_01.jpg .. failure_08.jpg
├── assets/                                  # Visual inspection grids & training curves
│   ├── sample_grid_20.jpg
│   ├── checkpoint3_training_curves.png
│   ├── checkpoint3_val_predictions_16.jpg
│   ├── checkpoint3_external_predictions.jpg
│   └── failure_analysis_grid_8.jpg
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

All three models were evaluated on the **held-out 500-image Test Set (`data/test`, `2,555` ground-truth boxes: `1,715` `helmet` + `840` `no_helmet`)** via [`src/evaluate_test.py`](src/evaluate_test.py) (complete 8-point report in [`docs/evaluation_and_failure_analysis.md`](docs/evaluation_and_failure_analysis.md) and [`data/checkpoint4_test_evaluation.json`](data/checkpoint4_test_evaluation.json)).

### 1. Test Set Comparison Table: Scratch vs. Baseline vs. Final (`data/test`: 500 Unseen Images)

| Run | Model & Settings (`split=test`) | Pretrained | Epochs | Test Precision | Test Recall | Test F1 | Test `mAP@0.5` | Test `mAP@0.5:0.95` | `helmet` `AP@0.5` | `no_helmet` `AP@0.5` |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Run 1 (Scratch)** | `yolov8n.yaml` (`imgsz=416, batch=32, AdamW`) | `False` | 10 | 1.15% | 42.82% | 2.24% | **6.84%** | 2.47% | 12.82% | 0.85% |
| **Run 2 (Baseline)** | `yolov8n.pt` (`imgsz=640, batch=32, AdamW`) | `True` (COCO) | 10 | 71.05% | 57.10% | 63.32% | **64.57%** | 28.47% | 66.74% | 62.41% |
| **Run 3 (Final)** | **`yolov8s.pt` (`models/best.pt`, `imgsz=640, cos_lr=True`)** | **`True` (COCO)** | **60** | **87.23%** | **74.11%** | **80.14%** | **84.03%** | **45.75%** | **86.60%** | **81.45%** |

> **What changed between runs:** Run 1 trained `yolov8n` (`3.01M` params) from scratch (`pretrained=False`) for 10 epochs; Run 2 initialized `yolov8n` from COCO pretrained weights (`pretrained=True`) for 10 epochs (`+57.73%` `mAP@0.5`); and Run 3 scaled up to `yolov8s` (`11.13M` params) for 60 epochs with cosine LR scheduling (`cos_lr=True`), `close_mosaic=10`, and `mixup=0.1` (`+19.46%` `mAP@0.5` over the baseline). Test `mAP@0.5` (`84.03%`) closely matches validation `mAP@0.5` (`85.92%`, `-1.89%` gap), confirming zero split leakage.

### 2. Per-Class Test Set Metrics (`Run 3 Final YOLOv8s` on `data/test`)

| Class | Test Instances | Precision | Recall | F1-Score | `AP@0.5` | `AP@0.5:0.95` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`0: helmet`** | 1,715 | **89.58%** | **76.67%** | **82.62%** | **86.60%** | **46.89%** |
| **`1: no_helmet`** | 840 | **84.89%** | **71.55%** | **77.65%** | **81.45%** | **44.61%** |
| **All Classes (Mean)** | **2,555** | **87.23%** | **74.11%** | **80.14%** | **84.03%** | **45.75%** |

### 3. Test Set Confusion Matrix, PR Curve & F1 Threshold Behaviour

Saved in [`docs/confusion_matrix.png`](docs/confusion_matrix.png), [`docs/confusion_matrix_normalized.png`](docs/confusion_matrix_normalized.png), [`docs/PR_curve.png`](docs/PR_curve.png), and [`docs/F1_curve.png`](docs/F1_curve.png):

| Confusion Matrix (`docs/confusion_matrix.png`) | Precision-Recall Curve (`docs/PR_curve.png`) | F1-Confidence Curve (`docs/F1_curve.png`) |
| :---: | :---: | :---: |
| ![Test Set Confusion Matrix](docs/confusion_matrix.png) | ![Test Set PR Curve](docs/PR_curve.png) | ![Test Set F1 Curve](docs/F1_curve.png) |

- **Peak F1 Confidence Threshold (`docs/F1_curve.png`)**: Overall F1 peaks at **`0.80` (`80.14%`) at confidence threshold `conf = 0.296` (`~0.30`)**, with a flat high-F1 plateau (`>= 0.78`) across `conf ∈ [0.25, 0.42]`. We therefore use **`conf = 0.30–0.35`** as our default operating threshold.
- **Missed Violations (FN) vs. False Alarms (FP) on `no_helmet`**:
  - **True Violations Caught (TP)**: `620 / 840` (`73.81%`).
  - **Missed Violations (FN — most serious safety risk)**: `220 / 840` (`26.19%`) — `202` tiny distant/occluded heads missed as background + `18` bare heads wearing dark caps/hair misclassified as `helmet`.
  - **False Alarms (FP — erodes operator trust)**: `147` (`129` background objects + `18` shadowed helmets misclassified as `no_helmet`).
  - **Takeaway for Checkpoint 6**: Missed violations (`220` FN) outnumber false alarms (`147` FP) by `1.50 : 1`. Using a moderate confidence threshold (`conf = 0.30–0.35`) preserves high recall on real violations, while **consecutive-frame confirmation** eliminates transient 1–2 frame false alarms.

---

### 4. Failure Analysis (50 Test Images Audited & 8 Failure Case Studies)

Across **50 inspected test images**, **21 images (`42%`) had perfect detections**, while **29 images (`58%`) contained at least one error**, grouped into four categories:

1. **Distant / Tiny or Crowded & Occluded Workers (`15 / 29` error images, `51.7%`)**: Biggest error source (`< 1%` frame area or `> 50%` occluded heads in crowds).
2. **Helmet Confused with Cap / Hair / Hood (`7 / 29` error images, `24.1%`)**: Rounded dark caps, hoods, or high-contrast hair swapping between `helmet` and `no_helmet`.
3. **Unusual Helmet Colors, Close-Up Side Angles, or Border Cutoffs (`5 / 29` error images, `17.2%`)**: Steep close-up side profiles of dark maroon/black helmets or heads cropped at the frame border.
4. **Dark, Underexposed, or High-Glare Lighting (`2 / 29` error images, `6.9%`)**: Very dark scenes (`mean luminance < 85`) or nighttime spotlight glare.

![8 Failure Case Studies (Ground Truth vs. Prediction)](docs/failure_analysis_grid_8.jpg)

| Case | Screenshot | Failure Mode & What Happened | Why It Failed | What Would Help |
| :---: | :--- | :--- | :--- | :--- |
| **1** | [`failure_01.jpg`](docs/failure_examples/failure_01.jpg) | **Crowded Group (`000091_jpg`, FN)**: `3 / 9` `no_helmet` heads detected; `6` smaller/border heads missed. | Distant heads (`< 1%` frame area) and dense crowd overlap fall below YOLOv8s stride-8 feature resolution. | Train/infer at `imgsz=960` or use **SAHI** sliced inference for wide-angle CCTV cameras. |
| **2** | [`failure_02.jpg`](docs/failure_examples/failure_02.jpg) | **Extreme Distance (`000481_jpg`, FN)**: `8` tiny workers (`< 12 px`) along a distant railway trench missed. | At `416×416` native image resolution, heads `100+` meters away occupy `< 10×10` pixels with minimal texture. | Add a **YOLOv8-P2** small-object detection head (`stride 4`) and crop monitoring zones to active work areas. |
| **3** | [`failure_03.jpg`](docs/failure_examples/failure_03.jpg) | **Cap / Hair Silhouette (`000540_jpg`, FN Class Swap)**: `2` bare-headed people misclassified as `helmet` (`H 0.42`, `H 0.33`). | Rounded dark hair/cap contours against a bright wall mimic a hard-hat dome at low confidence. | Add hard-negative training crops of baseball caps, beanies, and hoods labeled explicitly as `no_helmet`. |
| **4** | [`failure_04.jpg`](docs/failure_examples/failure_04.jpg) | **Bright Glare in Lineup (`000991_jpg`, FP Class Swap)**: `11 / 13` helmets detected; `1` falsely swapped to `no_helmet` (`NH 0.37`). | Strong overhead glare (`luma = 163.4`) and face shadow obscure one helmet's brim, triggering a single-frame false alarm. | Require **multi-frame consecutive violation confirmation** (Checkpoint 6) so single-frame glare swaps never trigger false alerts. |
| **5** | [`failure_05.jpg`](docs/failure_examples/failure_05.jpg) | **Dark Industrial Interior (`000074_jpg`, FN)**: `1` dark blue helmet in a dim plant (`luma = 78.9`) missed. | Dark blue helmet blends into the dark steel rafters behind the worker, dropping confidence below `0.30`. | Apply **CLAHE** adaptive histogram equalization on low-light frames (`luma < 85`). |
| **6** | [`failure_06.jpg`](docs/failure_examples/failure_06.jpg) | **Nighttime Shadow & Glare (`000273_jpg`, FN)**: `2` blue helmets at night (`luma = 38.6`) under harsh spotlighting missed. | Extreme nighttime darkness combined with localized spotlight reflection washes out helmet boundaries. | Add synthetic low-light/gamma and specular glare augmentation during training. |
| **7** | [`failure_07.jpg`](docs/failure_examples/failure_07.jpg) | **Scaffolding Occlusion (`000012_jpg`, FN)**: `4 / 6` yellow helmets detected; `2` distant helmets behind scaffolding pipes missed. | Horizontal scaffolding bars bisect the two background helmets (`> 50%` occlusion). | Train with **Random Erasing / GridMask** occlusion augmentation to improve partial-object recall. |
| **8** | [`failure_08.jpg`](docs/failure_examples/failure_08.jpg) | **Close-Up Dark Red Helmet + Edge Cutoff (`000013_jpg`, FN + FP)**: Close-up shadowed maroon helmet missed (`FN`); bottom border artifact produces `0.30` `FP`. | Steep close-up side profile in dark maroon is underrepresented, and reflection border padding creates a curved edge artifact. | Add close-up side-profile hard-hat crops in dark colors and gate detections by minimum box size. |
