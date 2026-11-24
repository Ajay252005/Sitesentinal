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
│   ├── README.md                            # Dataset folder documentation
│   ├── train/                               # 3,500 images + labels (70%)
│   ├── valid/                               # 1,000 images + labels (20%)
│   └── test/                                #   500 images + labels (10%)
├── models/                                  # Trained YOLOv8 checkpoints
│   ├── best.pt                              # Final fine-tuned YOLOv8s weights (Run 3)
│   └── README.md
├── src/                                     # Application & training source code
│   ├── __init__.py
│   ├── verify_env.py                        # GPU / MPS / CPU & dataset visibility checker
│   ├── smoke_test.py                        # End-to-end YOLOv8n training smoke test
│   └── train.py                             # CLI trainer (--mode scratch|baseline|final)
├── notebooks/                               # Google Colab notebooks
│   ├── SiteSentinel_Colab_Setup.ipynb       # Checkpoint 2: T4 GPU setup & smoke test
│   └── SiteSentinel_Colab_Training.ipynb    # Checkpoint 3: 3-run training & Drive export
├── scripts/                                 # Dataset build & experiment utilities
│   ├── build_and_audit_dataset.py
│   ├── explore_dataset.py
│   └── run_checkpoint3.py
├── docs/                                    # Documentation
│   └── colab_setup.md
├── assets/                                  # Visual inspection grids & training curves
│   ├── sample_grid_20.jpg
│   ├── checkpoint3_training_curves.png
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

Because vanilla COCO-pretrained `yolov8n.pt` does not contain a `helmet` or `no_helmet` class, our **Baseline** is a short 10-epoch training run (`Run 2`). We also conducted an ablation experiment training `yolov8n.yaml` **from scratch** without pretrained weights (`Run 1`, `pretrained=False`, 10 epochs) and trained our **Final Model** (`Run 3`, `yolov8s.pt`, 60 epochs with cosine learning rate scheduling and tuned augmentations).

### 3-Run Validation Comparison Table (`data/valid`: 1,000 Images, 5,457 Boxes)

| Run | Model & Config | Pretrained | Epochs | Overall Precision | Overall Recall | Overall `mAP@0.5` | Overall `mAP@0.5:0.95` | `helmet` `mAP@0.5` | `no_helmet` `mAP@0.5` |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Run 1 (Ablation)** | `yolov8n.yaml` (From Scratch) | `False` | 10 | 1.21% | 44.66% | **7.19%** | 2.75% | 12.96% | 1.42% |
| **Run 2 (Baseline)** | `yolov8n.pt` (Short Baseline) | `True` (COCO) | 10 | 73.57% | 56.63% | **65.17%** | 29.18% | 65.35% | 64.99% |
| **Run 3 (Final)** | **`yolov8s.pt` (Cosine LR + Aug)** | **`True` (COCO)** | **60** | **88.50%** | **76.73%** | **85.92%** | **47.27%** | **86.34%** | **85.50%** |

### Key Takeaways & Overfitting Analysis

1. **Pretrained Weights vs. Training From Scratch (`Run 2` vs. `Run 1`)**:
   - At 10 epochs, transfer learning from COCO pretrained weights (`Run 2`, `mAP@0.5 = 65.17%`) outperforms training `yolov8n.yaml` from random initialization (`Run 1`, `mAP@0.5 = 7.19%`) by **+57.98 percentage points** (`9.06×` higher `mAP@0.5`). Pretrained backbone features accelerate early convergence and drastically improve minority-class (`no_helmet`) localization.
2. **Baseline vs. Final Model (`Run 2` vs. `Run 3`)**:
   - Scaling from a 10-epoch `yolov8n` baseline to a 60-epoch `yolov8s` model with cosine learning rate scheduling (`cos_lr=True`), HSV color jitter, horizontal flip (`fliplr=0.5`), mosaic (`mosaic=1.0`, disabled for the final 10 epochs via `close_mosaic=10`), and light mixup (`mixup=0.1`) increased validation `mAP@0.5` from **`65.17%` → `85.92%` (`+20.75%`)** and `mAP@0.5:0.95` from **`29.18%` → `47.27%` (`+18.09%`)**.
   - Crucially, `no_helmet` recall rose from **`47.58%` → `77.77%` (`+30.19%`)** with **`85.62%` precision**, directly reducing missed safety violations.
3. **Overfitting Check**:
   - Both training loss (`box_loss + cls_loss`) and validation loss decrease smoothly across all 60 epochs without late-epoch validation loss spikes or validation `mAP` degradation. Disabling mosaic augmentation during the final 10 epochs (`close_mosaic=10`) and using `AdamW` weight decay (`0.0005`) with cosine LR decay stabilized fine-grained bounding-box regression.
4. **Saved Artifacts**:
   - **Final Model Weights**: Saved locally at `models/best.pt` (and in `runs/detect/run3_final_yolov8s/weights/best.pt`).
   - **Per-Run Curves & Plots**: `runs/detect/run1_scratch_yolov8n/`, `runs/detect/run2_baseline_yolov8n/`, and `runs/detect/run3_final_yolov8s/` (`results.png`, `results.csv`, `PR_curve.png`, `F1_curve.png`, `confusion_matrix.png`).
   - **Colab Training Notebook**: [`notebooks/SiteSentinel_Colab_Training.ipynb`](notebooks/SiteSentinel_Colab_Training.ipynb) & CLI trainer [`src/train.py`](src/train.py).

![Checkpoint 3 Training Curves & 3-Run mAP Comparison](assets/checkpoint3_training_curves.png)
