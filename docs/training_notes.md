# Training Experiments & Validation Results

This document covers the three YOLOv8 training experiments (from-scratch ablation, pretrained baseline, and final tuned model). All metrics in this file are measured on the 1,000-image validation set (`data/valid`, 5,457 ground-truth boxes) so that the 500-image test set (`data/test`) remained untouched until final evaluation.

---

## 1. Run Artifacts (`runs/detect/`)

Each experiment saves its weights, curves, and configuration under `runs/detect/`:

| Run Folder | `weights/best.pt` | `weights/last.pt` | `results.png` | `results.csv` | `args.yaml` | `confusion_matrix.png` | `PR_curve.png` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `runs/detect/run1_scratch_yolov8n/` | Yes (5.93 MB) | Yes | Yes | Yes (10 epochs) | Yes | Yes | Yes |
| `runs/detect/run2_baseline_yolov8n/` | Yes (5.96 MB) | Yes | Yes | Yes (10 epochs) | Yes | Yes | Yes |
| `runs/detect/run3_final_yolov8s/` | Yes (21.45 MB) | Yes | Yes | Yes (60 epochs) | Yes | Yes | Yes |

The final detector weights (`run3_final_yolov8s/weights/best.pt`) are copied to [`models/best.pt`](../models/best.pt) (21.45 MB).

---

## 2. Validation Set Comparison (`data/valid`: 1,000 Images, 5,457 Boxes)

| Run | Model | Pretrained | Epochs | Training Time (T4) | Weights Size | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | `helmet` AP@0.5 | `no_helmet` AP@0.5 |
| :--- | :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Run 1 (Scratch)** | `yolov8n.yaml` (3.01M) | No | 10 | ~6 min | 5.93 MB | 1.21% | 44.66% | **7.19%** | 2.75% | 12.96% | 1.42% |
| **Run 2 (Baseline)** | `yolov8n.pt` (3.01M) | Yes (COCO) | 10 | ~6 min | 5.96 MB | 73.57% | 56.63% | **65.17%** | 29.18% | 65.35% | 64.99% |
| **Run 3 (Final)** | **`yolov8s.pt` (11.13M)** | **Yes (COCO)** | **60** | **~42 min** | **21.45 MB** | **88.50%** | **76.73%** | **85.92%** | **47.27%** | **86.34%** | **85.50%** |

### Per-Class Validation Breakdown

| Run | Class | Validation Boxes | Precision | Recall | AP@0.5 | AP@0.5:0.95 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Run 1 (Scratch `yolov8n`, 10 ep)** | `0: helmet` | 3,788 | 1.26% | 49.05% | 12.96% | 4.99% |
| | `1: no_helmet` | 1,669 | 1.16% | 40.26% | 1.42% | 0.50% |
| **Run 2 (Baseline `yolov8n`, 10 ep)** | `0: helmet` | 3,788 | 57.82% | 65.68% | 65.35% | 22.78% |
| | `1: no_helmet` | 1,669 | 89.32% | 47.58% | 64.99% | 35.58% |
| **Run 3 (Final `yolov8s`, 60 ep)** | **`0: helmet`** | **3,788** | **91.38%** | **75.69%** | **86.34%** | **46.81%** |
| | **`1: no_helmet`** | **1,669** | **85.62%** | **77.77%** | **85.50%** | **47.72%** |

---

## 3. Key Observations

1. **Scratch vs. Pretrained (7.19% vs. 65.17% mAP@0.5):**
   - Without COCO pretrained weights, 10 epochs is not enough for the backbone to learn basic visual features from random initialization, especially on the minority class `no_helmet` (1.42% AP@0.5).
2. **Baseline vs. Final (65.17% vs. 85.92% mAP@0.5, +20.75% gain):**
   - Scaling from `yolov8n` (3.01M params, 10 epochs) to `yolov8s` (11.13M params, 60 epochs, cosine learning rate schedule `cos_lr=True`, `close_mosaic=10`, and `mixup=0.1`) improved overall mAP@0.5 by 20.75 percentage points and raised `no_helmet` recall from 47.58% to 77.77%.
3. **Training Curve Stability:**
   - Training and validation box/classification losses decrease smoothly over all 60 epochs without NaN spikes or late-epoch validation divergence. Disabling mosaic augmentation in the final 10 epochs (`close_mosaic=10`) allows bounding-box regression to settle cleanly on uncropped images.

---

## 4. Sample Predictions

- **Validation Grid ([`assets/checkpoint3_val_predictions_16.jpg`](../assets/checkpoint3_val_predictions_16.jpg)):** Detects 37 `helmet` boxes and 34 `no_helmet` boxes across 16 validation images.
- **Out-of-Dataset Test ([`assets/checkpoint3_external_predictions.jpg`](../assets/checkpoint3_external_predictions.jpg)):** Tested on an external construction photo outside the dataset to confirm generalization.

---

## 5. Hyperparameter Configuration (`args.yaml`)

| Hyperparameter | Run 1: Scratch | Run 2: Baseline | Run 3: Final |
| :--- | :--- | :--- | :--- |
| `model` | `yolov8n.yaml` | `yolov8n.pt` | `yolov8s.pt` |
| `pretrained` | `False` | `True` (COCO) | `True` (COCO) |
| `epochs` | 10 | 10 | 60 |
| `imgsz` | 416 | 640 | 640 |
| `batch` | 32 | 32 | 32 |
| `optimizer` | AdamW | AdamW | AdamW |
| `lr0` | 0.002 | 0.0015 | 0.001 |
| `lrf` | 0.01 | 0.01 | 0.01 |
| `cos_lr` | `False` | `False` | `True` |
| `patience` | 100 | 100 | 15 |
| `close_mosaic` | 10 | 10 | 10 |
| `mosaic` / `mixup` | 1.0 / 0.0 | 1.0 / 0.0 | 1.0 / 0.1 |
| `degrees` / `translate` / `scale` | 0.0 / 0.1 / 0.5 | 0.0 / 0.1 / 0.5 | 5.0 / 0.1 / 0.5 |
| `hsv_h` / `hsv_s` / `hsv_v` | 0.015 / 0.7 / 0.4 | 0.015 / 0.7 / 0.4 | 0.015 / 0.7 / 0.4 |
| `fliplr` | 0.5 | 0.5 | 0.5 |
| `seed` | 0 | 0 | 0 |
