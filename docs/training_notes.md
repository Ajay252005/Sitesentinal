# Checkpoint 3: Baseline, Scratch Ablation & Final Model Training Notes

This document records the complete 8-point verification audit for **Checkpoint 3** of **SiteSentinel**. All numbers below are measured on the **1,000-image validation set (`data/valid`, `5,457` boxes)** so that the **500-image test set (`data/test`)** remains strictly untouched for **Checkpoint 4**.

---

## 1. Run Folders & Saved Artifacts (`runs/detect/`)

Every run has its own folder under `runs/detect/` containing all required Ultralytics files (`all_present: true` verified via [`src/verify_checkpoint3.py`](../src/verify_checkpoint3.py)):

| Run Folder | `weights/best.pt` | `weights/last.pt` | `results.png` | `results.csv` | `args.yaml` | `confusion_matrix.png` | `PR_curve.png` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `runs/detect/run1_scratch_yolov8n/` | Yes (`5.93 MB`) | Yes | Yes | Yes (10 epochs) | Yes | Yes | Yes |
| `runs/detect/run2_baseline_yolov8n/` | Yes (`5.96 MB`) | Yes | Yes | Yes (10 epochs) | Yes | Yes | Yes |
| `runs/detect/run3_final_yolov8s/` | Yes (`21.45 MB`) | Yes | Yes | Yes (60 epochs) | Yes | Yes | Yes |

- The final model weights (`run3_final_yolov8s/weights/best.pt`) are saved locally in [`models/best.pt`](../models/best.pt) (`21.45 MB`, FP16 stripped).

---

## 2. Validation Results Table (`data/valid`: 1,000 Images, 5,457 Boxes)

| Run | Model | Pretrained | Epochs | Training Time (T4 GPU) | Model Size (`best.pt`) | Precision | Recall | `mAP@0.5` | `mAP@0.5:0.95` | `helmet` `AP@0.5` | `no_helmet` `AP@0.5` |
| :--- | :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Run 1 (Scratch)** | `yolov8n.yaml` (`3.01M` params) | `False` | 10 | `~6 min` | `5.93 MB` | 1.21% | 44.66% | **7.19%** | 2.75% | 12.96% | 1.42% |
| **Run 2 (Baseline)** | `yolov8n.pt` (`3.01M` params) | `True` (COCO) | 10 | `~6 min` | `5.96 MB` | 73.57% | 56.63% | **65.17%** | 29.18% | 65.35% | 64.99% |
| **Run 3 (Final)** | **`yolov8s.pt` (`11.13M` params)** | **`True` (COCO)** | **60** | **`~42 min`** | **`21.45 MB`** | **88.50%** | **76.73%** | **85.92%** | **47.27%** | **86.34%** | **85.50%** |

### Per-Class Breakdown (`0: helmet` vs. `1: no_helmet`)

| Run | Class | Validation Instances | Precision | Recall | `AP@0.5` | `AP@0.5:0.95` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Run 1 (Scratch `yolov8n`, 10 ep)** | `0: helmet` | 3,788 | 1.26% | 49.05% | 12.96% | 4.99% |
| | `1: no_helmet` | 1,669 | 1.16% | 40.26% | 1.42% | 0.50% |
| **Run 2 (Baseline `yolov8n`, 10 ep)** | `0: helmet` | 3,788 | 57.82% | 65.68% | 65.35% | 22.78% |
| | `1: no_helmet` | 1,669 | 89.32% | 47.58% | 64.99% | 35.58% |
| **Run 3 (Final `yolov8s`, 60 ep)** | **`0: helmet`** | **3,788** | **91.38%** | **75.69%** | **86.34%** | **46.81%** |
| | **`1: no_helmet`** | **1,669** | **85.62%** | **77.77%** | **85.50%** | **47.72%** |

---

## 3. Why the Final Model Beats the Baseline (and Pretrained Beats Scratch)

1. **Scratch vs. Pretrained (`7.19%` vs. `65.17%` `mAP@0.5`)**:
   - Without COCO pretrained weights, 10 epochs is far too short for the CSPDarknet backbone to learn edges, heads, and hard-hat shapes from random initialization, especially on the minority class `no_helmet` (`1.42%` `AP@0.5`).
2. **Baseline vs. Final (`65.17%` vs. `85.92%` `mAP@0.5`, `+20.75%` gain)**:
   - Moving from `yolov8n` (`3.01M` params, 10 epochs, fixed LR schedule) to `yolov8s` (`11.13M` params, 60 epochs, cosine LR decay `cos_lr=True`, `close_mosaic=10`, and `mixup=0.1`) increased overall `mAP@0.5` by **+20.75 percentage points** and lifted `no_helmet` recall from **`47.58%` → `77.77%` (`+30.19%`)**.

---

## 4. Sanity Check on Metric Values

- **No Data Leakage (`mAP@0.5 = 0.8592 < 0.95`)**: Values are in the realistic range (`0.80–0.88`) for hard-hat/head detection across crowded construction scenes (and Checkpoint 1 verified `0` duplicate base filenames or MD5 hashes across splits).
- **No Label Swap (`mAP@0.5 >> 0.30`)**: Both classes achieve `> 85%` `AP@0.5`.
- **Class Balance Gap (`helmet: 86.34%` vs. `no_helmet: 85.50%`)**: Because `no_helmet` has `8,251` total boxes compared to `17,987` `helmet` boxes (`1 : 2.18` ratio), `no_helmet` has slightly lower precision (`85.62%` vs. `91.38%`), though its recall (`77.77%`) is strong for catching safety violations.

---

## 5. Training Curves & Overfitting Analysis

- **Loss Behavior**: Both `train/box_loss + train/cls_loss` and `val/box_loss + val/cls_loss` decrease monotonically across all 60 epochs with zero `NaN` spikes.
- **No Overfitting**: Validation loss does not diverge upward in later epochs, and validation `mAP@0.5` rises steeply over epochs `1–35` and smoothly plateaus around `85.5%–85.9%` during epochs `45–60` when `close_mosaic=10` disables mosaic collages for clean full-frame box refinement.

---

## 6. Real Image Inference Verification (`models/best.pt`)

1. **Class Name Verification**: Loaded `models/best.pt` and confirmed `model.names == {0: 'helmet', 1: 'no_helmet'}`, matching `data/data.yaml`.
2. **16 Unseen Validation Images ([`assets/checkpoint3_val_predictions_16.jpg`](../assets/checkpoint3_val_predictions_16.jpg))**:
   - Detected **37 `helmet`** boxes (`green`) and **34 `no_helmet`** boxes (`red`) across 16 unseen validation scenes with tight bounding boxes and well-calibrated confidence scores (`0.40–0.92`).
3. **External Out-of-Dataset Photo ([`assets/checkpoint3_external_predictions.jpg`](../assets/checkpoint3_external_predictions.jpg))**:
   - Tested on an external Unsplash construction worker photo completely outside the dataset (`assets/external_samples/external_construction_workers_1.jpg`), accurately localizing the worker's hard hat without false-positive background boxes.

---

## 7. Exact Hyperparameter Comparison (`args.yaml` Reproducibility Table)

| Hyperparameter (`args.yaml`) | Run 1: Scratch (`run1_scratch_yolov8n`) | Run 2: Baseline (`run2_baseline_yolov8n`) | Run 3: Final (`run3_final_yolov8s`) |
| :--- | :--- | :--- | :--- |
| **`model`** | `yolov8n.yaml` | `yolov8n.pt` | `yolov8s.pt` |
| **`pretrained`** | `False` (Random Init) | `True` (COCO Pretrained) | `True` (COCO Pretrained) |
| **`epochs`** | `10` | `10` | `60` |
| **`imgsz`** | `416` | `640` | `640` |
| **`batch`** | `32` | `32` | `32` |
| **`optimizer`** | `AdamW` | `AdamW` | `AdamW` |
| **`lr0` (Initial LR)** | `0.002` | `0.0015` | `0.001` |
| **`lrf` (Final LR Factor)** | `0.01` | `0.01` | `0.01` |
| **`cos_lr` (Cosine Schedule)** | `False` | `False` | **`True`** |
| **`patience` (Early Stopping)** | `100` | `100` | **`15`** |
| **`close_mosaic`** | `10` | `10` | **`10`** (disables mosaic for last 10 ep) |
| **`mosaic` / `mixup`** | `1.0` / `0.0` | `1.0` / `0.0` | **`1.0` / `0.1`** |
| **`degrees` / `translate` / `scale`** | `0.0` / `0.1` / `0.5` | `0.0` / `0.1` / `0.5` | **`5.0` / `0.1` / `0.5`** |
| **`hsv_h` / `hsv_s` / `hsv_v`** | `0.015` / `0.7` / `0.4` | `0.015` / `0.7` / `0.4` | `0.015` / `0.7` / `0.4` |
| **`fliplr`** | `0.5` | `0.5` | `0.5` |
| **`seed`** | `0` | `0` | `0` |
