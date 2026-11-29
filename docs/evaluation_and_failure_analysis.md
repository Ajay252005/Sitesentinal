# Held-Out Test Set Evaluation & Failure Analysis

All metrics in this report are evaluated on the held-out 500-image test split (`data/test`, 2,555 ground-truth boxes: 1,715 `helmet` and 840 `no_helmet`), which was not used during training or hyperparameter selection.

---

## 1. Test Set Comparison (`data/test`)

| Run | Model & Settings (`split=test`) | Pretrained | Epochs | Precision | Recall | F1-Score | mAP@0.5 | mAP@0.5:0.95 | `helmet` AP@0.5 | `no_helmet` AP@0.5 |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Run 1 (Scratch)** | `yolov8n.yaml` (`imgsz=416`, `batch=32`, AdamW) | No | 10 | 1.15% | 42.82% | 2.24% | **6.84%** | 2.47% | 12.82% | 0.85% |
| **Run 2 (Baseline)** | `yolov8n.pt` (`imgsz=640`, `batch=32`, AdamW) | Yes (COCO) | 10 | 71.05% | 57.10% | 63.32% | **64.57%** | 28.47% | 66.74% | 62.41% |
| **Run 3 (Final)** | **`yolov8s.pt` (`models/best.pt`, `imgsz=640`, `cos_lr=True`)** | **Yes (COCO)** | **60** | **87.23%** | **74.11%** | **80.14%** | **84.03%** | **45.75%** | **86.60%** | **81.45%** |

### Per-Class Test Breakdown (`data/test`: 500 Images)

| Run | Class | Ground-Truth Boxes | Precision | Recall | F1-Score | AP@0.5 | AP@0.5:0.95 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Run 1 (Scratch `yolov8n`, 10 ep)** | `0: helmet` | 1,715 | 1.28% | 52.42% | 2.49% | 12.82% | 4.64% |
| | `1: no_helmet` | 840 | 1.02% | 33.21% | 1.99% | 0.85% | 0.30% |
| | *Overall Mean* | *2,555* | *1.15%* | *42.82%* | *2.24%* | *6.84%* | *2.47%* |
| **Run 2 (Baseline `yolov8n`, 10 ep)** | `0: helmet` | 1,715 | 55.95% | 69.04% | 61.81% | 66.74% | 23.41% |
| | `1: no_helmet` | 840 | 86.15% | 45.16% | 59.26% | 62.41% | 33.52% |
| | *Overall Mean* | *2,555* | *71.05%* | *57.10%* | *63.32%* | *64.57%* | *28.47%* |
| **Run 3 (Final `yolov8s`, 60 ep)** | **`0: helmet`** | **1,715** | **89.58%** | **76.67%** | **82.62%** | **86.60%** | **46.89%** |
| | **`1: no_helmet`** | **840** | **84.89%** | **71.55%** | **77.65%** | **81.45%** | **44.61%** |
| | **Overall Mean** | **2,555** | **87.23%** | **74.11%** | **80.14%** | **84.03%** | **45.75%** |

### Validation vs. Test Generalization

| Split | Images | Boxes | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | `helmet` AP@0.5 | `no_helmet` AP@0.5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Validation (`data/valid`)** | 1,000 | 5,457 | 88.50% | 76.73% | 85.92% | 47.27% | 86.34% | 85.50% |
| **Test (`data/test`)** | 500 | 2,555 | **87.23%** | **74.11%** | **84.03%** | **45.75%** | **86.60%** | **81.45%** |
| **Difference (Test - Val)** | - | - | -1.27% | -2.62% | **-1.89%** | -1.52% | +0.26% | -4.05% |

Test mAP@0.5 (84.03%) is within 1.89 percentage points of validation mAP@0.5 (85.92%), confirming that the model generalizes well to unseen images.

---

## 2. Evaluation Plots

- **Confusion Matrix (Counts & Normalized):** [`docs/confusion_matrix.png`](confusion_matrix.png) and [`docs/confusion_matrix_normalized.png`](confusion_matrix_normalized.png)
- **Precision-Recall Curve:** [`docs/PR_curve.png`](PR_curve.png)
- **F1-Confidence Curve:** [`docs/F1_curve.png`](F1_curve.png)
- **Training Loss & mAP Curves:** [`docs/training_curves.png`](training_curves.png)

| Confusion Matrix (`docs/confusion_matrix.png`) | Normalized Confusion Matrix (`docs/confusion_matrix_normalized.png`) |
| :---: | :---: |
| ![Test Set Confusion Matrix](confusion_matrix.png) | ![Test Set Normalized Confusion Matrix](confusion_matrix_normalized.png) |

| Precision-Recall Curve (`docs/PR_curve.png`) | F1-Confidence Curve (`docs/F1_curve.png`) |
| :---: | :---: |
| ![Test Set PR Curve](PR_curve.png) | ![Test Set F1 Curve](F1_curve.png) |

---

## 3. Error Breakdown: Missed Violations vs. False Alarms

From the test set confusion matrix at `conf=0.25` (1,715 true `helmet` boxes and 840 true `no_helmet` boxes):

| Outcome on `no_helmet` (Violation Class) | Count on Test Set | Rate | Notes |
| :--- | :---: | :---: | :--- |
| **True Positives (Caught Violations)** | 620 / 840 | 73.81% | Bare-headed workers properly localized and classified as `no_helmet`. |
| **Missed Violations (False Negatives)** | 220 / 840 | 26.19% | 202 missed as background (distant tiny heads or crowd occlusion) + 18 misclassified as `helmet`. |
| **False Alarms (False Positives)** | 147 | 19.17% of `no_helmet` predictions | 129 background regions flagged as `no_helmet` + 18 dark/shadowed helmets misclassified as `no_helmet`. |

Because most missed violations occur on distant or partially occluded heads, we operate at a moderate confidence threshold (`conf=0.30` to `0.35`) where F1 peaks, and rely on multi-frame confirmation (8 consecutive frames) in [`src/violation_logic.py`](../src/violation_logic.py) to filter out transient single-frame false positives.

---

## 4. Confidence Threshold Selection

From [`docs/F1_curve.png`](F1_curve.png):
- **Peak F1:** Overall F1 peaks at **0.80 (80.14%)** around `conf=0.30` (`helmet` F1 = 82.62%, `no_helmet` F1 = 77.65%).
- **Stable Plateau:** The F1 curve stays above 0.78 across `conf` between 0.25 and 0.42, then drops off above 0.55 as recall declines.
- **Operating Default (`conf=0.35`):** Balances recall on medium-distance workers with high precision when paired with 8-frame confirmation.

---

## 5. Failure Analysis (50-Image Audit & 8 Case Studies)

Inspecting predictions across 50 test images showed 21 images (42%) with exact detections and 29 images (58%) with at least one error:

| Failure Category | Affected Images (of 50) | Share of Errors | Cause | Mitigation |
| :--- | :---: | :---: | :--- | :--- |
| **1. Distant / Tiny or Occluded Workers** | 15 | 51.7% | Heads occupying < 1% of frame area (< 12x12 px) or > 50% occluded behind foreground workers fall below stride-8 resolution. | Train/infer at `imgsz=960` or use tiled SAHI inference. |
| **2. Helmet Confused with Cap / Hair** | 7 | 24.1% | Rounded caps, hoods, or dark hair against bright walls resemble a hard-hat contour. | Run candidate crops through the 3-class MobileNetV3 headgear verifier and add hard-negative crops. |
| **3. Steep Viewing Angle or Edge Cutoff** | 5 | 17.2% | Close-up side profiles of dark helmets or heads cropped at the image border lack context. | Add close-up side-profile hard-hat crops and use YOLOv8n-Pose head keypoint fallback. |
| **4. Low Light, Backlighting, or Glare** | 2 | 6.9% | Low scene luminance or harsh spotlight glare washes out helmet edges. | Apply CLAHE contrast normalization and low-light augmentation. |

### Visual Failure Examples (Ground Truth Left vs. Prediction Right)

Individual screenshots are in [`docs/failure_examples/`](failure_examples/) and combined below in [`docs/failure_analysis_grid_8.jpg`](failure_analysis_grid_8.jpg):

![8 Failure Case Studies](failure_analysis_grid_8.jpg)

| Case | File | Image & Error Type | Observation | Cause & Fix |
| :---: | :--- | :--- | :--- | :--- |
| **1** | [`failure_01.jpg`](failure_examples/failure_01.jpg) | `000091_jpg` (False Negative) | 9 `no_helmet` boxes in a dense crowd (3 detected, 6 small background heads missed). | Small background heads overlap in a crowd; higher inference resolution (`imgsz=960`) or SAHI tiling helps. |
| **2** | [`failure_02.jpg`](failure_examples/failure_02.jpg) | `000481_jpg` (False Negative) | 8 distant workers along a rail trench (4 `helmet`, 4 `no_helmet`); all 8 tiny boxes (< 12 px) missed. | Heads 100+ meters away are under 10x10 pixels; requires camera zoom or a stride-4 P2 detection head. |
| **3** | [`failure_03.jpg`](failure_examples/failure_03.jpg) | `000540_jpg` (Class Swap) | 9 bare-headed people; 2 foreground heads misclassified as `helmet` at low confidence (0.42, 0.33). | Rounded dark hair/cap silhouette against a bright wall; filtered by the secondary headgear verifier. |
| **4** | [`failure_04.jpg`](failure_examples/failure_04.jpg) | `000991_jpg` (Class Swap) | 13 workers wearing helmets; 11 detected as `helmet`, 1 swapped to `no_helmet` (0.37) under overhead glare. | Strong overhead glare obscures the helmet brim on a single frame; filtered out in video by 8-frame confirmation. |
| **5** | [`failure_05.jpg`](failure_examples/failure_05.jpg) | `000074_jpg` (Low Light FN) | 1 worker wearing a dark blue helmet inside a dim steel plant is missed. | Dark helmet blends into dark ceiling rafters; CLAHE preprocessing improves contrast. |
| **6** | [`failure_06.jpg`](failure_examples/failure_06.jpg) | `000273_jpg` (Night Glare FN) | 2 workers wearing blue helmets at night under harsh spotlighting are missed. | Extreme darkness plus spotlight glare; benefits from low-light training augmentation. |
| **7** | [`failure_07.jpg`](failure_examples/failure_07.jpg) | `000012_jpg` (Occlusion FN) | 6 workers in yellow helmets on scaffolding; 4 detected, 2 behind scaffolding bars missed. | Metal scaffolding pipes cross over > 50% of the two distant helmets; Random Erasing augmentation helps. |
| **8** | [`failure_08.jpg`](failure_examples/failure_08.jpg) | `000013_jpg` (Angle FN + Border FP) | Close-up side profile of a dark maroon helmet in shadow is missed, with a border artifact at the bottom edge. | Steep close-up angle in shadow; handled in live streams by YOLOv8n-Pose keypoint head localization. |
