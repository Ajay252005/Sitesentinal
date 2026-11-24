# Checkpoint 4: Held-Out Test Set Evaluation & Failure Analysis

All metrics in this report are evaluated strictly on the **held-out 500-image Test Set (`data/test`, `2,555` ground-truth boxes: `1,715` `helmet` + `840` `no_helmet`)**, which was never used during training or hyperparameter selection.

---

## 1. Test Set Comparison Table: Scratch vs. Baseline vs. Final Model (`data/test`)

| Run | Model & Config | Pretrained | Epochs | Precision | Recall | F1-Score | `mAP@0.5` | `mAP@0.5:0.95` | `helmet` `AP@0.5` | `no_helmet` `AP@0.5` |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Run 1 (Scratch)** | `yolov8n.yaml` | `False` | 10 | 1.15% | 42.82% | 2.24% | **6.84%** | 2.47% | 12.82% | 0.85% |
| **Run 2 (Baseline)** | `yolov8n.pt` | `True` (COCO) | 10 | 71.05% | 57.10% | 63.32% | **64.57%** | 28.47% | 66.74% | 62.41% |
| **Run 3 (Final)** | **`yolov8s.pt` (`models/best.pt`)** | **`True` (COCO)** | **60** | **87.23%** | **74.11%** | **80.14%** | **84.03%** | **45.75%** | **86.60%** | **81.45%** |

### Per-Class Test Set Metrics across All 3 Runs (`data/test`: 500 Images)

| Run | Class | Ground-Truth Boxes | Precision | Recall | F1-Score | `AP@0.5` | `AP@0.5:0.95` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Run 1 (Scratch `yolov8n`, 10 ep)** | `0: helmet` | 1,715 | 1.28% | 52.42% | 2.49% | 12.82% | 4.64% |
| | `1: no_helmet` | 840 | 1.02% | 33.21% | 1.99% | 0.85% | 0.30% |
| **Run 2 (Baseline `yolov8n`, 10 ep)** | `0: helmet` | 1,715 | 55.95% | 69.04% | 61.81% | 66.74% | 23.41% |
| | `1: no_helmet` | 840 | 86.15% | 45.16% | 59.26% | 62.41% | 33.52% |
| **Run 3 (Final `yolov8s`, 60 ep)** | **`0: helmet`** | **1,715** | **89.58%** | **76.67%** | **82.62%** | **86.60%** | **46.89%** |
| | **`1: no_helmet`** | **840** | **84.89%** | **71.55%** | **77.65%** | **81.45%** | **44.61%** |

### Validation vs. Test Generalization Check (`Run 3 Final YOLOv8s`)

| Split | Images | Boxes | Precision | Recall | `mAP@0.5` | `mAP@0.5:0.95` | `helmet` `AP@0.5` | `no_helmet` `AP@0.5` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Validation (`data/valid`)** | 1,000 | 5,457 | 88.50% | 76.73% | 85.92% | 47.27% | 86.34% | 85.50% |
| **Test (`data/test`)** | 500 | 2,555 | **87.23%** | **74.11%** | **84.03%** | **45.75%** | **86.60%** | **81.45%** |
| **Generalization Gap** | — | — | `-1.27%` | `-2.62%` | **`-1.89%`** | `-1.52%` | `+0.26%` | `-4.05%` |

The test set `mAP@0.5` (`84.03%`) is within `1.89%` of the validation set `mAP@0.5` (`85.92%`), confirming strong generalization with no overfitting to the validation split.

---

## 2. Evaluation Plots Saved in `docs/`

- **Confusion Matrix (Counts & Normalized)**: [`docs/confusion_matrix.png`](confusion_matrix.png) & [`docs/confusion_matrix_normalized.png`](confusion_matrix_normalized.png)
- **Precision-Recall Curve**: [`docs/PR_curve.png`](PR_curve.png)
- **F1-Confidence Curve**: [`docs/F1_curve.png`](F1_curve.png)
- **Training Loss & mAP Curves**: [`docs/training_curves.png`](training_curves.png)

![Test Set Confusion Matrix](confusion_matrix.png)

![Test Set Precision-Recall Curve](PR_curve.png)

---

## 3. Failure Analysis (50-Image Audit & 8 Real Failure Case Studies)

We inspected predictions across **50 test images** (`data/test/images`). Out of 50 test images, **21 images (`42%`) had 100% exact detections** with zero false negatives or false positives, and **29 images (`58%`) contained at least one error** (mostly missed small distant heads in multi-person crowds).

### Error Breakdown by Failure Category (50 Inspected Test Images)

| Failure Group | Images Affected (out of 50) | Share of Failure Cases | Primary Error Type |
| :--- | :---: | :---: | :--- |
| **1. Distant / Tiny or Crowded & Occluded Workers** | **15** | **51.7%** | False Negative (`MISSED` small boxes `< 1%` frame area or `> 50%` occluded heads) |
| **2. Helmet Confused with Cap / Hair / Background** | **7** | **24.1%** | Class Swap (`helmet` ↔ `no_helmet`) or Background False Positive |
| **3. Unusual Helmet Color, Close-Up Angle, or Edge Cutoff** | **5** | **17.2%** | False Negative on cropped/side-profile heads or border reflection artifact |
| **4. Dark, Backlit, Shadowed, or Blurry Images** | **2** | **6.9%** | False Negative when mean luminance `< 85` reduces head-to-background contrast |

---

### 8 Failure Case Studies: Why Each Failed & What Would Help

![8 Failure Case Studies (Ground Truth vs. Prediction)](failure_analysis_grid_8.jpg)

| Case | Test Image | What Happened (Ground Truth vs. Prediction) | Why It Failed (Root Cause) | What Would Help (Mitigation) |
| :---: | :--- | :--- | :--- | :--- |
| **1** | `000091_jpg` ([`failure_01.jpg`](failure_examples/failure_01.jpg)) | `9` `no_helmet` boxes in a dense group (`3` detected, `6` smaller/border heads missed). | Small background heads (`< 1%` frame area) and crowded overlap fall below YOLOv8s stride-8 resolution. | Train and infer at higher resolution (`imgsz=960`) or use **SAHI** sliced inference for wide-angle cameras. |
| **2** | `000481_jpg` ([`failure_02.jpg`](failure_examples/failure_02.jpg)) | `8` distant workers along a rail trench (`4` `helmet`, `4` `no_helmet`); all `8` tiny boxes (`< 12 px`) missed. | At `416×416` native image resolution, heads `100+` meters away occupy `< 10×10` pixels with almost no texture. | Add a **YOLOv8-P2** high-resolution small-object detection head (`stride 4`) and crop monitoring zones to active work areas. |
| **3** | `000540_jpg` ([`failure_03.jpg`](failure_examples/failure_03.jpg)) | `9` bare-headed people (`no_helmet`); `2` foreground heads are misclassified as `helmet` (`H 0.42`, `H 0.33`). | Rounded dark hair/cap silhouettes against a bright wall resemble the dome contour of a hard hat at low confidence. | Raise operational confidence threshold to `conf >= 0.45` and add hard-negative training examples of baseball caps, beanies, and hoods. |
| **4** | `000991_jpg` ([`failure_04.jpg`](failure_examples/failure_04.jpg)) | `13` workers in a safety lineup wearing helmets; `11` detected as `helmet`, `1` swapped to `no_helmet` (`NH 0.37`), `1` occluded missed. | Strong overhead glare (`mean luma = 163.4`) and shadow across one worker's helmet obscures the brim, causing a `no_helmet` class swap. | Use **multi-frame temporal confirmation** (Checkpoint 5: require `N` consecutive frames of `no_helmet` before alerting) to filter single-frame glare swaps. |
| **5** | `000074_jpg` ([`failure_05.jpg`](failure_examples/failure_05.jpg)) | `1` worker wearing a dark blue helmet inside a dim steel plant (`mean luma = 78.9`) is missed (`FN`). | Dark blue helmet blends into the dark industrial ceiling rafters behind the worker, dropping confidence below `0.30`. | Apply **CLAHE** (Contrast Limited Adaptive Histogram Equalization) preprocessing on low-luminance frames (`luma < 85`). |
| **6** | `000273_jpg` ([`failure_06.jpg`](failure_examples/failure_06.jpg)) | `2` workers wearing blue helmets at night (`mean luma = 38.6`) under harsh spotlighting are missed (`FN`). | Extreme nighttime darkness combined with specular spotlight glare washes out helmet edges. | Augment training with synthetic low-light/gamma and specular glare perturbations, and use IR-illuminated site cameras at night. |
| **7** | `000012_jpg` ([`failure_07.jpg`](failure_examples/failure_07.jpg)) | `6` workers in yellow helmets on scaffolding; `4` foreground workers detected (`H 0.46`–`0.68`), `2` behind scaffolding bars missed. | Metal scaffolding pipes directly bisect the two distant helmets (`> 50%` occlusion). | Train with **Random Erasing / GridMask** occlusion augmentation so the detector learns partial helmet features. |
| **8** | `000013_jpg` ([`failure_08.jpg`](failure_examples/failure_08.jpg)) | Close-up side profile of a dark maroon helmet in shadow is missed (`FN`), and a bottom border artifact triggers a `0.30` `FP`. | Steep close-up side angle + dark maroon color is underrepresented in training, while reflection padding at the frame edge creates a curved false contour. | Add close-up side-profile hard-hat crops in dark red/black/brown colors and gate detections by minimum box size & `conf >= 0.40`. |
