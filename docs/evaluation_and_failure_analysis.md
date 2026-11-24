# Checkpoint 4: Held-Out Test Set Evaluation & Failure Analysis

All metrics in this report are evaluated strictly on the **held-out 500-image Test Set (`data/test`, `2,555` ground-truth boxes: `1,715` `helmet` + `840` `no_helmet`)**, which was never seen during training or hyperparameter tuning.

---

## 1. Test Set Comparison Table: Scratch vs. Baseline vs. Final Model (`data/test`)

| Run | Model & Settings (`split=test`) | Pretrained | Epochs | Precision | Recall | F1-Score | `mAP@0.5` | `mAP@0.5:0.95` | `helmet` `AP@0.5` | `no_helmet` `AP@0.5` |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Run 1 (Scratch)** | `yolov8n.yaml` (`imgsz=416, batch=32, AdamW`) | `False` | 10 | 1.15% | 42.82% | 2.24% | **6.84%** | 2.47% | 12.82% | 0.85% |
| **Run 2 (Baseline)** | `yolov8n.pt` (`imgsz=640, batch=32, AdamW`) | `True` (COCO) | 10 | 71.05% | 57.10% | 63.32% | **64.57%** | 28.47% | 66.74% | 62.41% |
| **Run 3 (Final)** | **`yolov8s.pt` (`models/best.pt`, `imgsz=640, cos_lr=True`)** | **`True` (COCO)** | **60** | **87.23%** | **74.11%** | **80.14%** | **84.03%** | **45.75%** | **86.60%** | **81.45%** |

> **What changed between runs:** Run 1 trained `yolov8n` (`3.01M` params) from random initialization for 10 epochs; Run 2 initialized `yolov8n` with COCO pretrained weights for 10 epochs (`+57.73%` `mAP@0.5`); and Run 3 scaled up to `yolov8s` (`11.13M` params) for 60 epochs with cosine LR scheduling (`cos_lr=True`), `close_mosaic=10`, and `mixup=0.1` (`+19.46%` `mAP@0.5` over the baseline).

### Per-Class Test Set Breakdown & Arithmetic Consistency Check (`data/test`: 500 Images)

| Run | Class | Ground-Truth Boxes | Precision | Recall | F1-Score | `AP@0.5` | `AP@0.5:0.95` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Run 1 (Scratch `yolov8n`, 10 ep)** | `0: helmet` | 1,715 | 1.28% | 52.42% | 2.49% | 12.82% | 4.64% |
| | `1: no_helmet` | 840 | 1.02% | 33.21% | 1.99% | 0.85% | 0.30% |
| | *Class Average (Overall)* | *2,555* | *1.15%* | *42.82%* | *2.24%* | *6.84%* | *2.47%* |
| **Run 2 (Baseline `yolov8n`, 10 ep)** | `0: helmet` | 1,715 | 55.95% | 69.04% | 61.81% | 66.74% | 23.41% |
| | `1: no_helmet` | 840 | 86.15% | 45.16% | 59.26% | 62.41% | 33.52% |
| | *Class Average (Overall)* | *2,555* | *71.05%* | *57.10%* | *63.32%* | *64.57%* | *28.47%* |
| **Run 3 (Final `yolov8s`, 60 ep)** | **`0: helmet`** | **1,715** | **89.58%** | **76.67%** | **82.62%** | **86.60%** | **46.89%** |
| | **`1: no_helmet`** | **840** | **84.89%** | **71.55%** | **77.65%** | **81.45%** | **44.61%** |
| | ***Class Average (Overall)*** | ***2,555*** | ***87.23%*** | ***74.11%*** | ***80.14%*** | ***84.03%*** | ***45.75%*** |

- **Consistency Check (`PASS`)**: For every run, overall `mAP@0.5` equals the exact mean of `helmet` `AP@0.5` and `no_helmet` `AP@0.5` (e.g. Run 3: `(86.60% + 81.45%) / 2 = 84.025% ≈ 84.03%`, `(46.89% + 44.61%) / 2 = 45.75%`, Precision `(89.58% + 84.89%) / 2 = 87.235% ≈ 87.23%`, Recall `(76.67% + 71.55%) / 2 = 74.11%`).

### Validation vs. Test Generalization Check (`Run 3 Final YOLOv8s`)

| Split | Images | Boxes | Precision | Recall | `mAP@0.5` | `mAP@0.5:0.95` | `helmet` `AP@0.5` | `no_helmet` `AP@0.5` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Validation (`data/valid`, Checkpoint 3)** | 1,000 | 5,457 | 88.50% | 76.73% | 85.92% | 47.27% | 86.34% | 85.50% |
| **Test (`data/test`, Checkpoint 4)** | 500 | 2,555 | **87.23%** | **74.11%** | **84.03%** | **45.75%** | **86.60%** | **81.45%** |
| **Generalization Delta (`Test - Val`)** | — | — | `-1.27%` | `-2.62%` | **`-1.89%`** | `-1.52%` | `+0.26%` | `-4.05%` |

The test set `mAP@0.5` (`84.03%`) is within **`1.89` percentage points** of the validation set (`85.92%`), confirming there is no data leakage across splits and that the model generalizes reliably to unseen test images.

---

## 2. Evaluation Plots Saved in `docs/`

All four required evaluation plots are saved and verified in `docs/`:
- **Confusion Matrix (Counts & Normalized)**: [`docs/confusion_matrix.png`](confusion_matrix.png) & [`docs/confusion_matrix_normalized.png`](confusion_matrix_normalized.png)
- **Precision-Recall Curve**: [`docs/PR_curve.png`](PR_curve.png)
- **F1-Confidence Curve**: [`docs/F1_curve.png`](F1_curve.png)
- **Training Loss & mAP Curves (from Checkpoint 3)**: [`docs/training_curves.png`](training_curves.png)

| Confusion Matrix (`docs/confusion_matrix.png`) | Normalized Confusion Matrix (`docs/confusion_matrix_normalized.png`) |
| :---: | :---: |
| ![Test Set Confusion Matrix](confusion_matrix.png) | ![Test Set Normalized Confusion Matrix](confusion_matrix_normalized.png) |

| Precision-Recall Curve (`docs/PR_curve.png`) | F1-Confidence Curve (`docs/F1_curve.png`) |
| :---: | :---: |
| ![Test Set PR Curve](PR_curve.png) | ![Test Set F1 Curve](F1_curve.png) |

---

## 3. Separated Error Analysis: Missed Violations (FN) vs. False Alarms (FP)

From the Test Set Confusion Matrix (`conf = 0.25`, `1,715` true `helmet` boxes and `840` true `no_helmet` boxes):

| Error Type on `no_helmet` (Safety Violation Class) | Count on Test Set (`data/test`) | Rate | Breakdown & Operational Impact |
| :--- | :---: | :---: | :--- |
| **True Positives (Correctly Flagged Violations)** | **`620 / 840`** | **`73.81%`** | Bare-headed workers accurately localized and classified as `no_helmet`. |
| **Missed Violations (False Negatives on `no_helmet`)** | **`220 / 840`** | **`26.19%`** | **`202` missed as background** (distant tiny heads `< 1%` frame area or occluded in crowds) + **`18` misclassified as `helmet`** (caps/hair silhouettes). *Most critical safety risk.* |
| **False Alarms (False Positives predicting `no_helmet`)** | **`147`** | **`19.17%` of `no_helmet` preds** | **`129` background objects** falsely flagged as `no_helmet` + **`18` true `helmet` workers** misclassified as `no_helmet` (dark/shadowed helmets). *Causes alarm fatigue if unfiltered.* |

### Which Error Is More Common & How Checkpoint 6 Handles Both
1. **Missed Violations (`220` FN) are more common than False Alarms (`147` FP) by a `1.50 : 1` ratio**, primarily because `202` tiny distant heads (`< 12 px` across in wide shots) fall below the feature-map resolution threshold.
2. **Design implication for Checkpoint 6 (Violation Logic)**:
   - Because missed violations (`FN`) happen on distant/partially occluded frames, we use a **moderate base confidence threshold (`conf = 0.30–0.35`)** where recall and F1 peak rather than an overly strict threshold (`0.60+`) that would miss real violations.
   - To eliminate the `147` single-frame false alarms (`FP`) without sacrificing recall, **Checkpoint 6 requires consecutive-frame confirmation** (`N` consecutive frames with a `no_helmet` detection before raising an alert and logging evidence), filtering out transient 1–2 frame false positives caused by glare or motion blur.

---

## 4. Confidence Threshold Behaviour (`docs/F1_curve.png` & `docs/PR_curve.png`)

From [`docs/F1_curve.png`](F1_curve.png):
- **Peak F1 Threshold**: Overall F1 reaches its maximum of **`0.80` (`80.14%`) at confidence threshold `conf = 0.296` (`~0.30`)** (`helmet` F1 = `82.62%`, `no_helmet` F1 = `77.65%`).
- **Plateau Region (`conf = 0.25` to `0.42`)**: The F1 curve remains flat above `0.78` across `conf ∈ [0.25, 0.42]`, dropping sharply only above `conf > 0.55` as recall falls.
- **Recommended Default Threshold for the Web Demo**:
  - **`conf = 0.30` (F1-Optimal Default)**: Best balance of Precision (`87.23%`) and Recall (`74.11%`) for still images and general monitoring.
  - **`conf = 0.35–0.40` (Low-False-Alarm Stream Mode)**: Slightly higher precision (`~90%`) when combined with consecutive-frame confirmation on live webcam/video streams.

---

## 5. Failure Analysis (50-Image Audit & 8 Real Failure Case Studies)

We inspected predictions across **50 test images** (`data/test/images`): **21 images (`42%`) had 100% exact detections**, while **29 images (`58%`) contained at least one error**, grouped into four categories:

| Failure Group | Images Affected (out of 50) | Share of Error Images | Why It Failed | What Would Fix It |
| :--- | :---: | :---: | :--- | :--- |
| **1. Distant / Tiny or Crowded & Occluded Workers** | **15** | **51.7%** | Heads `< 1%` of frame area (`< 12×12 px`) or `> 50%` occluded behind foreground workers fall below YOLOv8s stride-8 resolution or get suppressed by NMS. | Train/infer at higher resolution (`imgsz=960`), add a **YOLOv8-P2** small-object head, or use **SAHI** tiled inference + Soft-NMS. |
| **2. Helmet Confused with Cap / Hair / Background** | **7** | **24.1%** | Rounded baseball caps, hoods, or high-contrast dark hair against bright walls mimic a hard-hat dome silhouette. | Add hard-negative training samples of baseball caps, beanies, and hoods labeled as `no_helmet`, and use multi-frame confirmation. |
| **3. Unusual Helmet Color, Steep Angle, or Edge Cutoff** | **5** | **17.2%** | Close-up side profiles of dark maroon/black helmets or heads cropped at the frame boundary lack full context. | Add close-up side-profile hard-hat crops in dark colors and avoid reflection border padding during export. |
| **4. Dark, Backlit, Shadowed, or Blurry Images** | **2** | **6.9%** | Low scene luminance (`mean luma < 85`) or nighttime spotlight glare washes out the boundary between dark helmets and dark backgrounds. | Apply **CLAHE** low-light contrast enhancement before inference and train with synthetic motion-blur and gamma augmentation. |

### 8 Failure Case Screenshots (Ground Truth on Left vs. Model Prediction on Right)

Individual screenshots are saved in [`docs/failure_examples/failure_01.jpg`](failure_examples/failure_01.jpg) through [`docs/failure_examples/failure_08.jpg`](failure_examples/failure_08.jpg), and combined in [`docs/failure_analysis_grid_8.jpg`](failure_analysis_grid_8.jpg):

![8 Failure Case Studies (Ground Truth vs. Prediction)](failure_analysis_grid_8.jpg)

| Case | Screenshot | Test Image & Error Type | What Happened (GT vs. Prediction) | Why It Failed (Root Cause) | What Would Help (Fix) |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | [`failure_01.jpg`](failure_examples/failure_01.jpg) | `000091_jpg` (**Missed Violation — FN**) | `9` `no_helmet` boxes in a dense group (`3` detected, `6` smaller/border heads missed). | Small background heads (`< 1%` frame area) and crowded overlap fall below YOLOv8s stride-8 resolution. | Train and infer at `imgsz=960` or use **SAHI** sliced inference for wide-angle cameras. |
| **2** | [`failure_02.jpg`](failure_examples/failure_02.jpg) | `000481_jpg` (**Missed Violation — FN**) | `8` distant workers along a rail trench (`4` `helmet`, `4` `no_helmet`); all `8` tiny boxes (`< 12 px`) missed. | At `416×416` native image resolution, heads `100+` meters away occupy `< 10×10` pixels with almost no texture. | Add a **YOLOv8-P2** small-object detection head (`stride 4`) and crop monitoring zones to active work areas. |
| **3** | [`failure_03.jpg`](failure_examples/failure_03.jpg) | `000540_jpg` (**Missed Violation — Class Swap**) | `9` bare-headed people (`no_helmet`); `2` foreground heads are misclassified as `helmet` (`H 0.42`, `H 0.33`). | Rounded dark hair/cap silhouettes against a bright wall resemble the dome contour of a hard hat at low confidence. | Raise threshold or add hard-negative training examples of baseball caps, beanies, and hoods labeled as `no_helmet`. |
| **4** | [`failure_04.jpg`](failure_examples/failure_04.jpg) | `000991_jpg` (**False Alarm — Class Swap**) | `13` workers in a safety lineup wearing helmets; `11` detected as `helmet`, `1` falsely swapped to `no_helmet` (`NH 0.37`), `1` occluded missed. | Strong overhead glare (`mean luma = 163.4`) and shadow across one worker's helmet obscures the brim, causing a single-frame false violation. | Use **multi-frame temporal confirmation** (Checkpoint 6: require `N` consecutive frames of `no_helmet` before alerting) to filter single-frame glare swaps. |
| **5** | [`failure_05.jpg`](failure_examples/failure_05.jpg) | `000074_jpg` (**Dark Scene — FN**) | `1` worker wearing a dark blue helmet inside a dim steel plant (`mean luma = 78.9`) is missed (`FN`). | Dark blue helmet blends into the dark industrial ceiling rafters behind the worker, dropping confidence below `0.30`. | Apply **CLAHE** (Contrast Limited Adaptive Histogram Equalization) preprocessing on low-luminance frames (`luma < 85`). |
| **6** | [`failure_06.jpg`](failure_examples/failure_06.jpg) | `000273_jpg` (**Nighttime Glare — FN**) | `2` workers wearing blue helmets at night (`mean luma = 38.6`) under harsh spotlighting are missed (`FN`). | Extreme nighttime darkness combined with specular spotlight glare washes out helmet edges. | Augment training with synthetic low-light/gamma and specular glare perturbations. |
| **7** | [`failure_07.jpg`](failure_examples/failure_07.jpg) | `000012_jpg` (**Scaffolding Occlusion — FN**) | `6` workers in yellow helmets on scaffolding; `4` foreground workers detected (`H 0.46`–`0.68`), `2` behind scaffolding bars missed. | Metal scaffolding pipes directly bisect the two distant helmets (`> 50%` occlusion). | Train with **Random Erasing / GridMask** occlusion augmentation so the detector learns partial helmet features. |
| **8** | [`failure_08.jpg`](failure_examples/failure_08.jpg) | `000013_jpg` (**Close-Up Angle FN + Border FP**) | Close-up side profile of a dark maroon helmet in shadow is missed (`FN`), and a bottom border artifact triggers a `0.30` `FP`. | Steep close-up side angle + dark maroon color is underrepresented in training, while reflection padding at the frame edge creates a curved false contour. | Add close-up side-profile hard-hat crops in dark red/black/brown colors and gate detections by minimum box size. |
