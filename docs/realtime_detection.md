# Checkpoint 5: Real-Time Webcam & Video Detection Report

This document summarizes the implementation and benchmarking of [`src/detect_realtime.py`](../src/detect_realtime.py) for live webcam and video file inference, on-screen FPS HUD rendering, multi-condition stress testing (`low light`, `far distance`, `side angles`, `several people at once`), and confidence threshold experiments (`0.3`, `0.5`, `0.7`).

---

## 1. How to Run Real-Time Webcam & Video Detection

```bash
# 1. Live webcam feed (press '1' for conf=0.3, '2' for conf=0.5, '3' for conf=0.7, 'q' to quit)
python3 src/detect_realtime.py --source 0 --conf 0.35 --show

# 2. Run on a video file and save the annotated MP4 with live FPS HUD
python3 src/detect_realtime.py \
  --source assets/sample_construction_video.mp4 \
  --conf 0.35 \
  --save-video assets/sample_construction_video_annotated.mp4

# 3. Re-run the full 4-condition & 3-threshold FPS benchmark
python3 scripts/benchmark_realtime.py
```

---

## 2. Average FPS & Real-Time Speed Benchmark

Measured on [`assets/sample_construction_video.mp4`](../assets/sample_construction_video.mp4) (`120` frames, `640 × 640`, `models/best.pt` `YOLOv8s` on Apple M4 GPU `mps`):

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Average End-to-End Video Loop FPS** | **`29.75 FPS`** | Includes frame decode, GPU inference, box + HUD drawing, and MP4 encoding |
| **Median End-to-End Video Loop FPS** | **`29.27 FPS`** | Real-time `~30 FPS` video rate |
| **Pure Neural Inference Speed** | **`32.59 FPS`** (`30.68 ms/frame`) | Single-frame streaming forward pass + NMS |
| **Total Detections Across 120-Frame Video** | `297` `helmet` / `71` `no_helmet` | Annotated video saved to [`assets/sample_construction_video_annotated.mp4`](../assets/sample_construction_video_annotated.mp4) |

---

## 3. Four-Condition Stress Test (`Low Light`, `Far Distance`, `Side Angles`, `Crowd`)

| Condition Tested | Scenes (Frames) | Average FPS | `helmet` Detections | `no_helmet` Detections | Observation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Low Light / Dim Site** (`luma 65–92`) | 5 (`30` frames) | **`32.3 FPS`** | 5 | 0 | Detects helmets in dim indoor warehouses (`luma ≈ 92`), though very dark shadows (`luma < 50`) lower confidence toward `0.35–0.45`. |
| **2. Far Distance / Wide Shot** | 5 (`30` frames) | **`29.1 FPS`** | 19 | 8 | Medium-distance workers (`15–30 m`) are reliably detected (`0.51–0.78` conf), while extreme-distance heads (`< 10 px`) require higher resolution (`imgsz=960`). |
| **3. Side Angles & Profiles** | 5 (`30` frames) | **`31.7 FPS`** | 9 | 0 | Side-profile workers bending, operating machinery, or monitoring consoles are localized cleanly (`0.48–0.72` conf). |
| **4. Several People at Once (Crowd)** | 5 (`30` frames) | **`33.8 FPS`** | 21 | 5 | Simultaneously distinguishes compliant workers (`green`) from bare-headed workers (`red`) in groups of `6–12` people at `> 30 FPS`. |

![Real-Time Detection Across 4 Site Conditions](realtime_conditions_grid.jpg)

---

## 4. Confidence Threshold Experiment (`0.3` vs. `0.5` vs. `0.7`)

Tested across the 120-frame video stream and 100 labeled test frames (`479` total ground-truth boxes, including `136` `no_helmet` violation instances):

| Confidence Threshold (`--conf`) | Video Stream Average FPS | Video `helmet` / `no_helmet` Boxes | True Positives (100 Test Imgs) | False Alarms — Total FP (`no_helmet` FP) | Missed Boxes — Total FN (`no_helmet` FN) | Precision | Recall | F1-Score | Behaviour & Trade-Off |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`0.30`** | **`28.82 FPS`** | `313` / `73` | **343** (`79` `no_helmet`) | `28` (`7` `no_helmet`) | **136** (`57` `no_helmet`) | 92.45% | **71.61%** | **80.71%** | **Highest Recall & F1**: catches the most bare-headed violations (`79`), but permits occasional low-confidence border/background false alarms (`28` FP). |
| **`0.50`** | **`28.38 FPS`** | `196` / `50` | 262 (`53` `no_helmet`) | **`5` (`1` `no_helmet`)** | 217 (`83` `no_helmet`) | **98.13%** | 54.70% | 70.24% | **High Precision / Low False Alarms**: cuts false alarms by **82%** (`28 → 5` FP, and `7 → 1` `no_helmet` FP), but misses medium-confidence distant violations (`Recall = 54.70%`). |
| **`0.70`** | **`27.04 FPS`** | `98` / `13` | 107 (`7` `no_helmet`) | **`1` (`0` `no_helmet`)** | 372 (`129` `no_helmet`) | **99.07%** | 22.34% | 36.46% | **Overly Strict**: almost zero false alarms (`1` FP), but misses **94.9%** (`129 / 136`) of real `no_helmet` violations (as seen in the right panel below where all 3 yellow-helmet workers with `0.56–0.68` conf vanish). |

![Confidence Threshold Comparison: 0.3 vs 0.5 vs 0.7](realtime_threshold_comparison.jpg)

### Design Decision for Checkpoint 6 (Multi-Frame Violation Logic)
Running at **`conf = 0.35`** preserves high single-frame violation recall (catching distant and side-angle bare heads that score `0.35–0.65`), while **Checkpoint 6's consecutive-frame confirmation** (`N` consecutive frames required before raising an alert) suppresses the transient single-frame false alarms that occur at `conf = 0.30–0.35`.
