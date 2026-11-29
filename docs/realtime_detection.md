# Real-Time Webcam & Video Detection Benchmarks

This document covers the command-line usage and benchmarks for [`src/detect_realtime.py`](../src/detect_realtime.py) across live webcam and recorded video files, comparing end-to-end throughput vs. model-only inference time across GPU (`mps`) and CPU (`cpu`).

---

## 1. CLI Usage

```bash
# 1. Live Webcam (1280x720, live FPS overlay, releases camera cleanly on 'q' or ESC)
#    Hotkeys in window: '1' -> conf=0.30 | '2' -> conf=0.50 | '3' -> conf=0.70 | 'q' -> quit
python3 src/detect_realtime.py --source 0 --conf 0.35 --cam-width 1280 --cam-height 720 --show

# 2. Sample Construction Video (640x640, 120 frames, 30 FPS)
python3 src/detect_realtime.py \
  --source assets/sample_construction_video.mp4 \
  --conf 0.35 \
  --save-video assets/sample_construction_video_annotated.mp4

# 3. Field Inspection Video (800x600, 90 frames, 24 FPS)
python3 src/detect_realtime.py \
  --source assets/sample_field_inspection_video.mp4 \
  --conf 0.35 \
  --save-video assets/sample_field_inspection_video_annotated.mp4
```

![Real-Time Detection Demo](realtime_demo.gif)

---

## 2. Throughput Benchmarks (End-to-End vs. Model-Only)

We record both metrics:
- **End-to-End FPS:** Full frame loop (`cv2.VideoCapture.read()` + preprocessing + inference + NMS + bounding-box/HUD drawing + video write).
- **Model-Only FPS:** Neural network forward pass + NMS (`1000 / inference_ms`).

| Hardware | Model | Source | Frame Size | `imgsz` | `conf` | End-to-End FPS | Model-Only FPS (`ms/frame`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Apple M4 (`MPS` GPU)** | `YOLOv8s` (`models/best.pt`) | Video 1 (with MP4 write) | 640 x 640 | 640 | 0.35 | **25.42 FPS** | 29.72 FPS (33.65 ms) |
| **Apple M4 (`MPS` GPU)** | `YOLOv8s` (`models/best.pt`) | Video 2 (with MP4 write) | 800 x 600 | 640 | 0.35 | **29.26 FPS** | 35.05 FPS (28.53 ms) |
| **Apple M4 (`MPS` GPU)** | `YOLOv8s` (`models/best.pt`) | Video 1 (stream, no disk write) | 640 x 640 | 640 | 0.35 | **28.82 FPS** | 31.70 FPS (31.55 ms) |
| **Apple M4 (`MPS` GPU)** | `YOLOv8n` (Baseline) | Video 1 (stream, no disk write) | 640 x 640 | 640 | 0.35 | **52.87 FPS** | 62.27 FPS (16.06 ms) |
| **Apple M4 (`CPU`)** | `YOLOv8s` (`models/best.pt`) | Video 1 (CPU baseline) | 640 x 640 | 640 | 0.35 | **10.64 FPS** | 10.75 FPS (93.06 ms) |
| **Apple M4 (`CPU`)** | `YOLOv8n` (Baseline) | Video 1 (CPU baseline) | 640 x 640 | 640 | 0.35 | **23.44 FPS** | 23.98 FPS (41.70 ms) |

---

## 3. Performance Across Site Conditions (`docs/realtime_conditions_grid.jpg`)

| # | Condition | Frames | End-to-End FPS (`MPS`) | `helmet` Boxes | `no_helmet` Boxes | Notes |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **1** | **Low Light / Dim Indoor** | 30 | 28.6 FPS | 5 | 0 | Detects helmets in dim indoor scenes (luma ~92), with confidence scores around 0.44-0.55. |
| **2** | **Far Distance (Wide Shot)** | 30 | 23.0 FPS | 19 | 8 | Detects workers 15-30 m away; very distant heads (< 10x10 px) fall below stride-8 feature resolution. |
| **3** | **Side Angle & Rear View** | 30 | 27.2 FPS | 7 | 0 | Localizes side-profile and rear-facing hard hats on workers laying bricks or welding. |
| **4** | **Crowded Group** | 30 | 26.5 FPS | 21 | 5 | Tracks 6-12 workers simultaneously, separating green `helmet` boxes from red `no_helmet` boxes. |
| **5** | **Partial Occlusion** | 30 | 27.2 FPS | 21 | 0 | Detects workers whose lower faces or shoulders are blocked; misses occur when > 60% of the head is hidden. |
| **6** | **Cap / Hood vs. Hard Hat** | 30 | 28.0 FPS | 9 | 4 | Bare-headed and hooded workers next to hard-hat wearers are flagged as `no_helmet` (red). |

![6 Site Conditions Grid](realtime_conditions_grid.jpg)

---

## 4. Confidence Threshold Comparison (`0.30` vs. `0.50` vs. `0.70`)

| Threshold (`--conf`) | Video E2E FPS | Video `helmet` / `no_helmet` Boxes | True Positives (100 Test Imgs) | False Positives (`no_helmet` FP) | False Negatives (`no_helmet` FN) | Precision | Recall | F1-Score | Trade-Off |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0.30** | 28.82 FPS | 313 / 73 | 343 (79 `no_helmet`) | 28 (7 `no_helmet`) | 136 (57 `no_helmet`) | 92.45% | 71.61% | **80.71%** | Near the F1 curve peak (0.80 at `conf=0.296`); highest violation recall. |
| **0.50** | 28.38 FPS | 196 / 50 | 262 (53 `no_helmet`) | 5 (1 `no_helmet`) | 217 (83 `no_helmet`) | 98.13% | 54.70% | 70.24% | Fewer single-frame false positives, but misses medium-confidence distant violations. |
| **0.70** | 27.04 FPS | 98 / 13 | 107 (7 `no_helmet`) | 1 (0 `no_helmet`) | 372 (129 `no_helmet`) | 99.07% | 22.34% | 36.46% | Too strict; misses most real violations. |

**Selected Default (`conf=0.35`):** Sits on the flat F1 plateau (`0.25-0.42`), keeping recall high while letting the 8-frame confirmation filter remove single-frame noise.

![Confidence Threshold Comparison](realtime_threshold_comparison.jpg)

---

## 5. Resource & Stability Notes

- **Camera Release:** `run_stream()` wraps capture in a `try...finally` block calling `cap.release()`, `writer.release()`, and `cv2.destroyAllWindows()` so hardware cameras always release cleanly on exit.
- **Constant Memory:** Rolling FPS statistics use a fixed-size `collections.deque(maxlen=300)` (net memory drift across 360 frames was under 50 KB in `tracemalloc` tests).
- **BGR / RGB Parity:** OpenCV BGR frames passed directly to Ultralytics match file-based RGB predictions with zero confidence drift.
