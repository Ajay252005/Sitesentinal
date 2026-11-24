# Checkpoint 5: Real-Time Webcam & Video Detection (8-Point Verification Report)

This document records the complete 8-point verification of [`src/detect_realtime.py`](../src/detect_realtime.py) across live webcam and two distinct video files, honest End-to-End vs. Model-Only FPS measurements across GPU (`mps`) and CPU (`cpu`), all 6 hard site conditions, confidence threshold trade-offs (`0.3`, `0.5`, `0.7`), long-run memory stability, and BGR/RGB color parity.

---

## 1. Running Live Webcam & Video Detection

```bash
# 1. Live Webcam (requests 1280x720, displays live E2E FPS & boxes, releases camera cleanly on 'q' or ESC)
#    Interactive hotkeys in window: '1' -> conf=0.30 | '2' -> conf=0.50 | '3' -> conf=0.70 | 'q' -> quit
python3 src/detect_realtime.py --source 0 --conf 0.35 --cam-width 1280 --cam-height 720 --show

# 2. Video File 1: Multi-Condition Construction Site Reel (640x640, 120 frames, 30 FPS)
python3 src/detect_realtime.py \
  --source assets/sample_construction_video.mp4 \
  --conf 0.35 \
  --save-video assets/sample_construction_video_annotated.mp4

# 3. Video File 2: Widescreen Field Inspection Walk-Through (800x600, 90 frames, 24 FPS)
python3 src/detect_realtime.py \
  --source assets/sample_field_inspection_video.mp4 \
  --conf 0.35 \
  --save-video assets/sample_field_inspection_video_annotated.mp4
```

### Live Detection Demo GIF (`docs/realtime_demo.gif`)

![SiteSentinel Real-Time Detection Demo](realtime_demo.gif)

---

## 2. Honest FPS Benchmark Table (End-to-End vs. Model-Only Across Hardware)

We distinguish between two FPS metrics:
- **Headline End-to-End FPS (`E2E FPS`)**: Measures the complete frame loop (`cv2.VideoCapture.read()` + preprocessing + neural inference + NMS + OpenCV bounding-box & HUD drawing + output frame write/display). **This is the honest headline number shown live on screen.**
- **Model-Only Inference FPS**: Measures only the neural network forward pass + NMS (`1000 / inference_ms`).

| Hardware & Accelerator | Model | Input Type & Source | Frame Resolution | Inference `imgsz` | Confidence Threshold | **Headline End-to-End FPS** | Model-Only Inference FPS (`ms/frame`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Apple M4 Mac (`MPS` GPU, 16 GB)** | **`YOLOv8s` (`models/best.pt`, `11.1M`)** | **Video 1 (`sample_construction_video.mp4` + MP4 write)** | `640 × 640` | `640` | `0.35` | **`25.42 FPS`** | `29.72 FPS` (`33.65 ms`) |
| **Apple M4 Mac (`MPS` GPU, 16 GB)** | **`YOLOv8s` (`models/best.pt`, `11.1M`)** | **Video 2 (`sample_field_inspection_video.mp4` + MP4 write)** | `800 × 600` | `640` | `0.35` | **`29.26 FPS`** | `35.05 FPS` (`28.53 ms`) |
| **Apple M4 Mac (`MPS` GPU, 16 GB)** | **`YOLOv8s` (`models/best.pt`, `11.1M`)** | **Video 1 / Live Stream (no disk MP4 write)** | `640 × 640` | `640` | `0.35` | **`28.82 FPS`** | `31.70 FPS` (`31.55 ms`) |
| **Apple M4 Mac (`MPS` GPU, 16 GB)** | `YOLOv8n` (`Baseline`, `3.0M`) | Video 1 (no disk MP4 write) | `640 × 640` | `640` | `0.35` | **`52.87 FPS`** | `62.27 FPS` (`16.06 ms`) |
| **Apple M4 Mac (`CPU-Only`)** | `YOLOv8s` (`models/best.pt`, `11.1M`) | Video 1 (CPU sanity check) | `640 × 640` | `640` | `0.35` | **`10.64 FPS`** | `10.75 FPS` (`93.06 ms`) |
| **Apple M4 Mac (`CPU-Only`)** | `YOLOv8n` (`Baseline`, `3.0M`) | Video 1 (CPU sanity check) | `640 × 640` | `640` | `0.35` | **`23.44 FPS`** | `23.98 FPS` (`41.70 ms`) |

- **Sanity Check (`PASS`)**: On `CPU-only`, our final `YOLOv8s` model runs at **`10.64 FPS`** (`93.06 ms/frame`), matching expected low-teens laptop CPU performance at `imgsz=640`. Switching to Apple Silicon `MPS` GPU accelerates `YOLOv8s` by **`2.75×`** to **`25.4–29.3 FPS` End-to-End** (real-time video rate).

---

## 3. Six Hard Conditions Tested (`docs/realtime_conditions_grid.jpg`)

| # | Hard Condition | Scenes (`30` frames) | End-to-End FPS (`MPS`) | `helmet` Boxes | `no_helmet` Boxes | What Happened & Model Behaviour |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **1** | **Low Light / Dim Room** (`luma 65–92`) | 5 | **`28.6 FPS`** | 5 | 0 | Detects helmets accurately in dim indoor rooms (`luma ≈ 92`), though confidence drops from `~0.80` in daylight to `0.44–0.55` in deep shadow. |
| **2** | **Far Distance (Wide Shot)** | 5 | **`23.0 FPS`** | 19 | 8 | Reliably detects workers `15–30 m` away (`no_helmet 0.51–0.78`); extreme-distance heads (`< 10×10 px`) fall below stride-8 feature resolution. |
| **3** | **Side Angle & Back of Head** | 5 | **`27.2 FPS`** | 7 | 0 | Cleanly localizes side-profile and rear-facing hard hats on workers laying bricks, welding, or operating consoles (`helmet 0.47–0.72`). |
| **4** | **Several People at Once (Crowd)** | 5 | **`26.5 FPS`** | 21 | 5 | Tracks `6–12` workers simultaneously, separating green `helmet` boxes (`0.43–0.67`) from red `no_helmet` boxes (`0.40`) without lag. |
| **5** | **Partly Hidden / Occluded Heads** | 5 | **`27.2 FPS`** | 21 | 0 | Detects workers whose lower faces or shoulders are occluded (`helmet 0.35–0.72`); misses occur only when `> 60%` of the cranium is hidden behind another head. |
| **6** | **Cap, Hood or Bare Head Instead of Helmet** | 5 | **`28.0 FPS`** | 9 | 4 | In mixed groups where workers wear hoods/caps or bare heads next to hard-hat wearers, the bare-headed worker in the center is flagged as `no_helmet 0.43` (`red`) while the two yellow hard hats are flagged as `helmet 0.78` and `0.36` (`green`). |

![6 Hard Conditions Real-Time Verification Grid](realtime_conditions_grid.jpg)

---

## 4. Confidence Threshold Experiment (`0.3` vs. `0.5` vs. `0.7`) & Comparison with Checkpoint 4

| Confidence Threshold (`--conf`) | End-to-End Video FPS | Video `helmet` / `no_helmet` Boxes | True Positives (100 Test Imgs) | False Alarms — Total FP (`no_helmet` FP) | Missed Boxes — Total FN (`no_helmet` FN) | Precision | Recall | F1-Score | Comparison with Checkpoint 4 F1 Curve |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`0.30`** | **`28.82 FPS`** | `313` / `73` | **343** (`79` `no_helmet`) | `28` (`7` `no_helmet`) | **136** (`57` `no_helmet`) | 92.45% | **71.61%** | **80.71%** | Matches Checkpoint 4's F1 curve peak (`F1 = 0.80` at `conf = 0.296`); maximizes violation recall (`79` caught) with minor single-frame FPs (`7`). |
| **`0.50`** | **`28.38 FPS`** | `196` / `50` | 262 (`53` `no_helmet`) | **`5` (`1` `no_helmet`)** | 217 (`83` `no_helmet`) | **98.13%** | 54.70% | 70.24% | Cuts false alarms by **82%** (`28 → 5`), but drops off the F1 plateau (`80.71% → 70.24%`) by missing medium-confidence distant violations. |
| **`0.70`** | **`27.04 FPS`** | `98` / `13` | 107 (`7` `no_helmet`) | **`1` (`0` `no_helmet`)** | 372 (`129` `no_helmet`) | **99.07%** | 22.34% | 36.46% | Sits on the steep right-hand cliff of Checkpoint 4's F1 curve (`F1 = 36.46%`), missing `94.9%` of real violations. |

- **Selected Default (`conf = 0.35`)**: Sits squarely on the flat peak plateau (`[0.25, 0.42]`) of Checkpoint 4's F1 curve, preserving high violation recall while cutting low-confidence border noise before Checkpoint 6's multi-frame confirmation filter.

![Confidence Threshold Comparison: 0.3 vs 0.5 vs 0.7](realtime_threshold_comparison.jpg)

---

## 5. Stability, Memory Leak & BGR/RGB Color Parity Verification

Verified programmatically in [`scripts/benchmark_realtime.py`](../scripts/benchmark_realtime.py) (raw report in [`data/checkpoint5_realtime_benchmark.json`](../data/checkpoint5_realtime_benchmark.json)):

1. **Camera Release & Graceful Exit (`PASS`)**:
   - `run_stream()` wraps the capture loop in a `try ... finally:` block calling `cap.release()`, `writer.release()`, and `cv2.destroyAllWindows(); cv2.waitKey(1)`. Both video files exit cleanly at EOF (`clean_exit_camera_released: true`), and pressing `q` or `ESC` on the webcam window immediately releases the hardware camera so the indicator light turns off.
2. **Bounded Memory & Long-Run Stability (`PASS`)**:
   - Rolling FPS buffers use fixed-capacity `collections.deque(maxlen=300)` plus scalar running sums (`O(1)` memory).
   - Across **360 continuous frames**, traced memory stayed flat (`1,210.83 KB` at Frame 60 → `1,218.62 KB` at Frame 180 → `1,259.44 KB` at Frame 360; net drift `+48.61 KB` = `0.047 MB`, `memory_leak_detected: false`).
3. **Webcam Resolution Request & Verification (`PASS`)**:
   - `--cam-width 1280 --cam-height 720` explicitly sets `cv2.CAP_PROP_FRAME_WIDTH` and `cv2.CAP_PROP_FRAME_HEIGHT` and logs both `requested_resolution` and `actual_resolution` in the run summary.
4. **BGR vs. RGB Color Parity & Class Name Match (`PASS`)**:
   - Passing an OpenCV `BGR` numpy frame (`cv2.imread`) vs. an image path to `model.predict()` produced the exact same box count (`bgr_vs_filepath_box_count_match: true`) and **`0.000000`** maximum confidence difference (`bgr_vs_filepath_max_conf_diff: 0.0`).
   - On-screen class names match `data/data.yaml` (`{0: 'helmet', 1: 'no_helmet'}`).
