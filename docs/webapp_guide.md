# Checkpoint 7: SiteSentinel Gradio Web Application (9-Point Verification Guide)

This document records the complete **9-point verification audit** of the **SiteSentinel Web Application** ([`src/app.py`](../src/app.py) / [`app.py`](../app.py)), verified programmatically via [`src/test_webapp.py`](../src/test_webapp.py) (raw report saved in [`data/checkpoint7_webapp_report.json`](../data/checkpoint7_webapp_report.json)).

---

## 1. Clean Launch & Deployment Readiness (Points 1 & 8)

```bash
# Start from a fresh terminal at the project root (or from any working directory)
python3 app.py --port 7860
# Or:
python3 src/app.py --port 7860
```

- **Singleton Model Loader (`get_model()`)**: Loads `models/best.pt` (`21.45 MB`) **exactly once** at startup (`singleton_model_load_count == 1`).
- **Zero Hardcoded Mac Paths**: All paths in `src/`, `app.py`, and `data/data.yaml` resolve relative to `Path(__file__).resolve().parent` (`hardcoded_user_paths_in_src: []`, `relative_paths_only: true`).
- **Server-Safe Code**: Zero `cv2.imshow` or local hardware window calls in `src/app.py` (`no_opencv_imshow_in_webapp: true`), and `ensure_log_storage()` automatically creates `logs/violations.csv` and `violations/` if missing or empty on a fresh cloud server.
- **Complete Dependencies**: `requirements.txt` lists all required libraries (`ultralytics`, `roboflow`, `opencv-python`, `Pillow`, `PyYAML`, `numpy`, `pandas`, `gradio`).

---

## 2. Image Upload Mode Verification (Point 2)

Tested across **6 diverse image types** plus **3 bad/corrupted inputs**:

| Test Case | Input Shape | Output Shape | Shape & RGB Preserved? | Speed (`FPS`) | Detection Summary |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Clear Helmet (`002050_jpg`)** | `415 × 416 × 3` | `415 × 416 × 3` | `True` | `23.2 FPS` (`43.1 ms`) | `1 wearing helmet / 0 no-helmet` |
| **2. Clear No-Helmet (`000540_jpg`)** | `415 × 416 × 3` | `415 × 416 × 3` | `True` | `15.1 FPS` (`66.4 ms`) | `1 wearing helmet / 1 no-helmet` |
| **3. Several People Mixed (`005090_jpg`)** | `416 × 416 × 3` | `416 × 416 × 3` | `True` | `30.7 FPS` (`32.6 ms`) | `4 wearing helmet / 2 no-helmet` (Exact match to Checkpoint 5) |
| **4. Dark Low-Light (`000074_jpg`)** | `416 × 415 × 3` | `416 × 415 × 3` | `True` | `35.5 FPS` (`28.1 ms`) | `0 wearing helmet / 0 no-helmet` |
| **5. Tiny Image (`64 × 64`)** | `64 × 64 × 3` | `64 × 64 × 3` | `True` | `43.7 FPS` (`22.9 ms`) | `1 wearing helmet / 0 no-helmet` |
| **6. Large High-Res (`2560 × 1920`)** | `1920 × 2560 × 3` | `1920 × 2560 × 3` | `True` | `13.3 FPS` (`75.2 ms`) | `4 wearing helmet / 2 no-helmet` |

- **Bad Inputs Tested (`None`, empty numpy array, corrupted non-image file)**: All three return a clear, friendly notice without crashing (`bad_inputs_gracefully_handled_without_crash: true`).

![SiteSentinel Web App — Image Upload Mode](webapp_image_mode.jpg)

---

## 3. Video Upload Mode Verification (Point 3)

- **Short Video (`video4_multi_person_mixed.mp4`, `20.0s`, `200` frames @ `10.0 FPS`)**:
  - Processed at **`23.1 FPS` End-to-End** with a live `gr.Progress()` bar.
  - Confirmed **`2` violations** (`Frame 28` at `2.8s` and `Frame 138` at `13.8s`) — **exact match to Checkpoint 6's CLI script**.
  - Output MP4 has **`200` frames at `10.0 FPS` (`20.0s`)**, matching the input frame count and frame rate so playback is neither sped up nor slowed down (`playback_timing_preserved: true`).
- **Second Video Upload (`video1_all_helmets.mp4`)**:
  - Uploading a second video immediately creates a fresh `ViolationEngine` instance and reports **`0 in video`**, confirming counts from previous videos never carry over (`second_video_starts_fresh_without_carryover: true`).
- **Longer Video (`60.0s`, `600` frames = 1 full minute)**:
  - Processed all `600` frames at **`24.3 FPS` End-to-End** without slowdown.
- **Size/Length Guard & Corrupted Video Handling**:
  - Enforces a clear `200 MB` / `3,600`-frame (`2 min`) limit with an informative message, and handles corrupted non-video files gracefully (`corrupted_video_handled_gracefully: true`).

![SiteSentinel Web App — Video Upload Mode](webapp_video_mode.jpg)

### 20-Second Full Video Run GIF (`docs/webapp_video_run.gif`)

![SiteSentinel Web App Video Run GIF](webapp_video_run.gif)

---

## 4. Webcam Mode, Controls, State & Usability (Points 4, 5, 6 & 7)

1. **Webcam Mode (`Point 4`)**:
   - Browser webcam streaming (`streaming=True`) runs through `_WEBCAM_ENGINE` at **`23.4 FPS` (`49.3 ms`)** and triggers a confirmed violation on the 8th consecutive frame.
   - If camera permission is denied or no stream is active (`None`), the UI displays a clear instruction explaining how to enable camera access in the browser address bar.
2. **Controls & Side Panel (`Point 5`)**:
   - Moving the Confidence Slider on the same multi-worker image from **`0.25` → `0.50` → `0.75`** monotonically decreases total detections from **`6` (`4` helmet, `2` no-helmet) → `5` (`4` helmet, `1` no-helmet) → `1` (`1` helmet, `0` no-helmet)** (`detections_decrease_monotonically_with_higher_conf: true`).
   - Includes a direct **Download CSV Violation Log (`logs/violations.csv`)** widget (`gr.File`), **Evidence Photo Gallery**, and **Violation Log Table**.
3. **State & Memory Robustness (`Point 6`)**:
   - Switching tabs triggers `on_mode_tab_switch()`, resetting per-run counters so nothing sticks from the previous mode (`tab_switch_resets_per_run_counters: true`).
   - Temporary video output directories are managed by a bounded ring buffer (`_TEMP_VIDEO_DIRS`, `MAX_TEMP_DIRS = 5`) that automatically deletes older temp folders so disk usage never grows over long sessions (`temp_cleanup_verified: true`).
4. **First-Time User Usability (`Point 7`)**:
   - Clear page title, one-liner summary, plain-language instructions at the top of every tab, 1-click sample images and videos, and a visible **"Known Limitations & Best Practices"** callout box.
