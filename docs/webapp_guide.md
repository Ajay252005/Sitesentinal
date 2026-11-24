# Checkpoint 7: SiteSentinel Gradio Web Application Guide

This document describes the architecture, three detection modes, sidebar telemetry, singleton model caching, and local verification of the **SiteSentinel Web App** ([`src/app.py`](../src/app.py) / [`app.py`](../app.py)).

---

## 1. Launching the Web App Locally

```bash
cd /Users/ajayparmar/SiteSentinal
python3 src/app.py
# Or from the repository root:
python3 app.py --port 7860
```

Then open **`http://127.0.0.1:7860`** in your browser.

---

## 2. Why Gradio & Singleton Model Loading

- **Framework Choice (`Gradio 6.32.0`)**: Gradio natively supports browser webcam frame streaming (`gr.Image(sources=["webcam"], streaming=True)`), HTML5 video upload/playback (`gr.Video`), interactive sliders, evidence galleries (`gr.Gallery`), and live DataFrame log tables (`gr.Dataframe`) in a single Python process without requiring external WebRTC TURN servers.
- **Singleton Model Loader (`get_model()`)**:
  - `models/best.pt` (`YOLOv8s`, `21.45 MB`) is loaded **only once** at startup into global singleton `_MODEL_INSTANCE` and warmed up on `mps` / `cuda` / `cpu`.
  - Automated verification ([`src/test_webapp.py`](../src/test_webapp.py)) confirmed `singleton_model_load_count == 1` across startup, image upload, 10 streamed webcam frames, and a 200-frame video upload.

---

## 3. Three Detection Modes & Sidebar Telemetry

| Mode (Tab) | Input | Processing Pipeline | Output & Sidebar Updates | Local Verification ([`data/checkpoint7_webapp_report.json`](../data/checkpoint7_webapp_report.json)) |
| :--- | :--- | :--- | :--- | :--- |
| **1. Image Upload** | Still photo upload or 1-click sample examples | Runs `get_model().predict()`, deduplicates same-head overlaps (`IoU >= 0.45`), draws green `helmet` & red `no_helmet` boxes + HUD, and optionally logs violations. | Annotated image, **`31.3 FPS` (`31.9 ms`)**, `4 compliant / 2 no-helmet`, live CSV table & gallery update. | `PASS` |
| **2. Video Upload** | `.mp4` video upload or 1-click labelled test videos | Runs multi-frame `ViolationEngine` (`confirm_frames=8`, `cooldown_frames=45`) across all frames, draws red warning banners on confirmed violations, saves timestamped evidence photos, appends to `logs/violations.csv`, and exports H.264 browser-playable MP4. | Annotated video player, **`26.8 FPS` End-to-End**, `2` confirmed violations in `video4_multi_person_mixed.mp4`, updated gallery & CSV table. | `PASS` |
| **3. Live Webcam** | Browser live webcam stream (`streaming=True`) or snapshot | Streams live webcam frames through persistent `_WEBCAM_ENGINE`, tracking consecutive `no_helmet` streak (`k/8f`) and cooldown across frames in real time. | Live annotated webcam feed, **`28.5 FPS` (`38.0 ms`)**, triggers alert on exact 8th consecutive frame, saves photo & CSV entry. | `PASS` |

### Sidebar Components
1. **Live / Average Speed (`FPS`)**: Shows real-time end-to-end FPS and per-frame latency in milliseconds.
2. **Total Confirmed Violations**: Live counter synced with `logs/violations.csv`.
3. **Workers Wearing Helmets (Compliant vs. No-Helmet)**: Shows live compliant and unprotected counts.
4. **Confidence Threshold Slider (`0.10–0.90`, default `0.35`)**: Dynamically adjusts detection sensitivity across all three modes.
5. **Consecutive Frames Slider (`1–20`, default `8`) & Cooldown Slider (`10–90`, default `45`)**: Tunes multi-frame violation confirmation live from the UI.
6. **Saved Violation Evidence Photos Gallery (`gr.Gallery`)**: Displays timestamped evidence photos saved in `violations/`.
7. **Violation Log Table (`gr.Dataframe`)**: Live view of `logs/violations.csv` with **Refresh Log** and **Clear Violation Log** buttons.
