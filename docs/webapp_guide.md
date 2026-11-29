# Gradio Web Application Guide

This guide covers the architecture, features, and automated test suite for the SiteSentinel Gradio web interface ([`app.py`](../app.py) / [`src/app.py`](../src/app.py)), tested via [`src/test_webapp.py`](../src/test_webapp.py).

---

## 1. Running the Web App

```bash
python3 app.py --port 7860
# Or create a temporary public share URL:
python3 app.py --share
```

Key implementation details:
- **Singleton Model Loader (`get_model()`):** Loads `models/best.pt` (on GPU/MPS) or `models/best.onnx` (on CPU) once at startup and reuses it across requests.
- **Portable Paths:** All file paths resolve relative to `Path(__file__).resolve().parent.parent`, with automatic directory creation for `logs/violations.csv` and `violations/`.
- **Headless Server Compatibility:** Avoids `cv2.imshow` and uses `opencv-python-headless` plus `imageio-ffmpeg` so output videos are encoded to browser-compatible H.264 MP4 (`yuv420p`).

---

## 2. Photo Audit Mode

Tested across six image types (single helmet, bare-headed group, mixed crew, low light, tiny 64x64, and high-resolution 2560x1920) as well as empty or corrupted file inputs:

| Test Case | Input Shape | Output Shape | Aspect & RGB Preserved | Speed | Detection Summary |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Single Helmet (`002050_jpg`)** | 415 x 416 x 3 | 415 x 416 x 3 | Yes | 23.2 FPS | `1 wearing helmet / 0 no-helmet` |
| **2. Bare Head (`000540_jpg`)** | 415 x 416 x 3 | 415 x 416 x 3 | Yes | 15.1 FPS | `0 wearing helmet / 4 no-helmet` |
| **3. Mixed Crew (`005090_jpg`)** | 416 x 416 x 3 | 416 x 416 x 3 | Yes | 30.7 FPS | `4 wearing helmet / 3 no-helmet` |
| **4. Low Light (`000074_jpg`)** | 416 x 415 x 3 | 416 x 415 x 3 | Yes | 35.5 FPS | `1 wearing helmet / 0 no-helmet` |
| **5. Tiny (`64 x 64`)** | 64 x 64 x 3 | 64 x 64 x 3 | Yes | 43.7 FPS | `1 wearing helmet / 0 no-helmet` |
| **6. High-Res (`2560 x 1920`)** | 1920 x 2560 x 3 | 1920 x 2560 x 3 | Yes | 13.3 FPS | `3 wearing helmet / 4 no-helmet` |

![Web App Image Upload Mode](webapp_image_mode.jpg)

---

## 3. Video Stream Monitor Mode

- **Multi-Frame Tracking:** Runs each uploaded or sample video through a fresh `ViolationEngine` instance (8-frame confirmation, 45-frame cooldown) with a live progress bar.
- **Timing Preservation:** Preserves the source video's frame count and FPS in the annotated output MP4.
- **Session Isolation:** Uploading a new video resets per-video counters to zero while appending confirmed violations to `logs/violations.csv`.
- **Resource Guards:** Enforces a 200 MB / 3,600-frame limit and cleans up old temporary video folders using a bounded 5-directory ring buffer (`_TEMP_VIDEO_DIRS`).

![Web App Video Upload Mode](webapp_video_mode.jpg)

### Full Video Run Preview (`docs/webapp_video_run.gif`)

![Web App Video Run GIF](webapp_video_run.gif)

---

## 4. Live Webcam Mode & Controls

- **1-Second Live Scan Cycle:** Streams browser webcam frames (`streaming=True`), downscales frames over 768 px for low-latency transfer, and runs YOLOv8s + YOLOv8n-Pose head tracking + the MobileNetV3 headgear verifier.
- **Interactive Controls:** Sidebar sliders adjust the confidence threshold (`0.10-0.90`), confirmation frames (`1-20`), cooldown window (`10-90`), video inference resolution (`640/480/416/320`), and frame stride (`1-3`).
- **Evidence & CSV Export:** Displays saved violation snapshots in a gallery alongside the live CSV table and a download link for `logs/violations.csv`.
