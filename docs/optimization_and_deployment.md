# Speed Optimization, ONNX Export & Cloud Deployment

This document records the before-and-after throughput (FPS) and accuracy (mAP@0.5, violation recall) benchmarks for our inference optimizations, along with instructions for deploying the Gradio web app to Hugging Face Spaces.

---

## 1. Benchmark Methodology

Each configuration was benchmarked across the full SiteSentinel video pipeline (210 frames across `assets/sample_construction_video.mp4` [640x640, 30 FPS, 120 frames] and `assets/sample_field_inspection_video.mp4` [800x600, 24 FPS, 90 frames], averaged over 2 runs after warm-up):

$$\text{End-to-End Frame Time} = t_{\text{decode}} + t_{\text{inference / stride}} + t_{\text{IoU dedup}} + t_{\text{state machine}} + t_{\text{HUD draw}} + t_{\text{MP4 encode}}$$

We tested three hardware profiles via [`scripts/benchmark_optimizations.py`](../scripts/benchmark_optimizations.py):
1. **`cpu_2t` (2-Thread CPU):** Limits PyTorch and ONNX Runtime intra-op thread pools to 2 threads, matching a free Hugging Face Space (`cpu-basic`, 2 vCPU, 16 GB RAM).
2. **`cpu_all` (Multi-Thread CPU):** Default local CPU thread pool on Apple M4.
3. **`mps` (Apple M4 GPU):** Hardware-accelerated local GPU profile.

---

## 2. Throughput Benchmarks

![Speed vs Accuracy Trade-Off](optimization_fps_comparison.png)

### A. 2-Thread CPU Profile (`cpu_2t`)

| Configuration | Backend & Weights | `imgsz` | Stride (`skip`) | Model-Only FPS (`ms/call`) | End-to-End FPS | Speedup | Test mAP@0.5 | 5-Video Violation Recall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A. Baseline** | PyTorch (`best.pt`) | 640 | 1 | 8.91 FPS (114.1 ms) | **8.62 FPS** | 1.00x | 84.03% | 100.0% (5/5, 0 FA) |
| **B1. Input Size 480** | PyTorch (`best.pt`) | 480 | 1 | 20.50 FPS (48.9 ms) | **19.27 FPS** | 2.24x | 83.81% (-0.22%) | 100.0% (5/5, 0 FA) |
| **B2. Input Size 416** | PyTorch (`best.pt`) | 416 | 1 | 28.03 FPS (35.7 ms) | **25.93 FPS** | 3.01x | 82.16% (-1.87%) | 100.0% (5/5, 0 FA) |
| **B3. Input Size 320** | PyTorch (`best.pt`) | 320 | 1 | 37.23 FPS (27.0 ms) | **33.38 FPS** | 3.87x | 77.85% (-6.18%) | 80.0% (4/5, 1 miss) |
| **C1. Frame Stride 2** | PyTorch (`best.pt`) | 640 | 2 | 13.25 FPS (75.5 ms) | **24.55 FPS** | 2.85x | 84.03% | 100.0% (5/5, 0 FA) |
| **C2. Frame Stride 3** | PyTorch (`best.pt`) | 640 | 3 | 13.32 FPS (75.1 ms) | **35.74 FPS** | 4.15x | 84.03% | 100.0% (5/5, 0 FA) |
| **D1. ONNX Dynamic** | ONNX Runtime (`best.onnx`) | 640 | 1 | 10.18 FPS (98.2 ms) | **9.86 FPS** | 1.14x | 84.03% (0.00%) | 100.0% (5/5, 0 FA) |
| **D2. ONNX Static** | ONNX Runtime (`best_640_static.onnx`) | 640 | 1 | 12.80 FPS (78.1 ms) | **12.27 FPS** | 1.42x | 84.03% (0.00%) | 100.0% (5/5, 0 FA) |
| **E1. Combined (Default CPU)** | **ONNX Runtime (`best.onnx`)** | **480** | **2** | **16.95 FPS (59.1 ms)** | **30.45 FPS** | **3.53x** | **83.81% (-0.22%)** | **100.0% (5/5, 0 FA)** |
| **E2. Combined (`ONNX + 416 + skip=2`)** | ONNX Runtime (`best.onnx`) | 416 | 2 | 21.63 FPS (46.2 ms) | **37.75 FPS** | 4.38x | 82.16% (-1.87%) | 100.0% (5/5, 0 FA) |
| **E3. Combined (`ONNX + 416 + skip=3`)** | ONNX Runtime (`best.onnx`) | 416 | 3 | 19.46 FPS (51.5 ms) | **48.22 FPS** | 5.59x | 82.16% (-1.87%) | 100.0% (5/5, 0 FA) |

---

### B. Multi-Thread CPU (`cpu_all`) & Apple M4 GPU (`mps`)

| Configuration | `cpu_2t` E2E FPS | `cpu_all` E2E FPS | `mps` (M4 GPU) E2E FPS | `mps` Model-Only FPS (`ms/call`) |
| :--- | :---: | :---: | :---: | :---: |
| **A. Baseline (`PyTorch, imgsz=640, skip=1`)** | 8.62 FPS (1.00x) | 10.93 FPS (1.00x) | **27.38 FPS** (1.00x) | 30.00 FPS (33.3 ms) |
| **B1. Input Size 480 (`skip=1`)** | 19.27 FPS (2.24x) | 18.48 FPS (1.69x) | **32.94 FPS** (1.20x) | 36.97 FPS (27.3 ms) |
| **B2. Input Size 416 (`skip=1`)** | 25.93 FPS (3.01x) | 23.68 FPS (2.17x) | **43.61 FPS** (1.59x) | 50.45 FPS (19.8 ms) |
| **B3. Input Size 320 (`skip=1`)** | 33.38 FPS (3.87x) | 31.95 FPS (2.92x) | **54.58 FPS** (1.99x) | 65.31 FPS (15.3 ms) |
| **C1. Frame Stride 2 (`imgsz=640`)** | 24.55 FPS (2.85x) | 19.84 FPS (1.82x) | **52.90 FPS** (1.93x) | 31.54 FPS (31.7 ms) |
| **C2. Frame Stride 3 (`imgsz=640`)** | 35.74 FPS (4.15x) | 30.84 FPS (2.82x) | **73.39 FPS** (2.68x) | 31.56 FPS (31.7 ms) |
| **E1. Combined (`ONNX, imgsz=480, skip=2`)** | **30.45 FPS (3.53x)** | **28.36 FPS (2.59x)** | - | - |
| **E2. Combined (`ONNX, imgsz=416, skip=2`)** | **37.75 FPS (4.38x)** | **33.00 FPS (3.02x)** | - | - |
| **E3. Combined (`ONNX, imgsz=416, skip=3`)** | **48.22 FPS (5.59x)** | **44.53 FPS (4.07x)** | - | - |

---

## 3. Accuracy Trade-Off Analysis (`data/test`: 500 Images, 2,555 Boxes)

| Backend | Weights File | `imgsz` | Precision | Recall | Test mAP@0.5 | Test mAP@0.5:0.95 | `helmet` AP@0.5 | `no_helmet` AP@0.5 | Delta vs. 640 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **PyTorch** | `models/best.pt` (21.45 MB) | 640 | 87.23% | 74.11% | **84.03%** | **45.75%** | 86.60% | 81.45% | Baseline |
| **ONNX Runtime** | `models/best.onnx` (45.10 MB) | 640 | 87.23% | 74.11% | **84.03%** | **45.75%** | 86.60% | 81.45% | 0.00% |
| **PyTorch** | `models/best.pt` | 480 | 86.94% | 75.28% | **83.81%** | **47.36%** | 86.73% | 80.90% | -0.22% mAP@0.5 |
| **ONNX Runtime** | `models/best.onnx` | 480 | 86.94% | 75.28% | **83.81%** | **47.36%** | 86.73% | 80.90% | -0.22% mAP@0.5 |
| **PyTorch** | `models/best.pt` | 416 | 86.28% | 73.19% | **82.16%** | **46.55%** | 86.31% | 78.00% | -1.87% mAP@0.5 |
| **ONNX Runtime** | `models/best.onnx` | 416 | 86.28% | 73.19% | **82.16%** | **46.55%** | 86.31% | 78.00% | -1.87% mAP@0.5 |
| **PyTorch** | `models/best.pt` | 320 | 84.38% | 70.44% | **77.85%** | **43.90%** | 83.00% | 72.70% | -6.18% mAP@0.5 |

### Takeaways
1. **Why `ONNX + imgsz=480 + skip=2` is used on CPU:**
   - Lowering input resolution from 640 to 480 cuts pixel count by 43.75% while losing only 0.22% mAP@0.5 (84.03% to 83.81%) and maintaining 100% violation recall (5/5 true alerts, 0 false alarms).
   - Running detection on every 2nd frame (`skip=2`) and reusing bounding boxes on the intervening frame increases 2-thread CPU throughput from 8.62 FPS to 30.45 FPS (3.53x speedup).
2. **Resolution Floor (`imgsz=320`):**
   - At `imgsz=320`, `no_helmet` AP@0.5 drops by 8.75 percentage points (81.45% to 72.70%) and misses one violation in Video 4 because distant worker heads shrink below 12x12 pixels.

---

## 4. Hugging Face Spaces Deployment

### Prepared Files
* **[`requirements.txt`](../requirements.txt):** Pulls CPU-only PyTorch wheels, `ultralytics-opencv-headless`, `opencv-python-headless`, `onnxruntime`, and `imageio-ffmpeg` for browser H.264 video transcoding.
* **[`packages.txt`](../packages.txt):** Installs `libgl1` and `libglib2.0-0` inside the Linux container.
* **[`scripts/export_onnx.py`](../scripts/export_onnx.py):** Exports `models/best.pt` to `models/best.onnx`.
* **[`scripts/deploy_hf_space.py`](../scripts/deploy_hf_space.py):** Stages the runtime files and pushes them to Hugging Face Spaces via `huggingface_hub.HfApi`.

### Deployment Steps
```bash
# 1. Export ONNX weights (if not already exported)
python3 scripts/export_onnx.py

# 2. Authenticate with a Hugging Face write token
hf auth login

# 3. Create & upload the Gradio Space
python3 scripts/deploy_hf_space.py
```
