# Checkpoint 8: Speed Optimization, ONNX Export & Hugging Face Spaces Deployment

This document records the before-and-after speed (`FPS`) and accuracy (`mAP@0.5`, `Violation Recall`) benchmarks for every optimization implemented in Checkpoint 8, along with the Hugging Face Spaces CPU deployment configuration.

---

## 1. Optimization Methodology

To ensure an honest, apples-to-apples comparison, every configuration was benchmarked across the full **SiteSentinel End-to-End Pipeline** (`210` frames across `assets/sample_construction_video.mp4` [`640×640`, `30 FPS`, `120` frames] and `assets/sample_field_inspection_video.mp4` [`800×600`, `24 FPS`, `90` frames], averaged over `2` full repeats after warm-up):

$$\text{End-to-End Frame Time} = t_{\text{decode}} + t_{\text{YOLO / skip-reuse}} + t_{\text{IoU dedup}} + t_{\text{8-frame state machine}} + t_{\text{HUD draw}} + t_{\text{MP4 encode}}$$

We tested three distinct hardware profiles via [`scripts/benchmark_optimizations.py`](../scripts/benchmark_optimizations.py):
1. **`cpu_2t` (2-Thread CPU — Free Hugging Face Space Target)**: Limits PyTorch and ONNX Runtime intra-op thread pools to `2` threads, matching the free Hugging Face Spaces `cpu-basic` (`2 vCPU`, `16 GB RAM`) container.
2. **`cpu_all` (Default Multi-Thread CPU)**: Uncapped local CPU thread pool on Apple M4.
3. **`mps` (Apple M4 GPU)**: Local hardware-accelerated reference profile.

---

## 2. Before vs. After FPS Table (Each Change Isolated & Combined)

![Checkpoint 8 Speed vs Accuracy Trade-Off](optimization_fps_comparison.png)

### A. 2-Thread CPU Profile (`cpu_2t` — Hugging Face Free Space Target)

| Configuration | Backend & Weights | Input Size (`imgsz`) | Frame Stride (`skip`) | Model-Only FPS (`ms/call`) | **End-to-End FPS** | **Speedup vs. Baseline** | Held-Out Test `mAP@0.5` | 5-Video Violation Recall (`Prec`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A. Baseline (Before Optimization)** | PyTorch (`best.pt`) | `640` | `1` (every frame) | `8.91 FPS` (`114.1 ms`) | **`8.62 FPS`** | **`1.00×`** | `84.03%` | `100.0%` (`5/5`, `0` FA) |
| **B1. Reduce Input Size → `480`** | PyTorch (`best.pt`) | `480` | `1` (every frame) | `20.50 FPS` (`48.9 ms`) | **`19.27 FPS`** | **`2.24×`** | `83.81%` (`-0.22%`) | `100.0%` (`5/5`, `0` FA) |
| **B2. Reduce Input Size → `416`** | PyTorch (`best.pt`) | `416` | `1` (every frame) | `28.03 FPS` (`35.7 ms`) | **`25.93 FPS`** | **`3.01×`** | `82.16%` (`-1.87%`) | `100.0%` (`5/5`, `0` FA) |
| **B3. Reduce Input Size → `320`** | PyTorch (`best.pt`) | `320` | `1` (every frame) | `37.23 FPS` (`27.0 ms`) | **`33.38 FPS`** | **`3.87×`** | `77.85%` (`-6.18%`) | `80.0%` (`4/5`, `1` miss) |
| **C1. Frame Skipping → Every 2nd Frame** | PyTorch (`best.pt`) | `640` | `2` (every 2nd) | `13.25 FPS` (`75.5 ms`) | **`24.55 FPS`** | **`2.85×`** | `84.03%` | `100.0%` (`5/5`, `0` FA) |
| **C2. Frame Skipping → Every 3rd Frame** | PyTorch (`best.pt`) | `640` | `3` (every 3rd) | `13.32 FPS` (`75.1 ms`) | **`35.74 FPS`** | **`4.15×`** | `84.03%` | `100.0%` (`5/5`, `0` FA) |
| **D1. ONNX Export (Dynamic Shape)** | ONNX Runtime (`best.onnx`) | `640` | `1` (every frame) | `10.18 FPS` (`98.2 ms`) | **`9.86 FPS`** | **`1.14×`** | `84.03%` (`0.00%` loss) | `100.0%` (`5/5`, `0` FA) |
| **D2. ONNX Export (Static `640×640`)** | ONNX Runtime (`best_640_static.onnx`) | `640` | `1` (every frame) | `12.80 FPS` (`78.1 ms`) | **`12.27 FPS`** | **`1.42×`** | `84.03%` (`0.00%` loss) | `100.0%` (`5/5`, `0` FA) |
| **E1. Combined (`ONNX + 480 + skip=2`) ★ Default CPU** | **ONNX Runtime (`best.onnx`)** | **`480`** | **`2` (every 2nd)** | **`16.95 FPS` (`59.1 ms`)** | **`30.45 FPS`** | **`3.53×`** | **`83.81%` (`-0.22%`)** | **`100.0%` (`5/5`, `0` FA)** |
| **E2. Combined (`ONNX + 416 + skip=2`)** | ONNX Runtime (`best.onnx`) | `416` | `2` (every 2nd) | `21.63 FPS` (`46.2 ms`) | **`37.75 FPS`** | **`4.38×`** | `82.16%` (`-1.87%`) | `100.0%` (`5/5`, `0` FA) |
| **E3. Combined (`ONNX + 416 + skip=3`)** | ONNX Runtime (`best.onnx`) | `416` | `3` (every 3rd) | `19.46 FPS` (`51.5 ms`) | **`48.22 FPS`** | **`5.59×`** | `82.16%` (`-1.87%`) | `100.0%` (`5/5`, `0` FA) |

---

### B. Apple M4 GPU (`mps`) & Multi-Thread CPU (`cpu_all`) Comparison

| Configuration | `cpu_2t` (2-Thread CPU) E2E FPS | `cpu_all` (Multi-Thread CPU) E2E FPS | `mps` (Apple M4 GPU) E2E FPS | `mps` Model-Only FPS (`ms/call`) |
| :--- | :---: | :---: | :---: | :---: |
| **A. Baseline (`PyTorch, imgsz=640, skip=1`)** | `8.62 FPS` (`1.00×`) | `10.93 FPS` (`1.00×`) | **`27.38 FPS`** (`1.00×`) | `30.00 FPS` (`33.3 ms`) |
| **B1. Reduce Input Size (`imgsz=480, skip=1`)** | `19.27 FPS` (`2.24×`) | `18.48 FPS` (`1.69×`) | **`32.94 FPS`** (`1.20×`) | `36.97 FPS` (`27.3 ms`) |
| **B2. Reduce Input Size (`imgsz=416, skip=1`)** | `25.93 FPS` (`3.01×`) | `23.68 FPS` (`2.17×`) | **`43.61 FPS`** (`1.59×`) | `50.45 FPS` (`19.8 ms`) |
| **B3. Reduce Input Size (`imgsz=320, skip=1`)** | `33.38 FPS` (`3.87×`) | `31.95 FPS` (`2.92×`) | **`54.58 FPS`** (`1.99×`) | `65.31 FPS` (`15.3 ms`) |
| **C1. Frame Skipping (`imgsz=640, skip=2`)** | `24.55 FPS` (`2.85×`) | `19.84 FPS` (`1.82×`) | **`52.90 FPS`** (`1.93×`) | `31.54 FPS` (`31.7 ms`) |
| **C2. Frame Skipping (`imgsz=640, skip=3`)** | `35.74 FPS` (`4.15×`) | `30.84 FPS` (`2.82×`) | **`73.39 FPS`** (`2.68×`) | `31.56 FPS` (`31.7 ms`) |
| **E1. Combined (`ONNX, imgsz=480, skip=2`)** | **`30.45 FPS` (`3.53×`)** | **`28.36 FPS` (`2.59×`)** | — *(CPU ONNX)* | — |
| **E2. Combined (`ONNX, imgsz=416, skip=2`)** | **`37.75 FPS` (`4.38×`)** | **`33.00 FPS` (`3.02×`)** | — *(CPU ONNX)* | — |
| **E3. Combined (`ONNX, imgsz=416, skip=3`)** | **`48.22 FPS` (`5.59×`)** | **`44.53 FPS` (`4.07×`)** | — *(CPU ONNX)* | — |

---

## 3. Accuracy & Violation-Logic Trade-Off Analysis

### Held-Out Test Set (`data/test`: `500` Images, `2,555` Boxes)

| Backend | Weights File | `imgsz` | Test Precision | Test Recall | **Test `mAP@0.5`** | **Test `mAP@0.5:0.95`** | `helmet` `AP@0.5` | `no_helmet` `AP@0.5` | Accuracy Delta vs. `640` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **PyTorch** | `models/best.pt` (`21.45 MB`) | `640` | `87.23%` | `74.11%` | **`84.03%`** | **`45.75%`** | `86.60%` | `81.45%` | Baseline (`0.00%`) |
| **ONNX Runtime** | `models/best.onnx` (`45.10 MB`) | `640` | `87.23%` | `74.11%` | **`84.03%`** | **`45.75%`** | `86.60%` | `81.45%` | **`0.00%` (Bit-exact parity)** |
| **PyTorch** | `models/best.pt` | `480` | `86.94%` | `75.28%` | **`83.81%`** | **`47.36%`** | `86.73%` | `80.90%` | **`-0.22%` `mAP@0.5`** (Negligible) |
| **ONNX Runtime** | `models/best.onnx` | `480` | `86.94%` | `75.28%` | **`83.81%`** | **`47.36%`** | `86.73%` | `80.90%` | **`-0.22%` `mAP@0.5`** (Negligible) |
| **PyTorch** | `models/best.pt` | `416` | `86.28%` | `73.19%` | **`82.16%`** | **`46.55%`** | `86.31%` | `78.00%` | `-1.87%` `mAP@0.5` (Small heads) |
| **ONNX Runtime** | `models/best.onnx` | `416` | `86.28%` | `73.19%` | **`82.16%`** | **`46.55%`** | `86.31%` | `78.00%` | `-1.87%` `mAP@0.5` (Small heads) |
| **PyTorch** | `models/best.pt` | `320` | `84.38%` | `70.44%` | **`77.85%`** | **`43.90%`** | `83.00%` | `72.70%` | `-6.18%` `mAP@0.5` (Drops distant workers) |

### Key Engineering Takeaways
1. **Why `ONNX + imgsz=480 + skip=2` is our default CPU profile**:
   - Dropping input resolution from `640` to `480` reduces pixel count by **`43.75%`** (`409,600 → 230,400` px) while losing only **`0.22%` `mAP@0.5`** (`84.03% → 83.81%`) and keeping **`100.0%` violation recall (`5/5` true alerts, `0` false alarms)** across the 5-video test suite.
   - Running YOLO on every 2nd frame (`skip=2`) and reusing the latest bounding boxes on the intervening frame advances the violation state machine at native video frame rate while lifting 2-thread CPU throughput from **`8.62 FPS` to `30.45 FPS` (`3.53×` speedup)**.
2. **When `imgsz=320` goes too far**:
   - Although `imgsz=320` reaches `33.38 FPS` without frame skipping, `no_helmet AP@0.5` drops by `-8.75%` (`81.45% → 72.70%`) and misses 1 real violation in `Video 4` (crowded distant crew) because `25×25 px` heads shrink below `12×12 px`.

---

## 4. Hugging Face Spaces Deployment (`CPU-Basic`)

### Deployment Files Prepared in This Repository
* **[`requirements.txt`](../requirements.txt)**: Configured specifically for cloud CPU deployment:
  - Uses `--extra-index-url https://download.pytorch.org/whl/cpu` so container builds pull lightweight CPU-only PyTorch wheels.
  - Uses `ultralytics-opencv-headless>=8.3.0` and `opencv-python-headless>=4.9.0` (avoiding `libGL.so.1` X11 errors on headless Linux containers).
  - Includes `onnxruntime>=1.17.0` for CPU ONNX acceleration and `imageio-ffmpeg>=0.5.1` so output videos are automatically transcoded to browser-compatible H.264 (`yuv420p`).
* **[`packages.txt`](../packages.txt)**: Declares `libgl1` and `libglib2.0-0` Debian packages for Hugging Face Spaces.
* **[`scripts/export_onnx.py`](../scripts/export_onnx.py)**: Exports `models/best.pt` to `models/best.onnx` (opset 17, slimmed with `onnxslim`).
* **[`scripts/deploy_hf_space.py`](../scripts/deploy_hf_space.py)**: Stages a minimal `~77 MB` deployment bundle (`app.py`, `src/`, `models/best.pt`, `models/best.onnx`, `assets/samples/`, `assets/violation_test_set/`, `requirements.txt`, `packages.txt`, and Space YAML header) and pushes it to Hugging Face Spaces via `huggingface_hub.HfApi`.

### One-Command Deployment Instructions
```bash
# 1. Export ONNX weights (if not already exported)
python3 scripts/export_onnx.py

# 2. Authenticate with a Hugging Face write token
hf auth login

# 3. Create & upload the Gradio Space (defaults to <your-username>/SiteSentinel)
python3 scripts/deploy_hf_space.py
```
