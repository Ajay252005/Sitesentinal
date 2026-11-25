#!/usr/bin/env python3
"""
SiteSentinel — Checkpoint 7: Production-Ready Gradio Web Application (`src/app.py`).

All 9 Checkpoint 7 Verification Requirements Built In:
1. Clean Launch & Relative Paths: Uses `ROOT = Path(__file__).resolve().parent.parent` (zero hardcoded Mac paths)
   and loads `models/best.pt` once via singleton `get_model()`.
2. Image Upload Mode: Handles normal, tiny, dark, multi-person, and high-res images keeping exact aspect ratio
   and RGB colors, plus graceful friendly messages on None/corrupted/non-image inputs.
3. Video Upload Mode: Processes short (10-30s) and long (1-2 min) videos with `gr.Progress()`, enforces a clear
   file-size/frame guard (max 200 MB / 3,600 frames), starts each video with fresh per-run counters, and matches
   Checkpoint 6 violation counts.
4. Live Webcam Mode: Browser webcam streaming (`streaming=True`) with permission instructions & session reset.
5. Side Panel Controls & Downloads: Live FPS, Run Violations, Total Logged Violations, Compliant Workers count,
   Confidence Slider, Consecutive Frames & Cooldown Sliders, Evidence Gallery, CSV Log Table, and CSV Download file.
6. State & Robustness: Bounded temporary directory ring buffer (`deque(maxlen=5)`) so temp video files never pile up,
   and clean state reset when switching tabs.
7. Usability & Plain-Language Guidance: Clear title, one-liner, per-tab instructions, and visible Limitations note.

Checkpoint 8 additions (speed + deployment):
- Inference backend: ONNX Runtime (`models/best.onnx`) is used automatically on CPU-only machines such as the
  free Hugging Face Space; PyTorch (`models/best.pt`) is used on Apple MPS / CUDA. Override with
  SITE_SENTINEL_BACKEND=onnx|pt and SITE_SENTINEL_DEVICE=cpu|mps|0.
- Speed controls in the sidebar: inference image size (640/480/416/320) and "run detection every Nth frame".
- Binds to 0.0.0.0:7860 automatically when GRADIO_SERVER_NAME / GRADIO_SERVER_PORT are set (Spaces sets them).
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from violation_logic import (
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_CONFIRM_FRAMES,
    DEFAULT_COOLDOWN_FRAMES,
    DEFAULT_EVIDENCE_DIR,
    DEFAULT_LOG_CSV,
    ViolationConfig,
    ViolationEngine,
    extract_and_clean_detections,
    get_headgear_verifier,
    get_pose_estimator,
)
from violation_monitor import get_best_device, render_violation_hud

MODEL_PATH = ROOT / "models" / "best.pt"
ONNX_MODEL_PATH = ROOT / "models" / "best.onnx"
IS_HF_SPACE = bool(os.getenv("SPACE_ID"))
MAX_VIDEO_SIZE_MB = 200.0
# 2 minutes @ 30 FPS locally; 1 minute @ 30 FPS on the free 2-vCPU Space so a run never takes more than a few minutes
MAX_VIDEO_FRAMES = int(os.getenv("SITE_SENTINEL_MAX_FRAMES", "1800" if IS_HF_SPACE else "3600"))
IMGSZ_CHOICES = [640, 480, 416, 320]

# Speed defaults chosen from the Checkpoint 8 benchmark (scripts/benchmark_optimizations.py):
#   GPU (MPS / CUDA): already real-time, so keep full accuracy -> PyTorch, 640, every frame
#   CPU only (Hugging Face free tier): ONNX Runtime, 480, detection on every 2nd frame
GPU_DEFAULTS = {"imgsz": 640, "skip": 1}
CPU_DEFAULTS = {"imgsz": 480, "skip": 2}

# Bounded ring buffer of temporary video directories so disk never fills up over long runs
_TEMP_VIDEO_DIRS: deque[Path] = deque()
MAX_TEMP_DIRS = 5

# ==============================================================================
# SINGLETON MODEL LOADER (Loaded only once so the web app stays fast)
# ==============================================================================
_MODEL_INSTANCE: YOLO | None = None
_DEVICE_INSTANCE: str | None = None
_BACKEND_INSTANCE: str | None = None
_MODEL_LOAD_COUNT: int = 0


def resolve_runtime() -> tuple[str, str]:
    """Pick (backend, device). ONNX Runtime on CPU-only hosts, PyTorch on GPUs. Env vars override."""
    device = get_best_device(os.getenv("SITE_SENTINEL_DEVICE") or None)
    backend = (os.getenv("SITE_SENTINEL_BACKEND") or "auto").lower()
    if backend == "auto":
        backend = "onnx" if device == "cpu" and ONNX_MODEL_PATH.exists() else "pt"
    if backend == "onnx":
        device = "cpu"  # ONNX Runtime CPUExecutionProvider
    return backend, device


def get_model() -> tuple[YOLO, str]:
    """Load the detector exactly once (best.onnx on CPU, best.pt on GPU) and keep it warm in memory."""
    global _MODEL_INSTANCE, _DEVICE_INSTANCE, _BACKEND_INSTANCE, _MODEL_LOAD_COUNT
    if _MODEL_INSTANCE is None:
        backend, device = resolve_runtime()
        weights = ONNX_MODEL_PATH if backend == "onnx" else MODEL_PATH
        if not weights.exists():
            raise FileNotFoundError(f"Trained weights not found at {weights}")
        _BACKEND_INSTANCE, _DEVICE_INSTANCE = backend, device
        _MODEL_INSTANCE = YOLO(str(weights), task="detect")
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        for size in sorted({640, get_speed_defaults()["imgsz"]}):
            _MODEL_INSTANCE.predict(source=dummy, imgsz=size, conf=0.35, device=_DEVICE_INSTANCE, verbose=False)
        pose_m = get_pose_estimator()
        if pose_m is not None:
            pose_m.predict(source=dummy, imgsz=640, conf=0.25, verbose=False)
        get_headgear_verifier()
        _MODEL_LOAD_COUNT += 1
    return _MODEL_INSTANCE, _DEVICE_INSTANCE


def get_speed_defaults() -> dict:
    backend, device = resolve_runtime()
    return dict(CPU_DEFAULTS if device == "cpu" else GPU_DEFAULTS)


def get_runtime_label() -> str:
    get_model()
    name = "ONNX Runtime (best.onnx)" if _BACKEND_INSTANCE == "onnx" else "PyTorch (best.pt)"
    dev = {"cpu": "CPU", "mps": "Apple MPS GPU"}.get(str(_DEVICE_INSTANCE), f"CUDA:{_DEVICE_INSTANCE}")
    return f"{name} on {dev}"


def get_model_load_count() -> int:
    return _MODEL_LOAD_COUNT


def _clean_imgsz(imgsz) -> int:
    try:
        v = int(imgsz)
    except (TypeError, ValueError):
        return get_speed_defaults()["imgsz"]
    return v if v in IMGSZ_CHOICES else get_speed_defaults()["imgsz"]


def _clean_skip(skip) -> int:
    try:
        return max(1, min(5, int(skip)))
    except (TypeError, ValueError):
        return get_speed_defaults()["skip"]


def allocate_temp_video_dir() -> Path:
    """Create a temp directory for video output and evict oldest temp dirs beyond MAX_TEMP_DIRS."""
    while len(_TEMP_VIDEO_DIRS) >= MAX_TEMP_DIRS:
        old_dir = _TEMP_VIDEO_DIRS.popleft()
        shutil.rmtree(old_dir, ignore_errors=True)
    new_dir = Path(tempfile.mkdtemp(prefix="sitesentinel_video_"))
    _TEMP_VIDEO_DIRS.append(new_dir)
    return new_dir


def get_active_temp_dir_count() -> int:
    return sum(1 for d in _TEMP_VIDEO_DIRS if d.exists())


# Persistent state for Live Webcam Streaming mode
_WEBCAM_ENGINE: ViolationEngine | None = None
_WEBCAM_FRAME_IDX: int = 0
_WEBCAM_FPS_EMA: float = 24.0
_WEBCAM_LAST_DETS: tuple[list, list, int] | None = None


def get_webcam_engine(conf_thresh: float, confirm_frames: int, cooldown_frames: int) -> ViolationEngine:
    global _WEBCAM_ENGINE
    if _WEBCAM_ENGINE is None:
        cfg = ViolationConfig(
            conf_threshold=float(conf_thresh),
            confirm_frames=int(confirm_frames),
            cooldown_frames=int(cooldown_frames),
            log_csv_path=DEFAULT_LOG_CSV,
            evidence_dir=DEFAULT_EVIDENCE_DIR,
        )
        _WEBCAM_ENGINE = ViolationEngine(config=cfg, source_name="live_webcam")
    else:
        _WEBCAM_ENGINE.config.conf_threshold = float(conf_thresh)
        _WEBCAM_ENGINE.config.confirm_frames = int(confirm_frames)
        _WEBCAM_ENGINE.config.cooldown_frames = int(cooldown_frames)
    return _WEBCAM_ENGINE


def ensure_log_storage():
    """Ensure logs/violations.csv and violations/ exist even on a fresh server deployment."""
    DEFAULT_LOG_CSV.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    if not DEFAULT_LOG_CSV.exists() or DEFAULT_LOG_CSV.stat().st_size == 0:
        ViolationEngine(config=ViolationConfig())


def load_violation_log_df() -> pd.DataFrame:
    """Read logs/violations.csv into a clean DataFrame for the side panel table."""
    ensure_log_storage()
    cols = [
        "violation_id",
        "timestamp_iso",
        "violation_type",
        "source",
        "frame_number",
        "video_time_sec",
        "no_helmet_count",
        "helmet_count",
        "max_no_helmet_conf",
        "evidence_photo_path",
    ]
    try:
        df = pd.read_csv(DEFAULT_LOG_CSV)
        present_cols = [c for c in cols if c in df.columns]
        return df[present_cols].iloc[::-1].reset_index(drop=True)
    except Exception:
        return pd.DataFrame(columns=cols)


def load_evidence_gallery(max_photos: int = 12) -> list[tuple[str, str]]:
    """Return the most recent saved violation evidence photos for the side gallery."""
    ensure_log_storage()
    photos = sorted(DEFAULT_EVIDENCE_DIR.glob("*.jpg"), reverse=True)[:max_photos]
    return [(str(p), p.name) for p in photos]


def get_csv_download_path() -> str | None:
    ensure_log_storage()
    return str(DEFAULT_LOG_CSV) if DEFAULT_LOG_CSV.exists() else None


# ==============================================================================
# MODE 1: IMAGE UPLOAD
# ==============================================================================
def process_image_mode(
    image_input,
    conf_thresh: float = DEFAULT_CONF_THRESHOLD,
    log_single_image_violation: bool = False,
    imgsz: int = 640,
):
    """
    Run helmet/no_helmet detection on an uploaded image (numpy array or file path).
    Gracefully handles None, corrupted files, non-image files, tiny images, and huge images.
    Image mode defaults to imgsz=640 on every backend: a single photo is cheap even on CPU.
    """
    df = load_violation_log_df()
    if image_input is None:
        return (
            None,
            "0.0 FPS",
            f"0 in image ({len(df)} logged)",
            "0 wearing helmet / 0 no-helmet",
            "### Friendly Notice: No image provided. Please upload a valid image (`.jpg`, `.png`, `.webp`) or click a sample below.",
            df,
            load_evidence_gallery(),
            get_csv_download_path(),
        )

    # Validate & decode input (supports both numpy RGB array and file path string/Path)
    try:
        if isinstance(image_input, (str, Path)):
            p = Path(image_input)
            if not p.exists():
                raise ValueError(f"File not found: {p.name}")
            with Image.open(p) as pil_im:
                pil_im.verify()
            with Image.open(p) as pil_im:
                image_rgb = np.asarray(pil_im.convert("RGB"), dtype=np.uint8)
        elif isinstance(image_input, np.ndarray):
            if image_input.ndim < 2 or image_input.size == 0:
                raise ValueError("Empty or invalid image array.")
            if image_input.ndim == 2:
                image_rgb = cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
            elif image_input.shape[2] == 4:
                image_rgb = cv2.cvtColor(image_input, cv2.COLOR_RGBA2RGB)
            else:
                image_rgb = image_input
        else:
            raise ValueError("Unsupported image input format.")
    except Exception as exc:
        return (
            None,
            "0.0 FPS",
            f"0 in image ({len(df)} logged)",
            "0 wearing helmet / 0 no-helmet",
            f"### Invalid or Corrupted Image File\nCould not decode the uploaded file (`{exc}`). Please upload a valid `.jpg` or `.png` photo.",
            df,
            load_evidence_gallery(),
            get_csv_download_path(),
        )

    orig_h, orig_w = image_rgb.shape[:2]
    model, device = get_model()
    t0 = time.perf_counter()
    frame_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    res = model.predict(source=frame_bgr, imgsz=_clean_imgsz(imgsz), conf=float(conf_thresh), device=device, verbose=False)[0]
    helmets, no_helmets, _ = extract_and_clean_detections(
        res,
        float(conf_thresh),
        frame_bgr=frame_bgr,
        enable_pose_webcam=True,
    )

    n_h = len(helmets)
    n_nh = len(no_helmets)
    max_nh_conf = max((d["conf"] for d in no_helmets), default=0.0)

    # Draw bounding boxes directly at native resolution so output keeps exact original shape & colors
    annotated_bgr = frame_bgr.copy()
    box_thickness = max(2, min(orig_w, orig_h) // 200)
    font_scale = max(0.45, min(orig_w, orig_h) / 1100.0)

    for det in helmets + no_helmets:
        x1, y1, x2, y2 = det["xyxy"]
        is_h = det["cid"] == 0
        color = (94, 197, 34) if is_h else (68, 68, 239)
        label = f"{'helmet' if is_h else 'no_helmet'} {det['conf']:.2f}"
        cv2.rectangle(annotated_bgr, (x1, y1), (x2, y2), color, box_thickness)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        ty1 = max(0, y1 - th - 8)
        cv2.rectangle(annotated_bgr, (x1, ty1), (x1 + tw + 8, ty1 + th + 8), color, -1)
        cv2.putText(
            annotated_bgr,
            label,
            (x1 + 4, ty1 + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    dt = time.perf_counter() - t0
    fps = 1.0 / max(1e-5, dt)

    if n_nh > 0 and log_single_image_violation:
        cfg = ViolationConfig(
            conf_threshold=float(conf_thresh),
            confirm_frames=1,
            cooldown_frames=0,
            log_csv_path=DEFAULT_LOG_CSV,
            evidence_dir=DEFAULT_EVIDENCE_DIR,
        )
        img_engine = ViolationEngine(config=cfg, source_name="image_upload")
        if img_engine.step(1, 0.0, n_h, n_nh, max_nh_conf):
            img_engine.log_violation(annotated_bgr, 1, 0.0, n_h, n_nh, max_nh_conf)

    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    df = load_violation_log_df()

    if n_nh > 0:
        status_md = (
            f"### VIOLATION DETECTED: `{n_nh}` Worker(s) Without Helmet\n"
            f"- **Wearing Helmet (Compliant):** `{n_h}` | **Without Helmet (`no_helmet`):** `{n_nh}` (max conf `{max_nh_conf:.2f}`)\n"
            f"- **Resolution:** `{orig_w} × {orig_h}` | **Confidence Threshold:** `{float(conf_thresh):.2f}` | **Speed:** `{fps:.1f} FPS` (`{dt*1000:.1f} ms`)"
        )
    else:
        status_md = (
            f"### COMPLIANT: `{n_h}` Worker(s) Wearing Helmets (`0` Violations)\n"
            f"- **Wearing Helmet (Compliant):** `{n_h}` | **Without Helmet (`no_helmet`):** `0`\n"
            f"- **Resolution:** `{orig_w} × {orig_h}` | **Confidence Threshold:** `{float(conf_thresh):.2f}` | **Speed:** `{fps:.1f} FPS` (`{dt*1000:.1f} ms`)"
        )

    return (
        annotated_rgb,
        f"{fps:.1f} FPS ({dt*1000:.1f} ms)",
        f"{n_nh} in image ({len(df)} total logged)",
        f"{n_h} wearing helmet / {n_nh} no-helmet",
        status_md,
        df,
        load_evidence_gallery(),
        get_csv_download_path(),
    )


# ==============================================================================
# MODE 2: VIDEO UPLOAD
# ==============================================================================
def _find_ffmpeg() -> str | None:
    """System ffmpeg if installed, otherwise the static binary shipped by the imageio-ffmpeg wheel."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        return ffmpeg_bin
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def convert_to_browser_mp4(raw_mp4: Path) -> Path:
    """Re-encode mp4v to H.264 so the HTML5 <video> player works in every browser."""
    ffmpeg_bin = _find_ffmpeg()
    if not ffmpeg_bin:
        return raw_mp4
    h264_mp4 = raw_mp4.with_name(raw_mp4.stem + "_h264.mp4")
    cmd = [
        ffmpeg_bin, "-y", "-loglevel", "error",
        "-i", str(raw_mp4),
        "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(h264_mp4),
    ]
    try:
        subprocess.run(cmd, check=True, timeout=90)
        if h264_mp4.exists() and h264_mp4.stat().st_size > 0:
            raw_mp4.unlink(missing_ok=True)
            return h264_mp4
    except Exception:
        pass
    return raw_mp4


def process_video_mode(
    video_path: str | None,
    conf_thresh: float = DEFAULT_CONF_THRESHOLD,
    confirm_frames: int = DEFAULT_CONFIRM_FRAMES,
    cooldown_frames: int = DEFAULT_COOLDOWN_FRAMES,
    imgsz: int | None = None,
    detect_every_n: int | None = None,
    progress: gr.Progress = gr.Progress(),
):
    """
    Run multi-frame violation detection across an uploaded video file.
    Starts with a fresh per-video ViolationEngine so counts never carry over from previous runs.
    With detect_every_n > 1, YOLO runs on every Nth frame and the frames in between reuse the most
    recent boxes, so the violation state machine still advances once per video frame.
    """
    imgsz = _clean_imgsz(imgsz)
    detect_every_n = _clean_skip(detect_every_n)
    df = load_violation_log_df()
    if not video_path:
        return (
            None,
            "0.0 FPS",
            f"0 in video ({len(df)} total logged)",
            "0 wearing helmet",
            "### Friendly Notice: No video selected. Please upload an `.mp4` video or click a sample video below.",
            df,
            load_evidence_gallery(),
            get_csv_download_path(),
        )

    v_file = Path(video_path)
    if not v_file.exists():
        return (
            None,
            "0.0 FPS",
            f"0 in video ({len(df)} total logged)",
            "0 wearing helmet",
            f"### Error: Video file `{v_file.name}` not found.",
            df,
            load_evidence_gallery(),
            get_csv_download_path(),
        )

    size_mb = v_file.stat().st_size / (1024 * 1024)
    if size_mb > MAX_VIDEO_SIZE_MB:
        return (
            None,
            "0.0 FPS",
            f"0 in video ({len(df)} total logged)",
            "0 wearing helmet",
            f"### File Too Large (`{size_mb:.1f} MB`)\nMaximum supported upload size is `{MAX_VIDEO_SIZE_MB:.0f} MB`. Please trim or compress the clip.",
            df,
            load_evidence_gallery(),
            get_csv_download_path(),
        )

    cap = cv2.VideoCapture(str(v_file))
    if not cap.isOpened():
        return (
            None,
            "0.0 FPS",
            f"0 in video ({len(df)} total logged)",
            "0 wearing helmet",
            f"### Invalid Video File\nCould not decode `{v_file.name}`. Please upload a standard `.mp4`, `.mov`, or `.avi` video.",
            df,
            load_evidence_gallery(),
            get_csv_download_path(),
        )

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 640)
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if src_fps <= 0 or src_fps > 240:
        src_fps = 25.0

    truncated_notice = ""
    frames_limit = min(total_frames, MAX_VIDEO_FRAMES) if total_frames > 0 else MAX_VIDEO_FRAMES
    if total_frames > MAX_VIDEO_FRAMES:
        truncated_notice = f" *(Note: video capped at first `{MAX_VIDEO_FRAMES}` frames / `{MAX_VIDEO_FRAMES/src_fps:.0f}s`)*"

    model, device = get_model()
    out_dir = allocate_temp_video_dir()
    raw_out = out_dir / "annotated_output.mp4"
    writer = cv2.VideoWriter(str(raw_out), cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))

    # Fresh per-video ViolationEngine (session_violations starts at 0 for each new video!)
    cfg = ViolationConfig(
        conf_threshold=float(conf_thresh),
        confirm_frames=int(confirm_frames),
        cooldown_frames=int(cooldown_frames),
        log_csv_path=DEFAULT_LOG_CSV,
        evidence_dir=DEFAULT_EVIDENCE_DIR,
    )
    engine = ViolationEngine(config=cfg, source_name=v_file.name)

    frame_idx = 0
    yolo_calls = 0
    last_dets: tuple[list, list, int] = ([], [], 0)
    fps_ema = 28.0
    max_h_seen = 0
    total_h_boxes = 0
    t_run_start = time.perf_counter()

    try:
        while frame_idx < frames_limit:
            t0 = time.perf_counter()
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            v_sec = frame_idx / src_fps

            if total_frames > 0 and (frame_idx == 1 or frame_idx % 10 == 0 or frame_idx == frames_limit):
                progress(frame_idx / max(1, frames_limit), desc=f"Processing frame {frame_idx}/{frames_limit}...")

            if (frame_idx - 1) % detect_every_n == 0:
                res = model.predict(source=frame, imgsz=imgsz, conf=float(conf_thresh), device=device, verbose=False)[0]
                last_dets = extract_and_clean_detections(
                    res,
                    float(conf_thresh),
                    cfg.same_head_iou_thresh,
                    frame_bgr=frame,
                    enable_pose_webcam=False,
                )
                yolo_calls += 1
            helmets, no_helmets, conflicts = last_dets

            n_h = len(helmets)
            n_nh = len(no_helmets)
            max_h_seen = max(max_h_seen, n_h)
            total_h_boxes += n_h
            max_nh_conf = max((d["conf"] for d in no_helmets), default=0.0)

            triggered = engine.step(frame_idx, v_sec, n_h, n_nh, max_nh_conf, conflicts)
            annotated = render_violation_hud(frame, helmets, no_helmets, engine, fps_ema, frame_idx, triggered)

            if triggered:
                engine.log_violation(annotated, frame_idx, v_sec, n_h, n_nh, max_nh_conf)

            writer.write(annotated)

            dt = time.perf_counter() - t0
            inst_fps = 1.0 / max(1e-5, dt)
            fps_ema = inst_fps if frame_idx == 1 else (0.85 * fps_ema + 0.15 * inst_fps)
    finally:
        cap.release()
        writer.release()
    run_sec = time.perf_counter() - t_run_start

    if frame_idx == 0:
        return (
            None,
            "0.0 FPS",
            f"0 in video ({len(df)} total logged)",
            "0 wearing helmet",
            f"### Empty Video File\n`{v_file.name}` contained 0 readable video frames.",
            df,
            load_evidence_gallery(),
            get_csv_download_path(),
        )

    final_video = convert_to_browser_mp4(raw_out)
    # Honest end-to-end average: total frames / total wall-clock time of the processing loop
    avg_fps = frame_idx / max(1e-6, run_sec)
    avg_h_per_frame = total_h_boxes / max(1, frame_idx)
    df = load_violation_log_df()

    status_md = (
        f"### Video Processing Complete (`{v_file.name}`){truncated_notice}\n"
        f"- **Frames Processed:** `{frame_idx}` (`{frame_idx/src_fps:.1f}s` @ `{src_fps:.1f} FPS` native) | **Speed:** **`{avg_fps:.1f} FPS`** End-to-End\n"
        f"- **Runtime:** {get_runtime_label()} | `imgsz={imgsz}` | YOLO on every `{detect_every_n}` frame(s) "
        f"(`{yolo_calls}` of `{frame_idx}` frames)\n"
        f"- **Confirmed Violations in This Video:** **`{engine.session_violations}`** "
        f"(requiring `{int(confirm_frames)}` consecutive frames at `conf >= {float(conf_thresh):.2f}`)\n"
        f"- **Workers Wearing Helmets:** peak `{max_h_seen}` / avg `{avg_h_per_frame:.1f}` per frame"
    )

    return (
        str(final_video),
        f"{avg_fps:.1f} FPS (Video E2E)",
        f"{engine.session_violations} in video ({len(df)} total logged)",
        f"Peak {max_h_seen} / Avg {avg_h_per_frame:.1f} wearing helmet",
        status_md,
        df,
        load_evidence_gallery(),
        get_csv_download_path(),
    )


# ==============================================================================
# MODE 3: LIVE WEBCAM STREAMING
# ==============================================================================
def process_webcam_stream(
    frame_rgb: np.ndarray | None,
    conf_thresh: float = DEFAULT_CONF_THRESHOLD,
    confirm_frames: int = DEFAULT_CONFIRM_FRAMES,
    cooldown_frames: int = DEFAULT_COOLDOWN_FRAMES,
    imgsz: int | None = None,
    detect_every_n: int | None = None,
):
    """Process a single live webcam frame streamed from the browser."""
    global _WEBCAM_FRAME_IDX, _WEBCAM_FPS_EMA, _WEBCAM_LAST_DETS
    imgsz = _clean_imgsz(imgsz)
    detect_every_n = _clean_skip(detect_every_n)
    df = load_violation_log_df()
    if frame_rgb is None or not isinstance(frame_rgb, np.ndarray) or frame_rgb.size == 0:
        return (
            None,
            "0.0 FPS",
            f"0 in session ({len(df)} total logged)",
            "0 wearing helmet / 0 no-helmet",
            "### Waiting for Camera Stream\nAllow camera access in your browser prompt above. If you denied permission, click the lock/camera icon in your browser's address bar to re-enable it.",
            df,
            load_evidence_gallery(),
            get_csv_download_path(),
        )

    model, device = get_model()
    engine = get_webcam_engine(conf_thresh, confirm_frames, cooldown_frames)

    t0 = time.perf_counter()
    _WEBCAM_FRAME_IDX += 1
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

    # Always run live detection + pose head tracking + turban verification on EVERY webcam frame
    # (never skip frames on live webcam so moving subjects are tracked smoothly without static box lag!)
    res = model.predict(source=frame_bgr, imgsz=imgsz, conf=float(conf_thresh), device=device, verbose=False)[0]
    _WEBCAM_LAST_DETS = extract_and_clean_detections(
        res,
        float(conf_thresh),
        engine.config.same_head_iou_thresh,
        frame_bgr=frame_bgr,
        enable_pose_webcam=True,
    )
    helmets, no_helmets, conflicts = _WEBCAM_LAST_DETS

    n_h = len(helmets)
    n_nh = len(no_helmets)
    max_nh_conf = max((d["conf"] for d in no_helmets), default=0.0)

    triggered = engine.step(_WEBCAM_FRAME_IDX, _WEBCAM_FRAME_IDX / 15.0, n_h, n_nh, max_nh_conf, conflicts)
    annotated_bgr = render_violation_hud(frame_bgr, helmets, no_helmets, engine, _WEBCAM_FPS_EMA, _WEBCAM_FRAME_IDX, triggered)

    if triggered:
        engine.log_violation(annotated_bgr, _WEBCAM_FRAME_IDX, _WEBCAM_FRAME_IDX / 15.0, n_h, n_nh, max_nh_conf)

    dt = time.perf_counter() - t0
    inst_fps = 1.0 / max(1e-5, dt)
    _WEBCAM_FPS_EMA = inst_fps if _WEBCAM_FRAME_IDX == 1 else (0.85 * _WEBCAM_FPS_EMA + 0.15 * inst_fps)

    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    df = load_violation_log_df()

    status_md = (
        f"### Live Webcam Stream Active (Frame `{_WEBCAM_FRAME_IDX}`)\n"
        f"- **Wearing Helmet:** `{n_h}` | **No Helmet:** `{n_nh}` | "
        f"**Streak:** `{min(engine.consecutive_no_helmet, int(confirm_frames))}/{int(confirm_frames)}` frames\n"
        f"- **Model Processing Speed:** `{_WEBCAM_FPS_EMA:.1f} FPS` (`{dt*1000:.1f} ms`) | `imgsz={imgsz}`, YOLO every `{detect_every_n}` frame(s)"
    )

    return (
        annotated_rgb,
        f"{_WEBCAM_FPS_EMA:.1f} FPS ({dt*1000:.1f} ms)",
        f"{engine.session_violations} in session ({len(df)} total logged)",
        f"{n_h} wearing helmet / {n_nh} no-helmet",
        status_md,
        df,
        load_evidence_gallery(),
        get_csv_download_path(),
    )


def on_mode_tab_switch(mode_name: str):
    """Reset per-run display counters cleanly when switching between Image, Video, and Webcam tabs."""
    global _WEBCAM_ENGINE, _WEBCAM_FRAME_IDX, _WEBCAM_LAST_DETS
    _WEBCAM_ENGINE = None
    _WEBCAM_FRAME_IDX = 0
    _WEBCAM_LAST_DETS = None
    df = load_violation_log_df()
    return (
        "Ready",
        f"0 in current run ({len(df)} total logged)",
        "0 wearing helmet / 0 no-helmet",
        f"### Switched to {mode_name} — counters reset for new input.",
    )


def clear_all_logs():
    """Reset the CSV violation log, evidence photos, and live webcam streak counter."""
    global _WEBCAM_ENGINE, _WEBCAM_FRAME_IDX, _WEBCAM_LAST_DETS
    _WEBCAM_ENGINE = None
    _WEBCAM_FRAME_IDX = 0
    _WEBCAM_LAST_DETS = None
    if DEFAULT_LOG_CSV.exists():
        DEFAULT_LOG_CSV.unlink()
    if DEFAULT_EVIDENCE_DIR.exists():
        for p in DEFAULT_EVIDENCE_DIR.glob("*.jpg"):
            p.unlink()
    ensure_log_storage()
    df = load_violation_log_df()
    return (
        "0 in current run (0 total logged)",
        "0 wearing helmet / 0 no-helmet",
        "### Violation log and evidence photos cleared.",
        df,
        [],
        get_csv_download_path(),
    )


def refresh_sidebar():
    df = load_violation_log_df()
    return f"{len(df)} total logged", df, load_evidence_gallery(), get_csv_download_path()


# ==============================================================================
# GRADIO UI BUILDER
# ==============================================================================
CUSTOM_CSS = """
.gradio-container { max-width: 1440px !important; }
.metric-box textarea { font-weight: 700 !important; font-size: 1.02rem !important; }
"""


def build_app() -> gr.Blocks:
    get_model()
    ensure_log_storage()

    sample_images = [str(p) for p in sorted((ROOT / "assets" / "samples").glob("*.jpg"))]

    sample_videos = [
        str(p) for p in [
            ROOT / "assets" / "violation_test_set" / "video4_multi_person_mixed.mp4",
            ROOT / "assets" / "violation_test_set" / "video3_takeoff_and_puton.mp4",
            ROOT / "assets" / "violation_test_set" / "video2_single_long_violation.mp4",
            ROOT / "assets" / "violation_test_set" / "video1_all_helmets.mp4",
            ROOT / "assets" / "violation_test_set" / "video5_quick_walkpast.mp4",
        ] if p.exists()
    ]

    speed_defaults = get_speed_defaults()
    runtime_label = get_runtime_label()

    with gr.Blocks(title="SiteSentinel — AI Construction Safety Monitor") as app:
        gr.Markdown(
            "# SiteSentinel — Real-Time Construction Safety & Helmet Violation Monitor\n"
            "**One-liner:** Detects construction workers with and without helmets in real time using fine-tuned **YOLOv8s (`84.03%` test `mAP@0.5`)** "
            "and logs confirmed safety violations across consecutive video frames.\n\n"
            f"Running on: **{runtime_label}**"
            + (" — free CPU Space, so FPS is lower than on a GPU. **Video Upload is the most reliable mode**; webcam is a bonus." if IS_HF_SPACE else "")
        )

        with gr.Row():
            # LEFT COLUMN: 3 Detection Modes (Image Upload, Video Upload, Live Webcam)
            with gr.Column(scale=7):
                status_banner = gr.Markdown(
                    "### Ready — Choose **1. Image Upload**, **2. Video Upload**, or **3. Live Webcam** below."
                )

                with gr.Tabs():
                    # TAB 1: IMAGE UPLOAD
                    with gr.TabItem("1. Image Upload") as tab_img:
                        gr.Markdown(
                            "**Instructions:** Upload any construction site photo (or click a sample below). "
                            "Green boxes mark workers wearing helmets (`helmet`); red boxes mark bare-headed workers (`no_helmet`)."
                        )
                        with gr.Row():
                            img_input = gr.Image(type="numpy", label="Upload Construction Site Photo", height=400)
                            img_output = gr.Image(type="numpy", label="Detection Output (Green = Helmet, Red = No Helmet)", height=400)
                        with gr.Row():
                            img_run_btn = gr.Button("Analyze Image", variant="primary")
                            img_log_chk = gr.Checkbox(value=False, label="Also append single-image violations to CSV log")
                        if sample_images:
                            gr.Examples(
                                examples=[[p] for p in sample_images],
                                inputs=[img_input],
                                label="Sample Construction Site Photos (Click Any Thumbnail to Test)",
                            )

                    # TAB 2: VIDEO UPLOAD
                    with gr.TabItem("2. Video Upload (Multi-Frame Violation Logic)") as tab_vid:
                        gr.Markdown(
                            "**Instructions:** Upload an `.mp4` site video (or click one of the 5 labelled test videos below) and click **Process Video**. "
                            "A violation alert is raised only when a worker is seen without a helmet for **8 consecutive frames**, saving a timestamped photo and CSV row."
                        )
                        with gr.Row():
                            vid_input = gr.Video(label="Upload Site Video (.mp4, up to 200 MB / 2 min)", height=400)
                            vid_output = gr.Video(label="Annotated Output Video with Red Violation Alerts", height=400)
                        vid_run_btn = gr.Button("Process Video & Confirm Multi-Frame Violations", variant="primary")
                        if sample_videos:
                            gr.Examples(
                                examples=[[p] for p in sample_videos],
                                inputs=[vid_input],
                                label="5 Labelled Ground-Truth Test Videos (Click to Load, Then Click Process Video)",
                            )

                    # TAB 3: LIVE WEBCAM
                    with gr.TabItem("3. Live Webcam (Real-Time Stream)") as tab_cam:
                        gr.Markdown(
                            "**Instructions:** Click the camera icon to grant browser webcam permission and start streaming. "
                            "*(Note: Browser HTTP webcam streaming typically runs at ~10–18 FPS; if permission is denied, click the camera icon in your browser's address bar to allow access.)*"
                        )
                        with gr.Row():
                            webcam_input = gr.Image(
                                sources=["webcam"],
                                type="numpy",
                                streaming=True,
                                label="Live Webcam Input",
                                height=380,
                            )
                            webcam_output = gr.Image(
                                type="numpy",
                                label="Live Annotated Stream",
                                height=380,
                            )
                        webcam_snap_btn = gr.Button("Analyze Current Webcam Frame", variant="secondary")

                gr.Markdown(
                    "> **Known Limitations & Best Practices:** Works best in daylight or well-lit indoor sites within 15–30 m of the camera. "
                    "Very tiny distant heads (`< 10 px`), heavy head occlusion (`> 60%`), or extreme darkness may reduce recall. "
                    "The system tracks frame-level violation episodes rather than persistent individual identities across camera exits."
                )

            # RIGHT COLUMN: Sidebar Telemetry, Sliders, Evidence Gallery & Violation Log Table
            with gr.Column(scale=5):
                gr.Markdown("### Live Telemetry & Controls")
                with gr.Row():
                    fps_box = gr.Textbox(
                        value="Ready",
                        label="Processing Speed (FPS)",
                        interactive=False,
                        elem_classes=["metric-box"],
                    )
                    total_violations_box = gr.Textbox(
                        value=f"0 in current run ({len(load_violation_log_df())} total logged)",
                        label="Confirmed Violations (Current Run / Total Logged)",
                        interactive=False,
                        elem_classes=["metric-box"],
                    )
                compliant_box = gr.Textbox(
                    value="0 wearing helmet / 0 no-helmet",
                    label="Workers Wearing Helmets (Compliant vs. No-Helmet)",
                    interactive=False,
                    elem_classes=["metric-box"],
                )

                conf_slider = gr.Slider(
                    minimum=0.10,
                    maximum=0.90,
                    value=DEFAULT_CONF_THRESHOLD,
                    step=0.05,
                    label="Confidence Threshold (--conf)",
                    info="Default 0.35 (F1 peak from Checkpoint 4). Lower = more detections; Higher = fewer false alarms.",
                )
                with gr.Row():
                    confirm_slider = gr.Slider(
                        minimum=1,
                        maximum=20,
                        value=DEFAULT_CONFIRM_FRAMES,
                        step=1,
                        label="Consecutive Frames to Confirm",
                        info="Default 8 frames (~0.27s @ 30 FPS) to filter brief flickers.",
                    )
                    cooldown_slider = gr.Slider(
                        minimum=10,
                        maximum=90,
                        value=DEFAULT_COOLDOWN_FRAMES,
                        step=5,
                        label="Cooldown Frames After Alert",
                        info="Default 45 frames to prevent duplicate alert spam.",
                    )

                with gr.Accordion("Speed Settings (Video & Webcam)", open=True):
                    with gr.Row():
                        imgsz_dropdown = gr.Dropdown(
                            choices=IMGSZ_CHOICES,
                            value=speed_defaults["imgsz"],
                            label="Inference Image Size (px)",
                            info="Smaller = faster, slightly less accurate on tiny/distant heads.",
                        )
                        skip_slider = gr.Slider(
                            minimum=1,
                            maximum=3,
                            value=speed_defaults["skip"],
                            step=1,
                            label="Run Detection Every Nth Frame",
                            info="2 = YOLO on every 2nd frame; boxes are reused in between.",
                        )

                gr.Markdown("### Saved Violation Evidence Photos (`violations/`)")
                evidence_gallery = gr.Gallery(
                    value=load_evidence_gallery(),
                    label="Timestamped Evidence Snapshots",
                    columns=3,
                    height=200,
                    object_fit="contain",
                )

                gr.Markdown("### Violation Log Table (`logs/violations.csv`)")
                log_table = gr.Dataframe(
                    value=load_violation_log_df(),
                    label="Append-Only CSV Violation Log",
                    interactive=False,
                    wrap=True,
                )
                with gr.Row():
                    csv_download = gr.File(
                        value=get_csv_download_path(),
                        label="Download CSV Violation Log (logs/violations.csv)",
                        interactive=False,
                    )
                with gr.Row():
                    refresh_btn = gr.Button("Refresh Log & Gallery", variant="secondary")
                    clear_btn = gr.Button("Clear Violation Log & Evidence", variant="stop")

        shared_outputs = [
            fps_box,
            total_violations_box,
            compliant_box,
            status_banner,
            log_table,
            evidence_gallery,
            csv_download,
        ]

        # Wire Image Mode (re-runs automatically on upload or when confidence slider changes!)
        img_run_btn.click(
            fn=process_image_mode,
            inputs=[img_input, conf_slider, img_log_chk],
            outputs=[img_output, *shared_outputs],
        )
        img_input.change(
            fn=process_image_mode,
            inputs=[img_input, conf_slider, img_log_chk],
            outputs=[img_output, *shared_outputs],
        )
        conf_slider.release(
            fn=process_image_mode,
            inputs=[img_input, conf_slider, img_log_chk],
            outputs=[img_output, *shared_outputs],
        )

        # Wire Video Mode
        vid_run_btn.click(
            fn=process_video_mode,
            inputs=[vid_input, conf_slider, confirm_slider, cooldown_slider, imgsz_dropdown, skip_slider],
            outputs=[vid_output, *shared_outputs],
        )

        # Wire Live Webcam Streaming Mode (fast 0.12s stream interval, always_last frame drop-old-queue,
        # hidden progress spinner so the live video stream never freezes, plus .change() for snapshots)
        webcam_inputs = [webcam_input, conf_slider, confirm_slider, cooldown_slider, imgsz_dropdown, skip_slider]
        webcam_input.stream(
            fn=process_webcam_stream,
            inputs=webcam_inputs,
            outputs=[webcam_output, *shared_outputs],
            stream_every=0.12,
            trigger_mode="always_last",
            show_progress="hidden",
        )
        webcam_input.change(
            fn=process_webcam_stream,
            inputs=webcam_inputs,
            outputs=[webcam_output, *shared_outputs],
            show_progress="hidden",
        )
        webcam_snap_btn.click(
            fn=process_webcam_stream,
            inputs=webcam_inputs,
            outputs=[webcam_output, *shared_outputs],
        )

        # Reset per-run counters when switching tabs so nothing sticks from previous mode
        reset_outputs = [fps_box, total_violations_box, compliant_box, status_banner]
        tab_img.select(fn=lambda: on_mode_tab_switch("Image Upload Mode"), inputs=[], outputs=reset_outputs)
        tab_vid.select(fn=lambda: on_mode_tab_switch("Video Upload Mode"), inputs=[], outputs=reset_outputs)
        tab_cam.select(fn=lambda: on_mode_tab_switch("Live Webcam Mode"), inputs=[], outputs=reset_outputs)

        # Wire Sidebar Buttons
        refresh_btn.click(
            fn=refresh_sidebar,
            inputs=[],
            outputs=[total_violations_box, log_table, evidence_gallery, csv_download],
        )
        clear_btn.click(
            fn=clear_all_logs,
            inputs=[],
            outputs=[total_violations_box, compliant_box, status_banner, log_table, evidence_gallery, csv_download],
        )

    return app


def main():
    parser = argparse.ArgumentParser(description="SiteSentinel Gradio Web App")
    # Hugging Face Spaces sets GRADIO_SERVER_NAME=0.0.0.0 and GRADIO_SERVER_PORT=7860; respect them.
    parser.add_argument("--host", type=str, default=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"), help="Host address")
    parser.add_argument("--port", type=int, default=int(os.getenv("GRADIO_SERVER_PORT", "7860")), help="Port number")
    parser.add_argument("--share", action="store_true", help="Create public Gradio share link")
    args = parser.parse_args()

    app = build_app()
    app.queue(max_size=16)
    app.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        allowed_paths=[str(ROOT / "assets"), str(DEFAULT_EVIDENCE_DIR), str(DEFAULT_LOG_CSV.parent)],
        css=CUSTOM_CSS,
    )


if __name__ == "__main__":
    main()
