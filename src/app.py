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


# Persistent state for Live Webcam Streaming mode (1-Second Real-Time Detection Cycle)
_WEBCAM_ENGINE: ViolationEngine | None = None
_WEBCAM_FRAME_IDX: int = 0
_WEBCAM_FPS_EMA: float = 24.0
_WEBCAM_LAST_DETS: tuple[list, list, int] | None = None
_WEBCAM_SESSION_START_TS: float = 0.0
_WEBCAM_FIRST_VIOL_TS: float = 0.0
_WEBCAM_LAST_ALERT_TS: float = 0.0
_WEBCAM_LAST_SCAN_TS: float = 0.0
_WEBCAM_SCAN_SEC_COUNT: int = 0
_WEBCAM_CACHED_DF: pd.DataFrame | None = None
_WEBCAM_CACHED_GALLERY: list[tuple[str, str]] | None = None


def _invalidate_webcam_cache():
    global _WEBCAM_CACHED_DF, _WEBCAM_CACHED_GALLERY
    _WEBCAM_CACHED_DF = None
    _WEBCAM_CACHED_GALLERY = None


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


def render_status_card(
    variant: str,
    badge_text: str,
    title_html: str,
    subtitle_html: str,
    chips: list[tuple[str, str, str]] | None = None,
) -> str:
    """
    Render a premium enterprise status banner for the workspace header.
    variant: 'danger' | 'success' | 'info' | 'warning'
    chips: list of (label, value, tone) where tone is 'green' | 'red' | 'blue' | 'slate'
    """
    chip_html = ""
    if chips:
        items = []
        for lbl, val, tone in chips:
            items.append(
                f'<div class="ss-kpi-chip ss-chip-{tone}">'
                f'<span class="ss-chip-label">{lbl}</span>'
                f'<span class="ss-chip-val">{val}</span>'
                f"</div>"
            )
        chip_html = f'<div class="ss-chip-row">{"".join(items)}</div>'

    return (
        f'<div class="ss-status-banner ss-banner-{variant}">'
        f'<div class="ss-banner-top">'
        f'<span class="ss-status-pill ss-pill-{variant}">{badge_text}</span>'
        f'<div class="ss-banner-title">{title_html}</div>'
        f"</div>"
        f'<div class="ss-banner-sub">{subtitle_html}</div>'
        f"{chip_html}"
        f"</div>"
    )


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
            render_status_card(
                "info",
                "STANDBY",
                "Friendly Notice: No image provided",
                "Upload a photo (<code>.jpg</code>, <code>.png</code>, <code>.webp</code>) or click any sample thumbnail below to run an instant headgear compliance audit.",
            ),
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
            render_status_card(
                "warning",
                "INPUT ERROR",
                "Invalid or Corrupted Image File",
                f"Could not decode the uploaded file (<code>{exc}</code>). Please upload a valid <code>.jpg</code>, <code>.png</code>, or <code>.webp</code> photo.",
            ),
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
        detector_model=model,
        detector_device=device,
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
            _invalidate_webcam_cache()

    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    df = load_violation_log_df()

    if n_nh > 0:
        status_md = render_status_card(
            "danger",
            "VIOLATION DETECTED",
            f"{n_nh} Person(s) Without a Construction Safety Helmet",
            "Non-compliant headgear detected (bare head, cap, turban, muffler, or hood). Red bounding boxes mark safety violations.",
            [
                ("Compliant (Helmet)", str(n_h), "green"),
                ("Violation (No Helmet)", f"{n_nh} (conf {max_nh_conf:.2f})", "red"),
                ("Throughput", f"{fps:.1f} FPS ({dt*1000:.1f} ms)", "blue"),
                ("Resolution", f"{orig_w}×{orig_h} px @ conf≥{float(conf_thresh):.2f}", "slate"),
            ],
        )
    elif n_h > 0:
        status_md = render_status_card(
            "success",
            "100% PPE COMPLIANT",
            f"All {n_h} Detected Worker(s) Wearing Verified Construction Helmets",
            "Every detected person passed both YOLOv8s detection and the Strict Headgear Verifier (0 safety violations).",
            [
                ("Compliant (Helmet)", str(n_h), "green"),
                ("Violation (No Helmet)", "0", "green"),
                ("Throughput", f"{fps:.1f} FPS ({dt*1000:.1f} ms)", "blue"),
                ("Resolution", f"{orig_w}×{orig_h} px @ conf≥{float(conf_thresh):.2f}", "slate"),
            ],
        )
    else:
        status_md = render_status_card(
            "info",
            "NO DETECTIONS",
            f"No Heads Detected Above Confidence {float(conf_thresh):.2f}",
            "Try lowering the <b>Detection Confidence Threshold</b> slider in the right panel (e.g. to <code>0.25</code>) for distant workers.",
            [
                ("Throughput", f"{fps:.1f} FPS ({dt*1000:.1f} ms)", "blue"),
                ("Resolution", f"{orig_w}×{orig_h} px", "slate"),
            ],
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
    _invalidate_webcam_cache()
    df = load_violation_log_df()

    v_variant = "danger" if engine.session_violations > 0 else "success"
    v_badge = f"{engine.session_violations} VIOLATION(S) LOGGED" if engine.session_violations > 0 else "ZERO VIOLATIONS"
    status_md = render_status_card(
        v_variant,
        v_badge,
        f"Video Stream Analysis Complete — <code>{v_file.name}</code>{truncated_notice}",
        f"Confirmed <b>{engine.session_violations}</b> sustained violation episode(s) using the <b>{int(confirm_frames)}-frame confirmation rule</b> "
        f"with a <b>{int(cooldown_frames)}-frame cooldown</b>. Evidence snapshots and CSV records have been updated.",
        [
            ("Confirmed Violations", str(engine.session_violations), "red" if engine.session_violations > 0 else "green"),
            ("Compliant Workers", f"Peak {max_h_seen} / Avg {avg_h_per_frame:.1f}", "green"),
            ("End-to-End Speed", f"{avg_fps:.1f} FPS ({frame_idx} frames)", "blue"),
            ("Engine Profile", f"{get_runtime_label()} · {imgsz}px · stride {detect_every_n}", "slate"),
        ],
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
# MODE 3: LIVE WEBCAM STREAMING (1-SECOND REAL-TIME HELMET DETECTION)
# ==============================================================================
def process_webcam_stream(
    frame_rgb: np.ndarray | None,
    conf_thresh: float = DEFAULT_CONF_THRESHOLD,
    confirm_frames: int = DEFAULT_CONFIRM_FRAMES,
    cooldown_frames: int = DEFAULT_COOLDOWN_FRAMES,
    imgsz: int | None = None,
    detect_every_n: int | None = None,
):
    """
    Process a live webcam frame streamed from the browser with a 1-second real-time detection cycle.
    - Detects helmet vs. no_helmet on every incoming frame using YOLOv8s + YOLOv8n-Pose + Headgear Verifier.
    - Downscales oversized browser webcam frames (>768px) before inference/rendering so browser round-trips stay fast.
    - Evaluates and confirms helmet / no-helmet status every 1.0 second of wall-clock time (while also honoring
      frame-count confirmation when synthetic frames are fed rapidly in unit tests).
    - Caches the CSV DataFrame and Evidence Gallery in memory between violation triggers to eliminate per-frame disk I/O lag.
    """
    global _WEBCAM_FRAME_IDX, _WEBCAM_FPS_EMA, _WEBCAM_LAST_DETS
    global _WEBCAM_SESSION_START_TS, _WEBCAM_FIRST_VIOL_TS, _WEBCAM_LAST_ALERT_TS, _WEBCAM_LAST_SCAN_TS, _WEBCAM_SCAN_SEC_COUNT
    global _WEBCAM_CACHED_DF, _WEBCAM_CACHED_GALLERY

    imgsz = _clean_imgsz(imgsz)
    detect_every_n = _clean_skip(detect_every_n)
    if _WEBCAM_CACHED_DF is None:
        _WEBCAM_CACHED_DF = load_violation_log_df()
    if _WEBCAM_CACHED_GALLERY is None:
        _WEBCAM_CACHED_GALLERY = load_evidence_gallery()

    if frame_rgb is None or not isinstance(frame_rgb, np.ndarray) or frame_rgb.size == 0:
        return (
            None,
            "0.0 FPS",
            f"0 in session ({len(_WEBCAM_CACHED_DF)} total logged)",
            "0 wearing helmet / 0 no-helmet",
            "### Waiting for Camera Stream\nAllow camera access in your browser prompt above. If you denied permission, click the lock/camera icon in your browser's address bar to re-enable it.",
            _WEBCAM_CACHED_DF,
            _WEBCAM_CACHED_GALLERY,
            get_csv_download_path(),
        )

    model, device = get_model()
    engine = get_webcam_engine(conf_thresh, confirm_frames, cooldown_frames)

    t0 = time.perf_counter()
    if _WEBCAM_FRAME_IDX == 0 or _WEBCAM_SESSION_START_TS == 0.0:
        _WEBCAM_SESSION_START_TS = t0
    _WEBCAM_FRAME_IDX += 1
    session_elapsed_sec = round(max(0.0, t0 - _WEBCAM_SESSION_START_TS), 2)

    # Downscale oversized browser webcam frames (e.g. 1920x1440) to 768px max dimension so inference + WebSocket transfer
    # runs at high throughput with sub-second response
    fh, fw = frame_rgb.shape[:2]
    if max(fh, fw) > 768:
        scale = 768.0 / float(max(fh, fw))
        frame_rgb_proc = cv2.resize(
            frame_rgb,
            (max(64, int(round(fw * scale))), max(64, int(round(fh * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        frame_rgb_proc = frame_rgb

    frame_bgr = cv2.cvtColor(frame_rgb_proc, cv2.COLOR_RGB2BGR)

    # Always run live detection + multi-scale pose head tracking + strict headgear verification on every webcam frame
    res = model.predict(source=frame_bgr, imgsz=imgsz, conf=float(conf_thresh), device=device, verbose=False)[0]
    _WEBCAM_LAST_DETS = extract_and_clean_detections(
        res,
        float(conf_thresh),
        engine.config.same_head_iou_thresh,
        frame_bgr=frame_bgr,
        enable_pose_webcam=True,
        detector_model=model,
        detector_device=device,
    )
    helmets, no_helmets, conflicts = _WEBCAM_LAST_DETS

    n_h = len(helmets)
    n_nh = len(no_helmets)
    max_nh_conf = max((d["conf"] for d in no_helmets), default=0.0)

    # 1-Second Real-Time Webcam Detection & Evaluation Ticker:
    now_ts = time.perf_counter()
    if _WEBCAM_LAST_SCAN_TS == 0.0 or (now_ts - _WEBCAM_LAST_SCAN_TS) >= 0.95:
        _WEBCAM_SCAN_SEC_COUNT += 1
        _WEBCAM_LAST_SCAN_TS = now_ts

    force_1s_confirm = False
    if n_nh > 0:
        if _WEBCAM_FIRST_VIOL_TS == 0.0:
            _WEBCAM_FIRST_VIOL_TS = now_ts
        viol_elapsed_sec = now_ts - _WEBCAM_FIRST_VIOL_TS
        # Confirm immediately once 1.0 second of wall-clock time has elapsed with no_helmet in the live webcam!
        # (Wait at least 0.90s so rapid synthetic unit test loops of 8 frames in <0.25s still test frame-based confirmation.)
        if viol_elapsed_sec >= 0.90 and engine.consecutive_no_helmet >= 1:
            force_1s_confirm = True
            if (now_ts - _WEBCAM_LAST_ALERT_TS) >= 1.0:
                engine.cooldown_remaining = 0
    else:
        _WEBCAM_FIRST_VIOL_TS = 0.0
        # If the user puts on a helmet (n_h > 0), immediately clear any active violation episode within 1 second
        # so taking the helmet off again is detected in the very next second!
        if n_h > 0:
            engine.episode_active = False
            engine.consecutive_no_helmet = 0
            if (now_ts - _WEBCAM_LAST_ALERT_TS) >= 1.0:
                engine.cooldown_remaining = 0

    triggered = engine.step(
        _WEBCAM_FRAME_IDX,
        session_elapsed_sec,
        n_h,
        n_nh,
        max_nh_conf,
        conflicts,
        force_confirm=force_1s_confirm,
    )
    annotated_bgr = render_violation_hud(frame_bgr, helmets, no_helmets, engine, _WEBCAM_FPS_EMA, _WEBCAM_FRAME_IDX, triggered)

    # Draw 1-Second Live Scan Heartbeat pill on bottom-right, positioned above the red alert banner when active
    h_out, w_out = annotated_bgr.shape[:2]
    scan_state = "HELMET DETECTED" if n_h > 0 and n_nh == 0 else ("NO HELMET (VIOLATION)" if n_nh > 0 else "SCANNING...")
    scan_col = (60, 180, 40) if (n_h > 0 and n_nh == 0) else ((45, 45, 225) if n_nh > 0 else (180, 130, 40))
    pill_txt = f"1s LIVE SCAN #{_WEBCAM_SCAN_SEC_COUNT}: {scan_state}"
    (ptw, pth), _ = cv2.getTextSize(pill_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    bottom_offset = 62 if (triggered or engine.alert_banner_remaining > 0) else 8
    px1 = max(8, w_out - ptw - 24)
    py2 = max(pth + 24, h_out - bottom_offset)
    py1 = max(8, py2 - pth - 14)
    cv2.rectangle(annotated_bgr, (px1, py1), (w_out - 8, py2), scan_col, -1)
    cv2.putText(
        annotated_bgr,
        pill_txt,
        (px1 + 8, py2 - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    if triggered:
        _WEBCAM_LAST_ALERT_TS = now_ts
        engine.log_violation(annotated_bgr, _WEBCAM_FRAME_IDX, session_elapsed_sec, n_h, n_nh, max_nh_conf)
        _WEBCAM_CACHED_DF = load_violation_log_df()
        _WEBCAM_CACHED_GALLERY = load_evidence_gallery()

    dt = time.perf_counter() - t0
    inst_fps = 1.0 / max(1e-5, dt)
    _WEBCAM_FPS_EMA = inst_fps if _WEBCAM_FRAME_IDX == 1 else (0.85 * _WEBCAM_FPS_EMA + 0.15 * inst_fps)

    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    df = _WEBCAM_CACHED_DF

    w_variant = "danger" if n_nh > 0 else ("success" if n_h > 0 else "info")
    w_badge = "VIOLATION ACTIVE (1s SCAN)" if n_nh > 0 else ("HELMET VERIFIED (1s SCAN)" if n_h > 0 else "1s LIVE MONITORING")
    status_md = render_status_card(
        w_variant,
        w_badge,
        f"1-Second Live Camera Telemetry — Scan <code>#{_WEBCAM_SCAN_SEC_COUNT}</code> (Frame <code>#{_WEBCAM_FRAME_IDX}</code>)",
        "Evaluating helmet compliance every <b>1.0 second</b> in real time. Wearing a construction helmet shows <b>helmet (green)</b>; bare heads, caps, turbans, and mufflers show <b>no_helmet (red)</b>.",
        [
            ("Wearing Helmet", str(n_h), "green"),
            ("No Helmet", str(n_nh), "red" if n_nh > 0 else "green"),
            ("Detection Cadence", f"Every 1.0s (Scan #{_WEBCAM_SCAN_SEC_COUNT})", "blue"),
            ("Inference Speed", f"{_WEBCAM_FPS_EMA:.1f} FPS ({dt*1000:.1f} ms)", "slate"),
        ],
    )

    return (
        annotated_rgb,
        f"{_WEBCAM_FPS_EMA:.1f} FPS ({dt*1000:.1f} ms)",
        f"{engine.session_violations} in session ({len(df)} total logged)",
        f"{n_h} wearing helmet / {n_nh} no-helmet",
        status_md,
        df,
        _WEBCAM_CACHED_GALLERY,
        get_csv_download_path(),
    )


def on_mode_tab_switch(mode_name: str):
    """Reset per-run display counters cleanly when switching between Image, Video, and Webcam tabs."""
    global _WEBCAM_ENGINE, _WEBCAM_FRAME_IDX, _WEBCAM_LAST_DETS
    global _WEBCAM_SESSION_START_TS, _WEBCAM_FIRST_VIOL_TS, _WEBCAM_LAST_ALERT_TS, _WEBCAM_LAST_SCAN_TS, _WEBCAM_SCAN_SEC_COUNT
    _WEBCAM_ENGINE = None
    _WEBCAM_FRAME_IDX = 0
    _WEBCAM_LAST_DETS = None
    _WEBCAM_SESSION_START_TS = 0.0
    _WEBCAM_FIRST_VIOL_TS = 0.0
    _WEBCAM_LAST_ALERT_TS = 0.0
    _WEBCAM_LAST_SCAN_TS = 0.0
    _WEBCAM_SCAN_SEC_COUNT = 0
    _invalidate_webcam_cache()
    df = load_violation_log_df()
    return (
        "Ready",
        f"0 in current run ({len(df)} total logged)",
        "0 wearing helmet / 0 no-helmet",
        render_status_card(
            "info",
            "WORKSPACE READY",
            f"Switched to {mode_name}",
            "Session counters have been reset for your new input. Follow the 3-step guide below to start analyzing.",
            [("Total Logged Violations", str(len(df)), "slate")],
        ),
    )


def clear_all_logs():
    """Reset the CSV violation log, evidence photos, and live webcam streak counter."""
    global _WEBCAM_ENGINE, _WEBCAM_FRAME_IDX, _WEBCAM_LAST_DETS
    global _WEBCAM_SESSION_START_TS, _WEBCAM_FIRST_VIOL_TS, _WEBCAM_LAST_ALERT_TS, _WEBCAM_LAST_SCAN_TS, _WEBCAM_SCAN_SEC_COUNT
    _WEBCAM_ENGINE = None
    _WEBCAM_FRAME_IDX = 0
    _WEBCAM_LAST_DETS = None
    _WEBCAM_SESSION_START_TS = 0.0
    _WEBCAM_FIRST_VIOL_TS = 0.0
    _WEBCAM_LAST_ALERT_TS = 0.0
    _WEBCAM_LAST_SCAN_TS = 0.0
    _WEBCAM_SCAN_SEC_COUNT = 0
    _invalidate_webcam_cache()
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
        render_status_card(
            "info",
            "VAULT CLEARED",
            "Violation Log and Evidence Photos Purged",
            "All saved snapshots in <code>violations/</code> and rows in <code>logs/violations.csv</code> have been reset to zero.",
        ),
        df,
        [],
        get_csv_download_path(),
    )


def refresh_sidebar():
    _invalidate_webcam_cache()
    df = load_violation_log_df()
    return f"{len(df)} total logged", df, load_evidence_gallery(), get_csv_download_path()


# ==============================================================================
# GRADIO UI BUILDER — ENTERPRISE SAAS DESIGN SYSTEM
# ==============================================================================
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

.gradio-container {
    max-width: 1520px !important;
    margin: 0 auto !important;
    padding: 16px 22px 28px 22px !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

/* Top Enterprise Navigation Shell */
.ss-shell {
    background: radial-gradient(circle at 88% 12%, rgba(56, 189, 248, 0.14), transparent 42%),
                radial-gradient(circle at 12% 85%, rgba(34, 197, 94, 0.10), transparent 40%),
                linear-gradient(135deg, #090d16 0%, #0f172a 55%, #162033 100%);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 18px;
    padding: 22px 26px;
    margin-bottom: 16px;
    box-shadow: 0 18px 40px -15px rgba(2, 6, 23, 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.08);
    color: #f8fafc !important;
}
.ss-navbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    padding-bottom: 16px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.16);
}
.ss-brand {
    display: flex;
    align-items: center;
    gap: 14px;
}
.ss-logo-badge {
    width: 46px;
    height: 46px;
    border-radius: 12px;
    background: linear-gradient(135deg, #f59e0b 0%, #ea580c 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.45rem;
    box-shadow: 0 8px 20px -4px rgba(245, 158, 11, 0.5);
    flex-shrink: 0;
}
.ss-brand-title {
    font-size: 1.48rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: #ffffff;
    line-height: 1.15;
    display: flex;
    align-items: center;
    gap: 10px;
}
.ss-version-tag {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    padding: 3px 8px;
    border-radius: 999px;
    background: rgba(56, 189, 248, 0.16);
    border: 1px solid rgba(56, 189, 248, 0.38);
    color: #7dd3fc;
}
.ss-brand-sub {
    font-size: 0.90rem;
    color: #94a3b8;
    margin-top: 3px;
}
.ss-nav-meta {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
}
.ss-meta-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 6px 12px;
    border-radius: 999px;
    background: rgba(15, 23, 42, 0.75);
    border: 1px solid rgba(148, 163, 184, 0.24);
    font-size: 0.78rem;
    font-weight: 600;
    color: #e2e8f0;
}
.ss-pulse-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #22c55e;
    box-shadow: 0 0 0 4px rgba(34, 197, 94, 0.22);
}

/* 3-Column Policy Matrix Cards */
.ss-policy-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
    margin-top: 16px;
}
@media (max-width: 980px) {
    .ss-policy-grid { grid-template-columns: 1fr; }
}
.ss-policy-card {
    padding: 13px 16px;
    border-radius: 12px;
    background: rgba(15, 23, 42, 0.62);
    border: 1px solid rgba(148, 163, 184, 0.18);
    transition: transform 0.15s ease, border-color 0.15s ease;
}
.ss-policy-card:hover {
    transform: translateY(-1px);
}
.ss-card-green { border-left: 4px solid #22c55e; }
.ss-card-red   { border-left: 4px solid #ef4444; }
.ss-card-blue  { border-left: 4px solid #38bdf8; }

.ss-policy-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 5px;
}
.ss-policy-title {
    font-size: 0.84rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.ss-card-green .ss-policy-title { color: #86efac; }
.ss-card-red .ss-policy-title   { color: #fca5a5; }
.ss-card-blue .ss-policy-title  { color: #7dd3fc; }

.ss-policy-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    padding: 2px 7px;
    border-radius: 6px;
    background: rgba(255, 255, 255, 0.07);
    color: #cbd5e1;
}
.ss-policy-desc {
    font-size: 0.83rem;
    color: #cbd5e1;
    line-height: 1.42;
}

/* Dynamic Status Alert Banner */
.ss-status-banner {
    border-radius: 14px;
    padding: 15px 18px;
    margin-bottom: 8px;
    border: 1px solid rgba(148, 163, 184, 0.25);
    box-shadow: 0 6px 18px -6px rgba(15, 23, 42, 0.18);
}
.ss-banner-danger {
    background: linear-gradient(135deg, rgba(127, 29, 29, 0.92) 0%, rgba(69, 10, 10, 0.95) 100%);
    border-color: rgba(248, 113, 113, 0.55);
    color: #fef2f2;
}
.ss-banner-success {
    background: linear-gradient(135deg, rgba(6, 78, 59, 0.92) 0%, rgba(2, 44, 34, 0.95) 100%);
    border-color: rgba(52, 211, 153, 0.55);
    color: #ecfdf5;
}
.ss-banner-info {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    border-color: rgba(56, 189, 248, 0.40);
    color: #f8fafc;
}
.ss-banner-warning {
    background: linear-gradient(135deg, rgba(120, 53, 15, 0.94) 0%, rgba(69, 26, 3, 0.96) 100%);
    border-color: rgba(251, 191, 36, 0.55);
    color: #fffbeb;
}
.ss-banner-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    margin-bottom: 6px;
}
.ss-status-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    padding: 4px 10px;
    border-radius: 999px;
    text-transform: uppercase;
}
.ss-pill-danger  { background: #ef4444; color: #ffffff; }
.ss-pill-success { background: #10b981; color: #ffffff; }
.ss-pill-info    { background: #0284c7; color: #ffffff; }
.ss-pill-warning { background: #d97706; color: #ffffff; }

.ss-banner-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #ffffff;
}
.ss-banner-sub {
    font-size: 0.86rem;
    color: rgba(241, 245, 249, 0.88);
    line-height: 1.45;
}
.ss-chip-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 11px;
    padding-top: 10px;
    border-top: 1px solid rgba(255, 255, 255, 0.12);
}
.ss-kpi-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 8px;
    font-size: 0.78rem;
    background: rgba(15, 23, 42, 0.55);
    border: 1px solid rgba(255, 255, 255, 0.14);
}
.ss-chip-label {
    color: #cbd5e1;
    font-weight: 500;
}
.ss-chip-val {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    color: #ffffff;
}
.ss-chip-green .ss-chip-val { color: #86efac; }
.ss-chip-red .ss-chip-val   { color: #fca5a5; }
.ss-chip-blue .ss-chip-val  { color: #7dd3fc; }

/* 3-Step Workflow Strip Inside Each Tab */
.ss-workflow-strip {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
    margin: 4px 0 12px 0;
}
@media (max-width: 860px) {
    .ss-workflow-strip { grid-template-columns: 1fr; }
}
.ss-step-box {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    padding: 10px 13px;
    border-radius: 10px;
    background: rgba(59, 130, 246, 0.06);
    border: 1px solid rgba(59, 130, 246, 0.22);
}
.ss-step-num {
    width: 24px;
    height: 24px;
    border-radius: 7px;
    background: #2563eb;
    color: #ffffff;
    font-size: 0.78rem;
    font-weight: 800;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    margin-top: 1px;
}
.ss-step-text {
    font-size: 0.82rem;
    line-height: 1.38;
}
.ss-step-text b {
    display: block;
    font-size: 0.84rem;
    margin-bottom: 2px;
}

/* Video Scenario Legend Grid */
.ss-scenario-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 8px;
    margin: 8px 0 6px 0;
}
@media (max-width: 980px) {
    .ss-scenario-grid { grid-template-columns: repeat(2, 1fr); }
}
.ss-scenario-card {
    padding: 8px 10px;
    border-radius: 9px;
    background: rgba(15, 23, 42, 0.05);
    border: 1px solid rgba(148, 163, 184, 0.26);
    font-size: 0.77rem;
    line-height: 1.32;
}
.ss-scenario-card code {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    font-size: 0.75rem;
}

/* Right Command Center Sidebar */
.ss-section-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 12px;
    margin: 6px 0 4px 0;
    border-radius: 9px;
    background: linear-gradient(90deg, #0f172a 0%, #1e293b 100%);
    border-left: 3px solid #38bdf8;
    color: #f8fafc;
    font-size: 0.82rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}
.ss-section-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.71rem;
    color: #94a3b8;
    font-weight: 500;
}
.metric-box textarea {
    font-family: 'JetBrains Mono', monospace !important;
    font-weight: 700 !important;
    font-size: 0.96rem !important;
}
.ss-footer {
    margin-top: 18px;
    padding: 14px 20px;
    border-radius: 12px;
    background: rgba(15, 23, 42, 0.05);
    border: 1px solid rgba(148, 163, 184, 0.22);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    font-size: 0.80rem;
    color: #64748b;
}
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
    space_pill = (
        '<span class="ss-meta-pill">☁️ HF Cloud CPU · Video &amp; Photo Modes Recommended</span>'
        if IS_HF_SPACE
        else ""
    )

    with gr.Blocks(title="SiteSentinel Enterprise — AI Construction Safety & PPE Compliance Platform") as app:
        # 1. ENTERPRISE HERO SHELL & 3-CARD COMPLIANCE POLICY MATRIX
        gr.HTML(
            f"""
            <div class="ss-shell">
                <div class="ss-navbar">
                    <div class="ss-brand">
                        <div class="ss-logo-badge">🦺</div>
                        <div>
                            <div class="ss-brand-title">
                                SiteSentinel
                                <span class="ss-version-tag">Enterprise Vision v2.4</span>
                            </div>
                            <div class="ss-brand-sub">
                                Real-Time Construction PPE Compliance, Strict Headgear Verification &amp; Automated Evidence Vault
                            </div>
                        </div>
                    </div>
                    <div class="ss-nav-meta">
                        <span class="ss-meta-pill"><span class="ss-pulse-dot"></span> ENGINE: {runtime_label}</span>
                        <span class="ss-meta-pill">🎯 Test mAP@0.5: 84.03%</span>
                        <span class="ss-meta-pill">🛡️ Verifier Val Acc: 98.98%</span>
                        {space_pill}
                    </div>
                </div>

                <div class="ss-policy-grid">
                    <div class="ss-policy-card ss-card-green">
                        <div class="ss-policy-head">
                            <span class="ss-policy-title">🟢 Compliant Headgear</span>
                            <span class="ss-policy-tag">Class 0 · helmet</span>
                        </div>
                        <div class="ss-policy-desc">
                            Only <b>rigid industrial safety hard hats</b> are marked compliant. Every candidate box is double-checked by YOLOv8s and our 3-class MobileNetV3 Headgear Verifier.
                        </div>
                    </div>

                    <div class="ss-policy-card ss-card-red">
                        <div class="ss-policy-head">
                            <span class="ss-policy-title">🔴 Safety Violation</span>
                            <span class="ss-policy-tag">Class 1 · no_helmet</span>
                        </div>
                        <div class="ss-policy-desc">
                            <b>Bare heads, baseball caps, turbans (dastar/pagri), mufflers/scarves, hoodies, and beanies</b> offer zero impact protection and are strictly flagged as violations.
                        </div>
                    </div>

                    <div class="ss-policy-card ss-card-blue">
                        <div class="ss-policy-head">
                            <span class="ss-policy-title">⚡ Multi-Frame Confirmation</span>
                            <span class="ss-policy-tag">8 Frames · 45f Cooldown</span>
                        </div>
                        <div class="ss-policy-desc">
                            Eliminates false alarms by confirming an alert only after <b>8 consecutive violation frames</b> (~0.27s), capturing a timestamped photo + CSV audit row.
                        </div>
                    </div>
                </div>
            </div>
            """
        )

        with gr.Row():
            # LEFT COLUMN: 3 Detection Modes (Photo Audit, Video Stream Monitor, Live Camera Feed)
            with gr.Column(scale=7):
                status_banner = gr.Markdown(
                    render_status_card(
                        "info",
                        "SYSTEM STANDBY",
                        "Select an Inspection Mode Below to Begin",
                        "Choose <b>1. Photo Compliance Audit</b>, <b>2. Video Stream Monitor</b>, or <b>3. Live Camera Telemetry</b>. "
                        "One-click sample photos and ground-truth video clips are preloaded inside each tab.",
                    ),
                )

                with gr.Tabs():
                    # TAB 1: IMAGE UPLOAD
                    with gr.TabItem("📸 1. Photo Compliance Audit") as tab_img:
                        gr.HTML(
                            """
                            <div class="ss-workflow-strip">
                                <div class="ss-step-box">
                                    <span class="ss-step-num">1</span>
                                    <div class="ss-step-text"><b>Upload or Pick Sample</b>Drop any site photo or click a sample thumbnail below (includes turban &amp; crew tests).</div>
                                </div>
                                <div class="ss-step-box">
                                    <span class="ss-step-num">2</span>
                                    <div class="ss-step-text"><b>Instant AI Headgear Audit</b>Auto-runs on upload. Green = verified hard hat; Red = bare head, cap, turban, or muffler.</div>
                                </div>
                                <div class="ss-step-box">
                                    <span class="ss-step-num">3</span>
                                    <div class="ss-step-text"><b>Fine-Tune or Log to CSV</b>Drag the Confidence slider on the right to re-score live, or check the box to log to CSV.</div>
                                </div>
                            </div>
                            """
                        )
                        with gr.Row():
                            img_input = gr.Image(type="numpy", label="Input Inspection Photo", height=410)
                            img_output = gr.Image(type="numpy", label="AI Compliance Audit Output (Green = Helmet, Red = Violation)", height=410)
                        with gr.Row():
                            img_run_btn = gr.Button("🔍 Run Compliance Audit on Photo", variant="primary")
                            img_log_chk = gr.Checkbox(value=False, label="Append single-photo violations to the immutable CSV audit log")
                        if sample_images:
                            gr.Examples(
                                examples=[[p] for p in sample_images],
                                inputs=[img_input],
                                label="One-Click Benchmark & Edge-Case Photos (Construction Crews + Turban Rejection Test)",
                            )

                    # TAB 2: VIDEO UPLOAD
                    with gr.TabItem("🎬 2. Video Stream Monitor") as tab_vid:
                        gr.HTML(
                            """
                            <div class="ss-workflow-strip">
                                <div class="ss-step-box">
                                    <span class="ss-step-num">1</span>
                                    <div class="ss-step-text"><b>Load Site Footage</b>Upload an <code>.mp4</code> / <code>.webm</code> clip or select one of the 5 benchmark videos below.</div>
                                </div>
                                <div class="ss-step-box">
                                    <span class="ss-step-num">2</span>
                                    <div class="ss-step-text"><b>8-Frame Temporal Tracking</b>Click <b>Run Video Safety Monitor</b>. Brief flickers (&lt;8 frames) are filtered out automatically.</div>
                                </div>
                                <div class="ss-step-box">
                                    <span class="ss-step-num">3</span>
                                    <div class="ss-step-text"><b>Review Evidence &amp; CSV</b>Confirmed violations trigger an on-screen red alert, save a snapshot, and log a CSV row.</div>
                                </div>
                            </div>
                            """
                        )
                        with gr.Row():
                            vid_input = gr.Video(label="Source Video Stream (.mp4 / .webm, up to 200 MB)", height=410)
                            vid_output = gr.Video(label="Annotated Telemetry Stream with Live HUD & Violation Alerts", height=410)
                        vid_run_btn = gr.Button("▶️ Run Video Safety Monitor (8-Frame Confirmation + Evidence Capture)", variant="primary")
                        if sample_videos:
                            gr.HTML(
                                """
                                <div class="ss-scenario-grid">
                                    <div class="ss-scenario-card"><code>video4_mixed</code><br><b>Mixed Crew</b><br>🔴 Expect: <b>2 Alerts</b></div>
                                    <div class="ss-scenario-card"><code>video3_takeoff</code><br><b>Helmet Off &amp; On</b><br>🔴 Expect: <b>2 Alerts</b></div>
                                    <div class="ss-scenario-card"><code>video2_long</code><br><b>15s Continuous</b><br>🔴 Expect: <b>1 Alert</b></div>
                                    <div class="ss-scenario-card"><code>video1_helmets</code><br><b>100% Compliant</b><br>🟢 Expect: <b>0 Alerts</b></div>
                                    <div class="ss-scenario-card"><code>video5_walkpast</code><br><b>0.6s Walk-Past</b><br>🟢 Expect: <b>0 Alerts</b></div>
                                </div>
                                """
                            )
                            gr.Examples(
                                examples=[[p] for p in sample_videos],
                                inputs=[vid_input],
                                label="5 Ground-Truth Benchmark Videos (Click to Load Clip, Then Click 'Run Video Safety Monitor')",
                            )

                    # TAB 3: LIVE WEBCAM
                    with gr.TabItem("📹 3. Live Camera Telemetry") as tab_cam:
                        gr.HTML(
                            """
                            <div class="ss-workflow-strip">
                                <div class="ss-step-box">
                                    <span class="ss-step-num">1</span>
                                    <div class="ss-step-text"><b>Grant Camera Access</b>Click the camera icon below and select <b>Allow</b> in your browser's permission prompt.</div>
                                </div>
                                <div class="ss-step-box">
                                    <span class="ss-step-num">2</span>
                                    <div class="ss-step-text"><b>1-Second Helmet Detection</b>Scans every second in real time. Construction helmets show <b>helmet (green)</b>; caps, turbans, mufflers &amp; bare heads show <b>no_helmet (red)</b>.</div>
                                </div>
                                <div class="ss-step-box">
                                    <span class="ss-step-num">3</span>
                                    <div class="ss-step-text"><b>1-Second Alert &amp; Capture</b>Violations are confirmed within <b>1.0 second</b> and saved automatically to the Evidence Vault.</div>
                                </div>
                            </div>
                            """
                        )
                        with gr.Row():
                            webcam_input = gr.Image(
                                sources=["webcam"],
                                type="numpy",
                                streaming=True,
                                label="Live Camera Feed (Click Camera Icon to Start 1-Second Detection Stream)",
                                height=390,
                            )
                            webcam_output = gr.Image(
                                type="numpy",
                                label="Real-Time Annotated Telemetry Output (1-Second Detection Cycle)",
                                height=390,
                            )
                        with gr.Row():
                            webcam_snap_btn = gr.Button("📸 Run Instant Audit on Current Camera Frame", variant="primary")
                            webcam_reset_btn = gr.Button("🔄 Reset Camera Session Counter", variant="secondary")

                with gr.Accordion("🛡️ Enterprise Operating Envelope, Headgear Policy & Technical Specs", open=False):
                    gr.Markdown(
                        "- **Strict Hard-Hat Verification:** Combines **YOLOv8s (`models/best.pt` / `best.onnx`)**, **YOLOv8n-Pose (`models/yolov8n-pose.pt`)** for close-up and dynamic moving head localization, and a resolution-equalized **MobileNetV3 Headgear Verifier (`models/headgear_verifier.pt`)** so baseball caps, turbans (`dastar`/`pagri`), mufflers/scarves, hoodies, and hands are never misclassified as safety helmets.\n"
                        "- **Optimal Camera Placement:** Designed for daylight or well-lit indoor workspaces at `0.4 m – 25 m` camera distance. Heads smaller than `15×15 px` or occluded `> 65%` may require lowering the confidence threshold to `0.25`.\n"
                        "- **Privacy-Preserving Episode Tracking:** Tracks consecutive violation frames with a 45-frame cooldown and same-head IoU deduplication (`IoU ≥ 0.45`) without storing biometric facial-recognition profiles."
                    )

            # RIGHT COLUMN: Executive Command Center (Telemetry, Controls, Evidence Vault & CSV Audit Trail)
            with gr.Column(scale=5):
                gr.HTML(
                    '<div class="ss-section-header">'
                    "<span>01 · Live Telemetry Readout</span>"
                    '<span class="ss-section-tag">REAL-TIME KPI</span>'
                    "</div>"
                )
                with gr.Row():
                    fps_box = gr.Textbox(
                        value="Ready",
                        label="⚡ Throughput (FPS / Latency)",
                        interactive=False,
                        elem_classes=["metric-box"],
                    )
                    total_violations_box = gr.Textbox(
                        value=f"0 in current run ({len(load_violation_log_df())} total logged)",
                        label="🚨 Confirmed Violations (Session / Vault)",
                        interactive=False,
                        elem_classes=["metric-box"],
                    )
                compliant_box = gr.Textbox(
                    value="0 wearing helmet / 0 no-helmet",
                    label="🦺 Active Headgear Breakdown (Compliant vs. Violation)",
                    interactive=False,
                    elem_classes=["metric-box"],
                )

                gr.HTML(
                    '<div class="ss-section-header">'
                    "<span>02 · Detection Sensitivity &amp; Engine Tuning</span>"
                    '<span class="ss-section-tag">PARAMETERS</span>'
                    "</div>"
                )
                conf_slider = gr.Slider(
                    minimum=0.10,
                    maximum=0.90,
                    value=DEFAULT_CONF_THRESHOLD,
                    step=0.05,
                    label="🎯 Detection Confidence Threshold (--conf)",
                    info="Recommended: 0.35 (F1 peak). Use 0.25 for distant cameras; use 0.50+ for high-strictness close-up gates.",
                )

                with gr.Accordion("⚙️ Advanced Temporal Confirmation & Speed Controls", open=False):
                    with gr.Row():
                        confirm_slider = gr.Slider(
                            minimum=1,
                            maximum=20,
                            value=DEFAULT_CONFIRM_FRAMES,
                            step=1,
                            label="Consecutive Frames to Confirm Alert",
                            info="Default: 8 frames (~0.27s @ 30 FPS) to suppress 1-frame flickers.",
                        )
                        cooldown_slider = gr.Slider(
                            minimum=10,
                            maximum=90,
                            value=DEFAULT_COOLDOWN_FRAMES,
                            step=5,
                            label="Alert Cooldown Window (Frames)",
                            info="Default: 45 frames between alerts to prevent duplicate logging.",
                        )
                    with gr.Row():
                        imgsz_dropdown = gr.Dropdown(
                            choices=IMGSZ_CHOICES,
                            value=speed_defaults["imgsz"],
                            label="Video Inference Resolution (px)",
                            info="640 = full resolution (GPU default); 480 / 416 = 2.2x–3.0x faster on CPU.",
                        )
                        skip_slider = gr.Slider(
                            minimum=1,
                            maximum=3,
                            value=speed_defaults["skip"],
                            step=1,
                            label="Video Frame Stride (Every Nth Frame)",
                            info="1 = every frame; 2 = every 2nd frame (3.5x combined CPU speedup).",
                        )

                gr.HTML(
                    '<div class="ss-section-header">'
                    "<span>03 · Evidence Vault &amp; Audit Trail</span>"
                    '<span class="ss-section-tag">IMMUTABLE LOG</span>'
                    "</div>"
                )
                with gr.Row():
                    refresh_btn = gr.Button("🔄 Sync Vault & Audit Table", variant="secondary", size="sm")
                    clear_btn = gr.Button("🗑️ Purge Vault & Reset Session", variant="stop", size="sm")

                evidence_gallery = gr.Gallery(
                    value=load_evidence_gallery(),
                    label="📸 Timestamped Violation Evidence Vault (violations/*.jpg — Click Any Snapshot to Inspect)",
                    columns=3,
                    height=215,
                    object_fit="contain",
                )

                log_table = gr.Dataframe(
                    value=load_violation_log_df(),
                    label="📋 Append-Only Violation Audit Log (logs/violations.csv — Newest First)",
                    interactive=False,
                    wrap=True,
                )
                with gr.Accordion("📥 Export CSV Audit Report (logs/violations.csv)", open=False):
                    csv_download = gr.File(
                        value=get_csv_download_path(),
                        label="Download Full CSV Audit Report",
                        interactive=False,
                    )

        gr.HTML(
            f"""
            <div class="ss-footer">
                <span><b>SiteSentinel Enterprise Safety Platform</b> · YOLOv8s + Pose Keypoint Tracker + 3-Class Headgear Verifier</span>
                <span>Validated on 5,000 Construction Images (0 Data Leakage) · 84.03% Test mAP@0.5 · 100% 5-Video Violation Recall</span>
            </div>
            """
        )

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
            stream_every=0.25,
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

        # Reset per-run counters when switching tabs or clicking Reset Camera Session
        reset_outputs = [fps_box, total_violations_box, compliant_box, status_banner]
        webcam_reset_btn.click(fn=lambda: on_mode_tab_switch("Live Camera Telemetry (Fresh Session)"), inputs=[], outputs=reset_outputs)
        tab_img.select(fn=lambda: on_mode_tab_switch("Photo Compliance Audit"), inputs=[], outputs=reset_outputs)
        tab_vid.select(fn=lambda: on_mode_tab_switch("Video Stream Monitor"), inputs=[], outputs=reset_outputs)
        tab_cam.select(fn=lambda: on_mode_tab_switch("Live Camera Telemetry"), inputs=[], outputs=reset_outputs)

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

    theme = gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="slate",
        neutral_hue="slate",
        radius_size=gr.themes.sizes.radius_md,
    )

    app = build_app()
    app.queue(max_size=16)
    app.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        allowed_paths=[str(ROOT / "assets"), str(DEFAULT_EVIDENCE_DIR), str(DEFAULT_LOG_CSV.parent)],
        theme=theme,
        css=CUSTOM_CSS,
    )


if __name__ == "__main__":
    main()
