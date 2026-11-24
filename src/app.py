#!/usr/bin/env python3
"""
SiteSentinel — Checkpoint 7: Gradio Web Application (`src/app.py`).

Three Modes:
  1. Image Upload : Upload a construction site photo -> view bounding boxes, labels, and compliance counts.
  2. Video Upload : Upload a site video -> run multi-frame violation logic across the video, view annotated video & violation count.
  3. Live Webcam  : Stream live webcam frames -> real-time helmet/no_helmet detection with consecutive-frame alerting.

Side Panel:
  - Live / Average FPS
  - Total Confirmed Violations & Compliant Workers count
  - Confidence Threshold Slider (0.10 - 0.90, default 0.35)
  - Consecutive Frames & Cooldown Sliders
  - Live Violation Log Table (logs/violations.csv) & Saved Evidence Photo Gallery
"""

import argparse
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
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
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
)
from violation_monitor import get_best_device, render_violation_hud

MODEL_PATH = ROOT / "models" / "best.pt"

# ==============================================================================
# SINGLETON MODEL LOADER (Loaded only once so the web app stays fast)
# ==============================================================================
_MODEL_INSTANCE: YOLO | None = None
_DEVICE_INSTANCE: str | None = None
_MODEL_LOAD_COUNT: int = 0


def get_model() -> tuple[YOLO, str]:
    """Load models/best.pt exactly once and keep it warm in memory."""
    global _MODEL_INSTANCE, _DEVICE_INSTANCE, _MODEL_LOAD_COUNT
    if _MODEL_INSTANCE is None:
        _DEVICE_INSTANCE = get_best_device()
        _MODEL_INSTANCE = YOLO(str(MODEL_PATH))
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        _MODEL_INSTANCE.predict(source=dummy, imgsz=640, conf=0.35, device=_DEVICE_INSTANCE, verbose=False)
        _MODEL_LOAD_COUNT += 1
    return _MODEL_INSTANCE, _DEVICE_INSTANCE


def get_model_load_count() -> int:
    return _MODEL_LOAD_COUNT


# Persistent state for Live Webcam Streaming mode
_WEBCAM_ENGINE: ViolationEngine | None = None
_WEBCAM_FRAME_IDX: int = 0
_WEBCAM_FPS_EMA: float = 28.0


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


def load_violation_log_df() -> pd.DataFrame:
    """Read logs/violations.csv into a clean DataFrame for the side panel table."""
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
    if not DEFAULT_LOG_CSV.exists() or DEFAULT_LOG_CSV.stat().st_size == 0:
        return pd.DataFrame(columns=cols)
    try:
        df = pd.read_csv(DEFAULT_LOG_CSV)
        present_cols = [c for c in cols if c in df.columns]
        return df[present_cols].iloc[::-1].reset_index(drop=True)
    except Exception:
        return pd.DataFrame(columns=cols)


def load_evidence_gallery(max_photos: int = 12) -> list[tuple[str, str]]:
    """Return the most recent saved violation evidence photos for the side gallery."""
    if not DEFAULT_EVIDENCE_DIR.exists():
        return []
    photos = sorted(DEFAULT_EVIDENCE_DIR.glob("*.jpg"), reverse=True)[:max_photos]
    return [(str(p), p.name) for p in photos]


def get_total_logged_violations() -> int:
    df = load_violation_log_df()
    return len(df)


# ==============================================================================
# MODE 1: IMAGE UPLOAD
# ==============================================================================
def process_image_mode(
    image_rgb: np.ndarray | None,
    conf_thresh: float = DEFAULT_CONF_THRESHOLD,
    log_single_image_violation: bool = True,
):
    """Run helmet/no_helmet detection on an uploaded RGB image."""
    if image_rgb is None:
        df = load_violation_log_df()
        return None, "0.0 FPS", str(len(df)), "0", "Upload an image to begin.", df, load_evidence_gallery()

    model, device = get_model()
    t0 = time.perf_counter()
    frame_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    res = model.predict(source=frame_bgr, imgsz=640, conf=float(conf_thresh), device=device, verbose=False)[0]
    helmets, no_helmets, _ = extract_and_clean_detections(res, float(conf_thresh))

    n_h = len(helmets)
    n_nh = len(no_helmets)
    max_nh_conf = max((d["conf"] for d in no_helmets), default=0.0)

    # Use a 1-frame confirmation engine for single still image uploads if logging is enabled
    cfg = ViolationConfig(
        conf_threshold=float(conf_thresh),
        confirm_frames=1,
        cooldown_frames=0,
        log_csv_path=DEFAULT_LOG_CSV,
        evidence_dir=DEFAULT_EVIDENCE_DIR,
    )
    img_engine = ViolationEngine(config=cfg, source_name="image_upload")
    triggered = img_engine.step(1, 0.0, n_h, n_nh, max_nh_conf)

    dt = time.perf_counter() - t0
    fps = 1.0 / max(1e-5, dt)

    annotated_bgr = render_violation_hud(frame_bgr, helmets, no_helmets, img_engine, fps, 1, triggered)
    if triggered and log_single_image_violation:
        img_engine.log_violation(annotated_bgr, 1, 0.0, n_h, n_nh, max_nh_conf)

    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    df = load_violation_log_df()
    total_v = len(df)

    if n_nh > 0:
        status_md = (
            f"### ALERT: {n_nh} Worker(s) Without Helmet Detected!\n"
            f"- **Compliant (Wearing Helmet):** `{n_h}` | **Violations (`no_helmet`):** `{n_nh}` (max conf `{max_nh_conf:.2f}`)\n"
            f"- **Processing Speed:** `{fps:.1f} FPS` (`{dt*1000:.1f} ms`)"
        )
    else:
        status_md = (
            f"### COMPLIANT: All {n_h} Detected Worker(s) Wearing Helmets\n"
            f"- **Compliant (Wearing Helmet):** `{n_h}` | **Violations (`no_helmet`):** `0`\n"
            f"- **Processing Speed:** `{fps:.1f} FPS` (`{dt*1000:.1f} ms`)"
        )

    return (
        annotated_rgb,
        f"{fps:.1f} FPS ({dt*1000:.1f} ms)",
        str(total_v),
        f"{n_h} compliant / {n_nh} no-helmet",
        status_md,
        df,
        load_evidence_gallery(),
    )


# ==============================================================================
# MODE 2: VIDEO UPLOAD
# ==============================================================================
def convert_to_browser_mp4(raw_mp4: Path) -> Path:
    """Re-encode mp4v to H.264 if ffmpeg is available so HTML5 <video> plays in all browsers."""
    ffmpeg_bin = shutil.which("ffmpeg")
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
        subprocess.run(cmd, check=True, timeout=60)
        if h264_mp4.exists() and h264_mp4.stat().st_size > 0:
            return h264_mp4
    except Exception:
        pass
    return raw_mp4


def process_video_mode(
    video_path: str | None,
    conf_thresh: float = DEFAULT_CONF_THRESHOLD,
    confirm_frames: int = DEFAULT_CONFIRM_FRAMES,
    cooldown_frames: int = DEFAULT_COOLDOWN_FRAMES,
):
    """Run multi-frame violation detection across an uploaded video file."""
    if not video_path:
        df = load_violation_log_df()
        return None, "0.0 FPS", str(len(df)), "0", "Upload or select a sample video to begin.", df, load_evidence_gallery()

    model, device = get_model()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        df = load_violation_log_df()
        return None, "0.0 FPS", str(len(df)), "0", f"Error: Could not open video `{video_path}`.", df, load_evidence_gallery()

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 640)
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if src_fps <= 0 or src_fps > 240:
        src_fps = 25.0

    out_dir = Path(tempfile.mkdtemp(prefix="sitesentinel_video_"))
    raw_out = out_dir / "annotated_output.mp4"
    writer = cv2.VideoWriter(str(raw_out), cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))

    cfg = ViolationConfig(
        conf_threshold=float(conf_thresh),
        confirm_frames=int(confirm_frames),
        cooldown_frames=int(cooldown_frames),
        log_csv_path=DEFAULT_LOG_CSV,
        evidence_dir=DEFAULT_EVIDENCE_DIR,
    )
    engine = ViolationEngine(config=cfg, source_name=Path(video_path).name)

    frame_idx = 0
    fps_ema = 28.0
    sum_fps = 0.0
    max_h_seen = 0
    total_h_boxes = 0
    total_nh_boxes = 0

    try:
        while True:
            t0 = time.perf_counter()
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            v_sec = frame_idx / src_fps

            res = model.predict(source=frame, imgsz=640, conf=float(conf_thresh), device=device, verbose=False)[0]
            helmets, no_helmets, conflicts = extract_and_clean_detections(res, float(conf_thresh), cfg.same_head_iou_thresh)

            n_h = len(helmets)
            n_nh = len(no_helmets)
            max_h_seen = max(max_h_seen, n_h)
            total_h_boxes += n_h
            total_nh_boxes += n_nh
            max_nh_conf = max((d["conf"] for d in no_helmets), default=0.0)

            triggered = engine.step(frame_idx, v_sec, n_h, n_nh, max_nh_conf, conflicts)
            annotated = render_violation_hud(frame, helmets, no_helmets, engine, fps_ema, frame_idx, triggered)

            if triggered:
                engine.log_violation(annotated, frame_idx, v_sec, n_h, n_nh, max_nh_conf)

            writer.write(annotated)

            dt = time.perf_counter() - t0
            inst_fps = 1.0 / max(1e-5, dt)
            fps_ema = inst_fps if frame_idx == 1 else (0.85 * fps_ema + 0.15 * inst_fps)
            sum_fps += inst_fps
    finally:
        cap.release()
        writer.release()

    final_video = convert_to_browser_mp4(raw_out)
    avg_fps = sum_fps / max(1, frame_idx)
    avg_h_per_frame = total_h_boxes / max(1, frame_idx)
    df = load_violation_log_df()

    status_md = (
        f"### Video Processing Complete (`{Path(video_path).name}`)\n"
        f"- **Frames Processed:** `{frame_idx}` (`{frame_idx/src_fps:.1f}s`) at **`{avg_fps:.1f} FPS`** End-to-End\n"
        f"- **Confirmed Violations in This Video:** **`{engine.session_violations}`** "
        f"(requiring `{int(confirm_frames)}` consecutive frames, `{int(cooldown_frames)}` cooldown frames)\n"
        f"- **Compliant Workers (Wearing Helmets):** peak `{max_h_seen}` / avg `{avg_h_per_frame:.1f}` per frame (`{total_h_boxes}` total helmet boxes)"
    )

    return (
        str(final_video),
        f"{avg_fps:.1f} FPS (Video E2E)",
        f"{engine.session_violations} in video ({len(df)} total logged)",
        f"Peak {max_h_seen} / Avg {avg_h_per_frame:.1f} per frame",
        status_md,
        df,
        load_evidence_gallery(),
    )


# ==============================================================================
# MODE 3: LIVE WEBCAM STREAMING
# ==============================================================================
def process_webcam_stream(
    frame_rgb: np.ndarray | None,
    conf_thresh: float = DEFAULT_CONF_THRESHOLD,
    confirm_frames: int = DEFAULT_CONFIRM_FRAMES,
    cooldown_frames: int = DEFAULT_COOLDOWN_FRAMES,
):
    """Process a single live webcam frame streamed from the browser."""
    global _WEBCAM_FRAME_IDX, _WEBCAM_FPS_EMA
    if frame_rgb is None:
        df = load_violation_log_df()
        return None, "0.0 FPS", str(len(df)), "0", "Waiting for webcam frames...", df, load_evidence_gallery()

    model, device = get_model()
    engine = get_webcam_engine(conf_thresh, confirm_frames, cooldown_frames)

    t0 = time.perf_counter()
    _WEBCAM_FRAME_IDX += 1
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

    res = model.predict(source=frame_bgr, imgsz=640, conf=float(conf_thresh), device=device, verbose=False)[0]
    helmets, no_helmets, conflicts = extract_and_clean_detections(res, float(conf_thresh), engine.config.same_head_iou_thresh)

    n_h = len(helmets)
    n_nh = len(no_helmets)
    max_nh_conf = max((d["conf"] for d in no_helmets), default=0.0)

    triggered = engine.step(_WEBCAM_FRAME_IDX, _WEBCAM_FRAME_IDX / 25.0, n_h, n_nh, max_nh_conf, conflicts)
    annotated_bgr = render_violation_hud(frame_bgr, helmets, no_helmets, engine, _WEBCAM_FPS_EMA, _WEBCAM_FRAME_IDX, triggered)

    if triggered:
        engine.log_violation(annotated_bgr, _WEBCAM_FRAME_IDX, _WEBCAM_FRAME_IDX / 25.0, n_h, n_nh, max_nh_conf)

    dt = time.perf_counter() - t0
    inst_fps = 1.0 / max(1e-5, dt)
    _WEBCAM_FPS_EMA = inst_fps if _WEBCAM_FRAME_IDX == 1 else (0.85 * _WEBCAM_FPS_EMA + 0.15 * inst_fps)

    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    df = load_violation_log_df()

    status_md = (
        f"### Live Webcam Stream Active (Frame `{_WEBCAM_FRAME_IDX}`)\n"
        f"- **Wearing Helmet:** `{n_h}` | **No Helmet:** `{n_nh}` | "
        f"**Streak:** `{min(engine.consecutive_no_helmet, int(confirm_frames))}/{int(confirm_frames)}` frames\n"
        f"- **Live Speed:** `{_WEBCAM_FPS_EMA:.1f} FPS` (`{dt*1000:.1f} ms`)"
    )

    return (
        annotated_rgb,
        f"{_WEBCAM_FPS_EMA:.1f} FPS ({dt*1000:.1f} ms)",
        f"{engine.session_violations} session ({len(df)} total)",
        f"{n_h} compliant / {n_nh} no-helmet",
        status_md,
        df,
        load_evidence_gallery(),
    )


def clear_all_logs():
    """Reset the CSV violation log, evidence photos, and live webcam streak counter."""
    global _WEBCAM_ENGINE, _WEBCAM_FRAME_IDX
    _WEBCAM_ENGINE = None
    _WEBCAM_FRAME_IDX = 0
    if DEFAULT_LOG_CSV.exists():
        DEFAULT_LOG_CSV.unlink()
    if DEFAULT_EVIDENCE_DIR.exists():
        for p in DEFAULT_EVIDENCE_DIR.glob("*.jpg"):
            p.unlink()
    # Re-create empty CSV header
    ViolationEngine(config=ViolationConfig())
    df = load_violation_log_df()
    return "0", "Logs and evidence photos cleared.", df, []


def refresh_sidebar():
    df = load_violation_log_df()
    return str(len(df)), df, load_evidence_gallery()


# ==============================================================================
# GRADIO UI BUILDER
# ==============================================================================
CUSTOM_CSS = """
.gradio-container { max-width: 1440px !important; }
.metric-box textarea { font-weight: 700 !important; font-size: 1.05rem !important; }
"""


def build_app() -> gr.Blocks:
    # Preload singleton model once at startup
    get_model()

    sample_images = [
        str(p) for p in [
            ROOT / "data" / "valid" / "images" / "005090_jpg.rf.dba2b3892d259d40bd74ca84c590fc17.jpg",
            ROOT / "data" / "valid" / "images" / "004851_jpg.rf.4984ce348d272f6d37af7c631eca3a37.jpg",
            ROOT / "assets" / "external_samples" / "external_construction_workers_1.jpg",
        ] if p.exists()
    ]

    sample_videos = [
        str(p) for p in [
            ROOT / "assets" / "violation_test_set" / "video4_multi_person_mixed.mp4",
            ROOT / "assets" / "violation_test_set" / "video3_takeoff_and_puton.mp4",
            ROOT / "assets" / "violation_test_set" / "video1_all_helmets.mp4",
            ROOT / "assets" / "sample_construction_video.mp4",
        ] if p.exists()
    ]

    with gr.Blocks(title="SiteSentinel — AI Construction Safety Monitor") as app:
        gr.Markdown(
            "# SiteSentinel — Real-Time Construction Safety & Helmet Violation Monitor\n"
            "**Fine-tuned YOLOv8s (`mAP@0.5 = 84.03%` on test set)** with **consecutive-frame violation confirmation**, "
            "**cooldown suppression**, **timestamped evidence photos**, and **live CSV logging**."
        )

        with gr.Row():
            # LEFT COLUMN: 3 Detection Modes (Image Upload, Video Upload, Live Webcam)
            with gr.Column(scale=7):
                status_banner = gr.Markdown("### Ready — Select Image Upload, Video Upload, or Live Webcam below.")

                with gr.Tabs():
                    # TAB 1: IMAGE UPLOAD
                    with gr.TabItem("1. Image Upload"):
                        with gr.Row():
                            img_input = gr.Image(type="numpy", label="Upload Construction Site Image", height=420)
                            img_output = gr.Image(type="numpy", label="Annotated Detection Output", height=420)
                        with gr.Row():
                            img_run_btn = gr.Button("Run Helmet Detection on Image", variant="primary")
                            img_log_chk = gr.Checkbox(value=True, label="Log detected image violations to CSV & Evidence Gallery")
                        if sample_images:
                            gr.Examples(
                                examples=[[p] for p in sample_images],
                                inputs=[img_input],
                                label="Sample Construction Site Photos (Click to Load)",
                            )

                    # TAB 2: VIDEO UPLOAD
                    with gr.TabItem("2. Video Upload (Multi-Frame Violation Logic)"):
                        with gr.Row():
                            vid_input = gr.Video(label="Upload Construction Site Video (.mp4)", height=420)
                            vid_output = gr.Video(label="Processed Video with Multi-Frame Alerts & HUD", height=420)
                        vid_run_btn = gr.Button("Process Video & Confirm Multi-Frame Violations", variant="primary")
                        if sample_videos:
                            gr.Examples(
                                examples=[[p] for p in sample_videos],
                                inputs=[vid_input],
                                label="Labelled Test Videos (Click to Load, Then Click Process Video)",
                            )

                    # TAB 3: LIVE WEBCAM
                    with gr.TabItem("3. Live Webcam (Bonus Real-Time Stream)"):
                        gr.Markdown(
                            "Click the webcam icon below to allow camera access and stream live frames, "
                            "or capture a webcam snapshot for instant detection."
                        )
                        with gr.Row():
                            webcam_input = gr.Image(
                                sources=["webcam"],
                                type="numpy",
                                streaming=True,
                                label="Live Webcam Input Stream",
                                height=400,
                            )
                            webcam_output = gr.Image(
                                type="numpy",
                                label="Real-Time Annotated Webcam Stream",
                                height=400,
                            )
                        webcam_snap_btn = gr.Button("Analyze Current Webcam Frame", variant="secondary")

            # RIGHT COLUMN: Sidebar Telemetry, Sliders, Evidence Gallery & Violation Log Table
            with gr.Column(scale=5):
                gr.Markdown("### Live Telemetry & Controls")
                with gr.Row():
                    fps_box = gr.Textbox(
                        value="28.8 FPS (MPS GPU)",
                        label="Live / Average Speed (FPS)",
                        interactive=False,
                        elem_classes=["metric-box"],
                    )
                    total_violations_box = gr.Textbox(
                        value=str(get_total_logged_violations()),
                        label="Total Confirmed Violations",
                        interactive=False,
                        elem_classes=["metric-box"],
                    )
                compliant_box = gr.Textbox(
                    value="Ready",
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
                    info="Default 0.35 (F1 peak plateau from Checkpoint 4). Higher = fewer false alarms; Lower = higher recall.",
                )
                with gr.Row():
                    confirm_slider = gr.Slider(
                        minimum=1,
                        maximum=20,
                        value=DEFAULT_CONFIRM_FRAMES,
                        step=1,
                        label="Consecutive Frames to Confirm Violation",
                        info="Default 8 frames (~0.27s at 30 FPS) to filter transient glitches.",
                    )
                    cooldown_slider = gr.Slider(
                        minimum=10,
                        maximum=90,
                        value=DEFAULT_COOLDOWN_FRAMES,
                        step=5,
                        label="Cooldown Frames After Alert",
                        info="Default 45 frames (~1.5s) to prevent duplicate alert spam.",
                    )

                gr.Markdown("### Saved Violation Evidence Photos")
                evidence_gallery = gr.Gallery(
                    value=load_evidence_gallery(),
                    label="Timestamped Evidence Snapshots (violations/)",
                    columns=3,
                    height=220,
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
                    refresh_btn = gr.Button("Refresh Log & Gallery", variant="secondary")
                    clear_btn = gr.Button("Clear Violation Log & Evidence", variant="stop")

        shared_outputs = [
            fps_box,
            total_violations_box,
            compliant_box,
            status_banner,
            log_table,
            evidence_gallery,
        ]

        # Wire Image Mode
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

        # Wire Video Mode
        vid_run_btn.click(
            fn=process_video_mode,
            inputs=[vid_input, conf_slider, confirm_slider, cooldown_slider],
            outputs=[vid_output, *shared_outputs],
        )

        # Wire Live Webcam Streaming Mode
        webcam_input.stream(
            fn=process_webcam_stream,
            inputs=[webcam_input, conf_slider, confirm_slider, cooldown_slider],
            outputs=[webcam_output, *shared_outputs],
        )
        webcam_snap_btn.click(
            fn=process_webcam_stream,
            inputs=[webcam_input, conf_slider, confirm_slider, cooldown_slider],
            outputs=[webcam_output, *shared_outputs],
        )

        # Wire Sidebar Buttons
        refresh_btn.click(
            fn=refresh_sidebar,
            inputs=[],
            outputs=[total_violations_box, log_table, evidence_gallery],
        )
        clear_btn.click(
            fn=clear_all_logs,
            inputs=[],
            outputs=[total_violations_box, status_banner, log_table, evidence_gallery],
        )

    return app


def main():
    parser = argparse.ArgumentParser(description="SiteSentinel Gradio Web App")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host address")
    parser.add_argument("--port", type=int, default=7860, help="Port number")
    parser.add_argument("--share", action="store_true", help="Create public Gradio share link")
    args = parser.parse_args()

    app = build_app()
    app.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        allowed_paths=[str(ROOT)],
        css=CUSTOM_CSS,
    )


if __name__ == "__main__":
    main()
