#!/usr/bin/env python3
"""
Command-line runner for multi-frame helmet violation monitoring (`src/violation_monitor.py`).
Uses the violation state machine defined in `src/violation_logic.py`.
"""

import argparse
import json
import shutil
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from violation_logic import (
    DEFAULT_COOLDOWN_FRAMES,
    DEFAULT_CONFIRM_FRAMES,
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_EVIDENCE_DIR,
    DEFAULT_LOG_CSV,
    ROOT,
    ViolationConfig,
    ViolationEngine,
    extract_and_clean_detections,
)

DEFAULT_MODEL = ROOT / "models" / "best.pt"

# BGR Color Palette
COLOR_HELMET = (94, 197, 34)       # Bright Green
COLOR_NO_HELMET = (68, 68, 239)    # Bright Red
COLOR_HUD_BG = (30, 23, 15)        # Dark Slate
COLOR_ALERT_BG = (28, 28, 185)     # Deep Crimson Alert Banner
COLOR_ALERT_BORDER = (45, 45, 245) # Bright Red Frame Border
COLOR_WARN_STREAK = (11, 158, 245) # Amber Streak Indicator
COLOR_FPS = (248, 189, 56)         # Sky Blue
COLOR_WHITE = (255, 255, 255)


def get_best_device(requested: str | None = None) -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def render_violation_hud(
    frame: np.ndarray,
    helmets: list[dict],
    no_helmets: list[dict],
    engine: ViolationEngine,
    e2e_fps: float,
    frame_idx: int,
    triggered_now: bool,
) -> np.ndarray:
    """Draw bounding boxes, live counters, streak progress, and red violation warning on frame."""
    annotated = frame.copy()
    H, W = annotated.shape[:2]
    hud_h = 68

    # 1. Draw Top Dark HUD Bar first so bounding-box labels drawn after are never dimmed or hidden underneath it
    overlay = annotated.copy()
    cv2.rectangle(overlay, (0, 0), (W, hud_h), COLOR_HUD_BG, -1)
    cv2.addWeighted(overlay, 0.86, annotated, 0.14, 0, annotated)

    c1_str = f"Wearing Helmet: {len(helmets)}"
    c2_str = f"No Helmet: {len(no_helmets)}"
    c3_str = f"Total Violations: {engine.session_violations}"
    cv2.putText(annotated, c1_str, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.60, COLOR_HELMET, 2, cv2.LINE_AA)
    cv2.putText(
        annotated,
        c2_str,
        (215, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        COLOR_NO_HELMET if no_helmets else (180, 180, 180),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        annotated,
        c3_str,
        (385, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        COLOR_NO_HELMET if engine.session_violations > 0 else COLOR_WHITE,
        2,
        cv2.LINE_AA,
    )

    req_f = engine.config.confirm_frames
    streak_capped = min(engine.consecutive_no_helmet, req_f)
    if engine.source_name == "live_webcam":
        live_state = "VIOLATION ACTIVE" if no_helmets else ("PPE COMPLIANT" if helmets else "SCANNING")
        info_str = (
            f"FPS: {e2e_fps:.1f} | Frame: #{frame_idx} | "
            f"Cadence: 1.0s Live Scan | Status: {live_state}"
        )
    else:
        info_str = (
            f"FPS: {e2e_fps:.1f} | Frame: {frame_idx} | "
            f"Streak: {streak_capped}/{req_f}f "
            f"(raw:{engine.consecutive_no_helmet}f) | Cooldown: {engine.cooldown_remaining}f"
        )
    info_col = COLOR_WARN_STREAK if len(no_helmets) > 0 or engine.consecutive_no_helmet > 0 else COLOR_FPS
    cv2.putText(annotated, info_str, (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.50, info_col, 1, cv2.LINE_AA)

    # 2. Draw Bounding Boxes & Crisp Labels (if a box top edge is inside the top HUD bar, place label inside the box)
    for det in helmets + no_helmets:
        x1, y1, x2, y2 = det["xyxy"]
        is_h = det["cid"] == 0
        color = COLOR_HELMET if is_h else COLOR_NO_HELMET
        label = f"{'helmet' if is_h else 'no_helmet'} {det['conf']:.2f}"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        ty1 = y1 - th - 8
        if ty1 < hud_h + 2:
            ty1 = max(hud_h + 2, y1 + 4)
        lx2 = min(W - 2, x1 + tw + 8)
        cv2.rectangle(annotated, (x1, ty1), (lx2, ty1 + th + 8), color, -1)
        cv2.putText(annotated, label, (x1 + 4, ty1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.52, COLOR_WHITE, 1, cv2.LINE_AA)

    # 3. Draw Bottom Red Alert Banner when a violation is confirmed
    if triggered_now or engine.alert_banner_remaining > 0:
        cv2.rectangle(annotated, (0, 0), (W - 1, H - 1), COLOR_ALERT_BORDER, 8)
        b_top = H - 56
        alert_ov = annotated.copy()
        cv2.rectangle(alert_ov, (0, b_top), (W, H), COLOR_ALERT_BG, -1)
        cv2.addWeighted(alert_ov, 0.90, annotated, 0.10, 0, annotated)

        if engine.source_name == "live_webcam":
            alert_msg = (
                f"ALERT: VIOLATION #{engine.last_alert_id} CONFIRMED "
                f"(1s LIVE WEBCAM SCAN) - PHOTO & CSV LOGGED"
            )
        else:
            alert_msg = (
                f"ALERT: VIOLATION #{engine.last_alert_id} CONFIRMED "
                f"({req_f} CONSECUTIVE FRAMES) - PHOTO & CSV LOGGED"
            )
        cv2.putText(
            annotated,
            alert_msg,
            (12, b_top + 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            COLOR_WHITE,
            2,
            cv2.LINE_AA,
        )

    return annotated


def run_violation_monitor(
    source: str,
    model_path: Path = DEFAULT_MODEL,
    conf_thresh: float = DEFAULT_CONF_THRESHOLD,
    imgsz: int = 640,
    confirm_frames: int = DEFAULT_CONFIRM_FRAMES,
    cooldown_frames: int = DEFAULT_COOLDOWN_FRAMES,
    log_csv_path: Path = DEFAULT_LOG_CSV,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    reset_logs: bool = False,
    show: bool = False,
    save_video: Path | None = None,
    max_frames: int = 0,
    preloaded_model: YOLO | None = None,
    detect_every_n: int = 1,
) -> dict:
    if reset_logs:
        if log_csv_path.exists():
            log_csv_path.unlink()
        if evidence_dir.exists():
            for p in evidence_dir.glob("*.jpg"):
                p.unlink()

    device = "cpu" if str(model_path).endswith(".onnx") else get_best_device()
    model = preloaded_model if preloaded_model is not None else YOLO(str(model_path), task="detect")

    if preloaded_model is None:
        dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
        model.predict(source=dummy, imgsz=imgsz, conf=conf_thresh, device=device, verbose=False)

    is_webcam = source.isdigit()
    cap_source = int(source) if is_webcam else source
    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 640)
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if src_fps <= 0 or src_fps > 240:
        src_fps = 25.0

    writer = None
    if save_video is not None:
        save_video.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(save_video), cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (actual_w, actual_h))

    cfg = ViolationConfig(
        conf_threshold=conf_thresh,
        confirm_frames=confirm_frames,
        cooldown_frames=cooldown_frames,
        log_csv_path=log_csv_path,
        evidence_dir=evidence_dir,
    )
    engine = ViolationEngine(
        config=cfg,
        source_name="webcam_0" if is_webcam else Path(source).name,
    )

    recent_fps = deque(maxlen=300)
    sum_fps = 0.0
    frame_idx = 0
    fps_ema = 28.0
    raw_no_helmet_frames = 0
    total_helmet_boxes = 0
    total_no_helmet_boxes = 0
    last_dets: tuple[list, list, int] = ([], [], 0)
    yolo_calls = 0
    t_run_start = time.perf_counter()

    try:
        while True:
            t0 = time.perf_counter()
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            video_time_sec = frame_idx / src_fps

            if (frame_idx - 1) % max(1, detect_every_n) == 0 or frame_idx == 1:
                res = model.predict(source=frame, imgsz=imgsz, conf=conf_thresh, device=device, verbose=False)[0]
                last_dets = extract_and_clean_detections(
                    res,
                    conf_thresh,
                    cfg.same_head_iou_thresh,
                    frame_bgr=frame,
                    enable_pose_webcam=is_webcam,
                    detector_model=model,
                    detector_device=device,
                )
                yolo_calls += 1
            helmets, no_helmets, conflicts = last_dets

            n_h = len(helmets)
            n_nh = len(no_helmets)
            max_nh_conf = max((d["conf"] for d in no_helmets), default=0.0)

            total_helmet_boxes += n_h
            total_no_helmet_boxes += n_nh
            if n_nh > 0:
                raw_no_helmet_frames += 1

            triggered_now = engine.step(frame_idx, video_time_sec, n_h, n_nh, max_nh_conf, conflicts)
            annotated = render_violation_hud(frame, helmets, no_helmets, engine, fps_ema, frame_idx, triggered_now)

            if triggered_now:
                engine.log_violation(annotated, frame_idx, video_time_sec, n_h, n_nh, max_nh_conf)

            if writer is not None:
                writer.write(annotated)

            if show:
                cv2.imshow("SiteSentinel - Violation Monitor (q:Quit)", annotated)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break

            dt = time.perf_counter() - t0
            inst_fps = 1.0 / max(1e-5, dt)
            fps_ema = inst_fps if frame_idx == 1 else (0.85 * fps_ema + 0.15 * inst_fps)
            recent_fps.append(inst_fps)
            sum_fps += inst_fps

            if max_frames > 0 and frame_idx >= max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
            cv2.waitKey(1)

    return {
        "source": str(source),
        "frames_processed": frame_idx,
        "video_duration_sec": round(frame_idx / src_fps, 2),
        "source_fps": src_fps,
        "confirm_frames_required": confirm_frames,
        "confirm_duration_sec_at_source_fps": round(confirm_frames / src_fps, 2),
        "cooldown_frames": cooldown_frames,
        "conf_threshold": conf_thresh,
        "imgsz": imgsz,
        "detect_every_n_frames": detect_every_n,
        "yolo_calls": yolo_calls,
        "average_end_to_end_fps": round(frame_idx / max(1e-6, time.perf_counter() - t_run_start), 2),
        "raw_frames_with_no_helmet": raw_no_helmet_frames,
        "confirmed_violations_count": engine.session_violations,
        "same_head_conflicts_resolved": engine.same_head_conflicts_resolved,
        "total_helmet_detections": total_helmet_boxes,
        "total_no_helmet_detections": total_no_helmet_boxes,
        "csv_log_path": str(log_csv_path),
        "evidence_dir": str(evidence_dir),
        "violation_events": engine.events,
        "saved_video": str(save_video) if save_video else None,
    }


def main():
    parser = argparse.ArgumentParser(description="SiteSentinel Multi-Frame Violation Monitor")
    parser.add_argument("--source", type=str, default="0", help="Webcam ('0') or video path")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to best.pt or best.onnx")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF_THRESHOLD, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size (640 / 480 / 416 / 320)")
    parser.add_argument("--skip", type=int, default=1, help="Run YOLO on every Nth frame (1 = every frame)")
    parser.add_argument("--confirm-frames", type=int, default=DEFAULT_CONFIRM_FRAMES, help="Consecutive frames to confirm")
    parser.add_argument("--cooldown-frames", type=int, default=DEFAULT_COOLDOWN_FRAMES, help="Cooldown frames after alert")
    parser.add_argument("--log-csv", type=Path, default=DEFAULT_LOG_CSV, help="CSV violation log output path")
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR, help="Directory for evidence photos")
    parser.add_argument("--reset-logs", action="store_true", help="Clear existing CSV and evidence photos before run")
    parser.add_argument("--show", action="store_true", help="Display live window")
    parser.add_argument("--save-video", type=Path, default=None, help="Output annotated MP4 path")
    parser.add_argument("--max-frames", type=int, default=0, help="Max frames to process")
    args = parser.parse_args()

    summary = run_violation_monitor(
        source=args.source,
        model_path=args.model,
        conf_thresh=args.conf,
        imgsz=args.imgsz,
        confirm_frames=args.confirm_frames,
        cooldown_frames=args.cooldown_frames,
        log_csv_path=args.log_csv,
        evidence_dir=args.evidence_dir,
        reset_logs=args.reset_logs,
        show=args.show,
        save_video=args.save_video,
        max_frames=args.max_frames,
        detect_every_n=args.skip,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
