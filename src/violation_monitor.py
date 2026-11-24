#!/usr/bin/env python3
"""
SiteSentinel — Checkpoint 6: Multi-Frame Violation Confirmation, Alerting & Logging Engine.

Core Logic:
- Single-frame detections of 'no_helmet' are not enough to trigger an alert.
- A violation is confirmed only when 'no_helmet' is detected for N consecutive frames
  (default: --confirm-frames 8).
- Once confirmed, if not in cooldown:
    1. Displays a prominent RED WARNING banner & crimson border on screen.
    2. Saves the annotated frame as a timestamped evidence photo in logs/evidence/.
    3. Appends a structured record to logs/violations.csv.
    4. Activates a cooldown (--cooldown-frames 35) so the same continuous violation
       does not trigger repeated duplicate alerts.
- Shows live on-screen counters for:
    - Total Confirmed Violations
    - Compliant Workers (Wearing Helmets)
    - Unprotected Workers (No Helmet)
    - Consecutive Violation Frame Streak (e.g., 5/8) & Cooldown status
    - Live End-to-End FPS

Usage:
  # Run on test video
  python3 src/violation_monitor.py \
    --source assets/violation_test_video.mp4 \
    --confirm-frames 8 \
    --cooldown-frames 35 \
    --save-video assets/violation_test_video_annotated.mp4

  # Run on live webcam
  python3 src/violation_monitor.py --source 0 --confirm-frames 8 --cooldown-frames 35 --show
"""

import argparse
import csv
import json
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "best.pt"
DEFAULT_LOG_CSV = ROOT / "logs" / "violations.csv"
DEFAULT_EVIDENCE_DIR = ROOT / "logs" / "evidence"

# BGR Color Palette
COLOR_HELMET = (94, 197, 34)       # Bright Green
COLOR_NO_HELMET = (68, 68, 239)    # Bright Red
COLOR_HUD_BG = (30, 23, 15)        # Dark Slate
COLOR_ALERT_BG = (28, 28, 185)     # Deep Crimson Alert Banner
COLOR_ALERT_BORDER = (45, 45, 245) # Bright Red Frame Border
COLOR_WARN_STREAK = (11, 158, 245) # Amber Streak Indicator
COLOR_FPS = (248, 189, 56)         # Sky Blue
COLOR_WHITE = (255, 255, 255)


@dataclass
class ViolationTracker:
    """State machine for consecutive-frame violation confirmation and cooldown."""
    confirm_frames: int = 8
    cooldown_frames: int = 35
    alert_display_frames: int = 25
    log_csv_path: Path = DEFAULT_LOG_CSV
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR
    source_name: str = "stream"

    consecutive_no_helmet: int = 0
    cooldown_remaining: int = 0
    alert_banner_remaining: int = 0
    total_violations: int = 0
    last_alert_id: int = 0
    last_evidence_path: str = ""
    events: list[dict] = field(default_factory=list)

    def __post_init__(self):
        self.log_csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        if not self.log_csv_path.exists():
            with open(self.log_csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "violation_id",
                    "timestamp_iso",
                    "source",
                    "frame_number",
                    "video_time_sec",
                    "no_helmet_count",
                    "helmet_count",
                    "max_no_helmet_conf",
                    "consecutive_frames",
                    "cooldown_frames",
                    "evidence_photo_path",
                ])

    def update(
        self,
        frame_idx: int,
        video_time_sec: float,
        n_helmet: int,
        n_no_helmet: int,
        max_nh_conf: float,
    ) -> bool:
        """
        Update streak and cooldown counters for the current frame.
        Returns True if a NEW violation alert is triggered on this exact frame.
        """
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
        if self.alert_banner_remaining > 0:
            self.alert_banner_remaining -= 1

        if n_no_helmet > 0:
            self.consecutive_no_helmet += 1
        else:
            self.consecutive_no_helmet = 0

        triggered_now = False
        if self.consecutive_no_helmet >= self.confirm_frames and self.cooldown_remaining == 0:
            triggered_now = True
            self.total_violations += 1
            self.last_alert_id = self.total_violations
            self.cooldown_remaining = self.cooldown_frames
            self.alert_banner_remaining = self.alert_display_frames

        return triggered_now

    def record_violation(
        self,
        annotated_frame: np.ndarray,
        frame_idx: int,
        video_time_sec: float,
        n_helmet: int,
        n_no_helmet: int,
        max_nh_conf: float,
    ) -> dict:
        """Save the timestamped evidence photo and append a row to the CSV log."""
        now = datetime.now()
        ts_file = now.strftime("%Y%m%d_%H%M%S_%f")[:-3]
        ts_iso = now.isoformat(timespec="milliseconds")
        photo_name = f"violation_{self.last_alert_id:02d}_{ts_file}_frame{frame_idx:04d}.jpg"
        photo_path = self.evidence_dir / photo_name

        cv2.imwrite(str(photo_path), annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
        rel_photo = str(photo_path.relative_to(ROOT)) if photo_path.is_relative_to(ROOT) else str(photo_path)
        self.last_evidence_path = rel_photo

        event = {
            "violation_id": self.last_alert_id,
            "timestamp_iso": ts_iso,
            "source": self.source_name,
            "frame_number": frame_idx,
            "video_time_sec": round(video_time_sec, 2),
            "no_helmet_count": n_no_helmet,
            "helmet_count": n_helmet,
            "max_no_helmet_conf": round(max_nh_conf, 4),
            "consecutive_frames": self.consecutive_no_helmet,
            "cooldown_frames": self.cooldown_frames,
            "evidence_photo_path": rel_photo,
        }
        self.events.append(event)

        with open(self.log_csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                event["violation_id"],
                event["timestamp_iso"],
                event["source"],
                event["frame_number"],
                event["video_time_sec"],
                event["no_helmet_count"],
                event["helmet_count"],
                event["max_no_helmet_conf"],
                event["consecutive_frames"],
                event["cooldown_frames"],
                event["evidence_photo_path"],
            ])
            f.flush()

        return event


def get_best_device(requested: str | None = None) -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def extract_detections(result, conf_thresh: float):
    """Return lists of helmet boxes and no_helmet boxes above conf_thresh."""
    helmets = []
    no_helmets = []
    if result.boxes is not None:
        for box in result.boxes:
            cid = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            if conf < conf_thresh:
                continue
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            item = {"cid": cid, "conf": conf, "xyxy": (x1, y1, x2, y2)}
            if cid == 0:
                helmets.append(item)
            else:
                no_helmets.append(item)
    return helmets, no_helmets


def render_violation_hud(
    frame: np.ndarray,
    helmets: list[dict],
    no_helmets: list[dict],
    tracker: ViolationTracker,
    e2e_fps: float,
    frame_idx: int,
    triggered_now: bool,
) -> np.ndarray:
    """Draw bounding boxes, live counters, streak progress, and red violation warning on frame."""
    annotated = frame.copy()
    H, W = annotated.shape[:2]

    # 1. Draw bounding boxes
    for det in helmets + no_helmets:
        x1, y1, x2, y2 = det["xyxy"]
        is_h = det["cid"] == 0
        color = COLOR_HELMET if is_h else COLOR_NO_HELMET
        label = f"{'helmet' if is_h else 'no_helmet'} {det['conf']:.2f}"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        ty1 = max(0, y1 - th - 8)
        cv2.rectangle(annotated, (x1, ty1), (x1 + tw + 8, ty1 + th + 8), color, -1)
        cv2.putText(annotated, label, (x1 + 4, ty1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.52, COLOR_WHITE, 1, cv2.LINE_AA)

    # 2. Top status HUD bar (Live Counters: Wearing Helmet, No Helmet, Total Violations, Streak, FPS)
    hud_h = 68
    overlay = annotated.copy()
    cv2.rectangle(overlay, (0, 0), (W, hud_h), COLOR_HUD_BG, -1)
    cv2.addWeighted(overlay, 0.86, annotated, 0.14, 0, annotated)

    # Row 1: Live counters
    c1_str = f"Wearing Helmet: {len(helmets)}"
    c2_str = f"No Helmet: {len(no_helmets)}"
    c3_str = f"Total Violations: {tracker.total_violations}"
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
        COLOR_NO_HELMET if tracker.total_violations > 0 else COLOR_WHITE,
        2,
        cv2.LINE_AA,
    )

    # Row 2: FPS, Consecutive Streak & Cooldown status
    streak_capped = min(tracker.consecutive_no_helmet, tracker.confirm_frames)
    info_str = (
        f"FPS: {e2e_fps:.1f} | Frame: {frame_idx} | "
        f"Streak: {streak_capped}/{tracker.confirm_frames}f "
        f"(raw:{tracker.consecutive_no_helmet}f) | Cooldown: {tracker.cooldown_remaining}f"
    )
    info_col = COLOR_WARN_STREAK if tracker.consecutive_no_helmet > 0 else COLOR_FPS
    cv2.putText(annotated, info_str, (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.50, info_col, 1, cv2.LINE_AA)

    # 3. Prominent RED WARNING Banner & Crimson Border when violation is active
    if triggered_now or tracker.alert_banner_remaining > 0:
        # Draw thick red border around entire screen
        cv2.rectangle(annotated, (0, 0), (W - 1, H - 1), COLOR_ALERT_BORDER, 8)

        # Red alert banner at bottom of screen
        b_top = H - 56
        alert_ov = annotated.copy()
        cv2.rectangle(alert_ov, (0, b_top), (W, H), COLOR_ALERT_BG, -1)
        cv2.addWeighted(alert_ov, 0.90, annotated, 0.10, 0, annotated)

        alert_msg = (
            f"ALERT: VIOLATION #{tracker.last_alert_id} CONFIRMED "
            f"({tracker.confirm_frames} CONSECUTIVE FRAMES) - PHOTO & CSV LOGGED"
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
    conf_thresh: float = 0.35,
    imgsz: int = 640,
    confirm_frames: int = 8,
    cooldown_frames: int = 35,
    log_csv_path: Path = DEFAULT_LOG_CSV,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    reset_logs: bool = False,
    show: bool = False,
    save_video: Path | None = None,
    max_frames: int = 0,
) -> dict:
    if reset_logs:
        if log_csv_path.exists():
            log_csv_path.unlink()
        if evidence_dir.exists():
            for p in evidence_dir.glob("*.jpg"):
                p.unlink()

    device = get_best_device()
    model = YOLO(str(model_path))

    # Warm-up pass
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    model.predict(source=dummy, imgsz=imgsz, conf=conf_thresh, device=device, verbose=False)

    is_webcam = source.isdigit()
    cap_source = int(source) if is_webcam else source
    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 640)
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if src_fps <= 0 or src_fps > 240:
        src_fps = 30.0

    writer = None
    if save_video is not None:
        save_video.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(save_video), cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (actual_w, actual_h))

    tracker = ViolationTracker(
        confirm_frames=confirm_frames,
        cooldown_frames=cooldown_frames,
        log_csv_path=log_csv_path,
        evidence_dir=evidence_dir,
        source_name="webcam_0" if is_webcam else Path(source).name,
    )

    recent_fps = deque(maxlen=300)
    sum_fps = 0.0
    frame_idx = 0
    fps_ema = 30.0
    raw_no_helmet_frames = 0
    total_helmet_boxes = 0
    total_no_helmet_boxes = 0

    try:
        while True:
            t0 = time.perf_counter()
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            video_time_sec = frame_idx / src_fps

            res = model.predict(source=frame, imgsz=imgsz, conf=conf_thresh, device=device, verbose=False)[0]
            helmets, no_helmets = extract_detections(res, conf_thresh)

            n_h = len(helmets)
            n_nh = len(no_helmets)
            max_nh_conf = max((d["conf"] for d in no_helmets), default=0.0)

            total_helmet_boxes += n_h
            total_no_helmet_boxes += n_nh
            if n_nh > 0:
                raw_no_helmet_frames += 1

            triggered_now = tracker.update(frame_idx, video_time_sec, n_h, n_nh, max_nh_conf)
            annotated = render_violation_hud(frame, helmets, no_helmets, tracker, fps_ema, frame_idx, triggered_now)

            if triggered_now:
                tracker.record_violation(annotated, frame_idx, video_time_sec, n_h, n_nh, max_nh_conf)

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
        "confirm_frames_required": confirm_frames,
        "cooldown_frames": cooldown_frames,
        "conf_threshold": conf_thresh,
        "average_end_to_end_fps": round(sum_fps / max(1, frame_idx), 2),
        "raw_frames_with_no_helmet": raw_no_helmet_frames,
        "confirmed_violations_count": tracker.total_violations,
        "total_helmet_detections": total_helmet_boxes,
        "total_no_helmet_detections": total_no_helmet_boxes,
        "csv_log_path": str(log_csv_path),
        "evidence_dir": str(evidence_dir),
        "violation_events": tracker.events,
        "saved_video": str(save_video) if save_video else None,
    }


def main():
    parser = argparse.ArgumentParser(description="SiteSentinel Multi-Frame Violation Monitor")
    parser.add_argument("--source", type=str, default="0", help="Webcam ('0') or video path")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to best.pt")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--confirm-frames", type=int, default=8, help="Consecutive frames to confirm a violation")
    parser.add_argument("--cooldown-frames", type=int, default=35, help="Cooldown frames after an alert")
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
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
