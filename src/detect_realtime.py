#!/usr/bin/env python3
"""
SiteSentinel — Checkpoint 5: Real-Time Webcam & Video Detection Script.

Features:
- Accepts live webcam (--source 0) or video file (--source path/to/video.mp4)
- Runs fine-tuned YOLOv8s (models/best.pt) on each frame using GPU/MPS acceleration
- Draws color-coded bounding boxes (Green = helmet, Red = no_helmet) and confidence scores
- Displays live FPS (instantaneous & smoothed average), compliant count, violation count,
  and active confidence threshold on screen
- Interactive hotkeys in live window mode:
    '1' -> conf=0.30 | '2' -> conf=0.50 | '3' -> conf=0.70 | 'q' / ESC -> quit

Usage:
  # Live webcam
  python3 src/detect_realtime.py --source 0 --conf 0.35 --show

  # Video file (display on screen and/or save annotated MP4)
  python3 src/detect_realtime.py --source assets/sample_construction_video.mp4 --conf 0.35 --save-video assets/sample_construction_video_annotated.mp4
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "best.pt"

# BGR colors for OpenCV drawing
COLOR_HELMET = (94, 197, 34)       # Bright Green
COLOR_NO_HELMET = (68, 68, 239)    # Bright Red
COLOR_HUD_BG = (30, 23, 15)        # Dark Slate
COLOR_TEXT = (255, 255, 255)
COLOR_FPS = (56, 189, 248)         # Cyan-Blue
COLOR_ALERT = (68, 68, 239)


def get_best_device() -> str:
    if torch.cuda.is_available():
        return "0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def annotate_frame(
    frame: np.ndarray,
    result,
    fps_ema: float,
    infer_ms: float,
    conf_thresh: float,
    condition_label: str = "",
) -> tuple[np.ndarray, int, int]:
    """Draw detections and the live SiteSentinel HUD (FPS, counts, threshold) onto a BGR frame."""
    annotated = frame.copy()
    H, W = annotated.shape[:2]

    n_helmet = 0
    n_no_helmet = 0

    if result.boxes is not None:
        for box in result.boxes:
            cid = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            if conf < conf_thresh:
                continue
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            is_helmet = cid == 0
            color = COLOR_HELMET if is_helmet else COLOR_NO_HELMET
            label_text = f"{'helmet' if is_helmet else 'no_helmet'} {conf:.2f}"

            if is_helmet:
                n_helmet += 1
            else:
                n_no_helmet += 1

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
            ty1 = max(0, y1 - th - 8)
            cv2.rectangle(annotated, (x1, ty1), (x1 + tw + 8, ty1 + th + 8), color, -1)
            cv2.putText(
                annotated,
                label_text,
                (x1 + 4, ty1 + th + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                COLOR_TEXT,
                1,
                cv2.LINE_AA,
            )

    # Top HUD Banner
    banner_h = 64 if condition_label else 44
    overlay = annotated.copy()
    cv2.rectangle(overlay, (0, 0), (W, banner_h), COLOR_HUD_BG, -1)
    cv2.addWeighted(overlay, 0.84, annotated, 0.16, 0, annotated)

    # FPS + Latency indicator (left)
    fps_str = f"FPS: {fps_ema:.1f} ({infer_ms:.1f} ms)"
    cv2.putText(annotated, fps_str, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.68, COLOR_FPS, 2, cv2.LINE_AA)

    # Live helmet / no_helmet counters & threshold (right)
    status_str = f"Helmet: {n_helmet} | No-Helmet: {n_no_helmet} | Conf: {conf_thresh:.2f}"
    status_col = COLOR_ALERT if n_no_helmet > 0 else COLOR_HELMET
    cv2.putText(annotated, status_str, (240, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.60, status_col, 2, cv2.LINE_AA)

    if condition_label:
        cv2.putText(
            annotated,
            condition_label,
            (12, 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (203, 213, 225),
            1,
            cv2.LINE_AA,
        )

    return annotated, n_helmet, n_no_helmet


def run_stream(
    source: str,
    model_path: Path = DEFAULT_MODEL,
    conf_thresh: float = 0.35,
    imgsz: int = 640,
    show: bool = False,
    save_video: Path | None = None,
    max_frames: int = 0,
    save_summary: Path | None = None,
) -> dict:
    device = get_best_device()
    model = YOLO(str(model_path))

    # Warm-up pass on dummy tensor so first-frame compilation doesn't skew FPS
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    model.predict(source=dummy, imgsz=imgsz, conf=conf_thresh, device=device, verbose=False)

    cap_source = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    in_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    in_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 640)
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if src_fps <= 0 or src_fps > 240:
        src_fps = 30.0

    writer = None
    if save_video is not None:
        save_video.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(save_video), fourcc, src_fps, (in_w, in_h))

    frame_idx = 0
    fps_ema = 0.0
    frame_fps_list = []
    infer_ms_list = []
    total_helmet_detections = 0
    total_no_helmet_detections = 0
    frames_with_violation = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t_start = time.perf_counter()
        results = model.predict(
            source=frame,
            imgsz=imgsz,
            conf=conf_thresh,
            device=device,
            verbose=False,
        )
        t_infer = time.perf_counter()

        infer_ms = (t_infer - t_start) * 1000.0
        inst_fps = 1000.0 / max(0.1, infer_ms)
        fps_ema = inst_fps if frame_idx == 0 else (0.85 * fps_ema + 0.15 * inst_fps)

        annotated, n_h, n_nh = annotate_frame(frame, results[0], fps_ema, infer_ms, conf_thresh)

        t_end = time.perf_counter()
        loop_fps = 1.0 / max(1e-5, t_end - t_start)

        frame_fps_list.append(loop_fps)
        infer_ms_list.append(infer_ms)
        total_helmet_detections += n_h
        total_no_helmet_detections += n_nh
        if n_nh > 0:
            frames_with_violation += 1

        if writer is not None:
            writer.write(annotated)

        if show:
            cv2.imshow("SiteSentinel - Real-Time Safety Monitor (1:0.3 2:0.5 3:0.7 q:Quit)", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("1"):
                conf_thresh = 0.30
            elif key == ord("2"):
                conf_thresh = 0.50
            elif key == ord("3"):
                conf_thresh = 0.70

        frame_idx += 1
        if max_frames > 0 and frame_idx >= max_frames:
            break

    cap.release()
    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()

    avg_loop_fps = round(float(np.mean(frame_fps_list)), 2) if frame_fps_list else 0.0
    median_loop_fps = round(float(np.median(frame_fps_list)), 2) if frame_fps_list else 0.0
    avg_infer_ms = round(float(np.mean(infer_ms_list)), 2) if infer_ms_list else 0.0
    pure_infer_fps = round(1000.0 / max(0.1, avg_infer_ms), 2) if avg_infer_ms > 0 else 0.0

    summary = {
        "source": str(source),
        "device": device,
        "model": str(model_path),
        "conf_threshold": conf_thresh,
        "imgsz": imgsz,
        "frames_processed": frame_idx,
        "average_end_to_end_fps": avg_loop_fps,
        "median_end_to_end_fps": median_loop_fps,
        "pure_inference_fps": pure_infer_fps,
        "average_inference_ms": avg_infer_ms,
        "total_helmet_detections": total_helmet_detections,
        "total_no_helmet_detections": total_no_helmet_detections,
        "frames_with_violation": frames_with_violation,
        "saved_video": str(save_video) if save_video else None,
    }

    if save_summary is not None:
        save_summary.parent.mkdir(parents=True, exist_ok=True)
        save_summary.write_text(json.dumps(summary, indent=2))

    return summary


def main():
    parser = argparse.ArgumentParser(description="SiteSentinel Real-Time Webcam & Video Detector")
    parser.add_argument("--source", type=str, default="0", help="Webcam index ('0') or path to video file")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to YOLOv8 .pt weights")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold (e.g. 0.3, 0.5, 0.7)")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--show", action="store_true", help="Display live video window with boxes & FPS")
    parser.add_argument("--save-video", type=Path, default=None, help="Optional output MP4 path")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = full stream)")
    parser.add_argument("--save-summary", type=Path, default=None, help="Save JSON FPS & detection report")
    args = parser.parse_args()

    report = run_stream(
        source=args.source,
        model_path=args.model,
        conf_thresh=args.conf,
        imgsz=args.imgsz,
        show=args.show,
        save_video=args.save_video,
        max_frames=args.max_frames,
        save_summary=args.save_summary,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
