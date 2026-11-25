#!/usr/bin/env python3
"""
SiteSentinel — Checkpoint 5: Real-Time Webcam & Video Detection Script.

Features:
- Accepts live webcam (--source 0) or video file (--source path/to/video.mp4)
- Requests & verifies webcam capture resolution (--cam-width, --cam-height)
- Guarantees camera & window release via try...finally (camera light always turns off)
- Uses O(1) constant-memory rolling deques (collections.deque(maxlen=300)) + running sums
  so long-running 24/7 sessions never leak memory
- Displays honest End-to-End FPS (frame read + inference + drawing) alongside inference ms
- Interactive hotkeys in live window mode:
    '1' -> conf=0.30 | '2' -> conf=0.50 | '3' -> conf=0.70 | 'q' / ESC -> quit
"""

import argparse
import json
import platform
import time
import tracemalloc
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from violation_logic import extract_and_clean_detections

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "best.pt"

# BGR colors for OpenCV drawing
COLOR_HELMET = (94, 197, 34)       # Bright Green
COLOR_NO_HELMET = (68, 68, 239)    # Bright Red
COLOR_HUD_BG = (30, 23, 15)        # Dark Slate
COLOR_TEXT = (255, 255, 255)
COLOR_FPS = (56, 189, 248)         # Cyan-Blue
COLOR_ALERT = (68, 68, 239)


def get_best_device(requested: str | None = None) -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_hardware_description(device: str) -> str:
    chip = platform.processor() or platform.machine()
    if device == "mps":
        return f"Apple Silicon Mac ({chip}, MPS GPU)"
    if device in ("0", "cuda", "cuda:0") and torch.cuda.is_available():
        return f"NVIDIA GPU ({torch.cuda.get_device_name(0)}, CUDA)"
    return f"Mac CPU ({chip}, CPU-only)"


def annotate_frame(
    frame: np.ndarray,
    result,
    e2e_fps_ema: float,
    infer_ms: float,
    conf_thresh: float,
    condition_label: str = "",
    detector_model: YOLO | None = None,
    detector_device: str | None = None,
) -> tuple[np.ndarray, int, int]:
    """Draw detections and the live SiteSentinel HUD (End-to-End FPS, counts, threshold) onto a BGR frame."""
    annotated = frame.copy()
    H, W = annotated.shape[:2]

    helmets, no_helmets, _ = extract_and_clean_detections(
        result,
        conf_thresh=conf_thresh,
        frame_bgr=frame,
        enable_pose_webcam=True,
        detector_model=detector_model,
        detector_device=detector_device,
    )
    n_helmet = len(helmets)
    n_no_helmet = len(no_helmets)

    # Top HUD Banner drawn first so bounding-box labels remain crisp and legible
    banner_h = 64 if condition_label else 44
    overlay = annotated.copy()
    cv2.rectangle(overlay, (0, 0), (W, banner_h), COLOR_HUD_BG, -1)
    cv2.addWeighted(overlay, 0.84, annotated, 0.16, 0, annotated)

    # Honest End-to-End FPS + Model Inference Latency indicator (left)
    fps_str = f"E2E FPS: {e2e_fps_ema:.1f} (Infer: {infer_ms:.1f}ms)"
    cv2.putText(annotated, fps_str, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, COLOR_FPS, 2, cv2.LINE_AA)

    # Live helmet / no_helmet counters & threshold (right)
    status_str = f"Helmet:{n_helmet} | No-Helmet:{n_no_helmet} | Conf:{conf_thresh:.2f}"
    status_col = COLOR_ALERT if n_no_helmet > 0 else COLOR_HELMET
    cv2.putText(annotated, status_str, (285, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, status_col, 2, cv2.LINE_AA)

    if condition_label:
        cv2.putText(
            annotated,
            condition_label,
            (12, 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (203, 213, 225),
            1,
            cv2.LINE_AA,
        )

    for det in helmets + no_helmets:
        x1, y1, x2, y2 = det["xyxy"]
        is_helmet = det["cid"] == 0
        color = COLOR_HELMET if is_helmet else COLOR_NO_HELMET
        label_text = f"{'helmet' if is_helmet else 'no_helmet'} {det['conf']:.2f}"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        ty1 = y1 - th - 8
        if ty1 < banner_h + 2:
            ty1 = max(banner_h + 2, y1 + 4)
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

    return annotated, n_helmet, n_no_helmet


def run_stream(
    source: str,
    model_path: Path = DEFAULT_MODEL,
    conf_thresh: float = 0.35,
    imgsz: int = 640,
    device_override: str | None = None,
    cam_width: int = 1280,
    cam_height: int = 720,
    show: bool = False,
    save_video: Path | None = None,
    max_frames: int = 0,
    save_summary: Path | None = None,
    detect_every_n: int = 1,
) -> dict:
    device = get_best_device(device_override)
    if str(model_path).endswith(".onnx"):
        device = "cpu"  # ONNX Runtime CPUExecutionProvider
    hw_desc = get_hardware_description(device)
    model = YOLO(str(model_path), task="detect")
    last_results = None
    yolo_calls = 0

    # Warm-up pass so first-frame compilation doesn't skew FPS
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    model.predict(source=dummy, imgsz=imgsz, conf=conf_thresh, device=device, verbose=False)

    is_webcam = source.isdigit()
    cap_source = int(source) if is_webcam else source
    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    if is_webcam:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_height)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 640)
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if src_fps <= 0 or src_fps > 240:
        src_fps = 30.0

    writer = None
    if save_video is not None:
        save_video.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(save_video), fourcc, src_fps, (actual_w, actual_h))

    # O(1) bounded memory buffers (never grows unbounded over multi-hour runs)
    recent_e2e_fps = deque(maxlen=300)
    recent_infer_ms = deque(maxlen=300)
    sum_e2e_fps = 0.0
    sum_infer_ms = 0.0
    frame_idx = 0
    e2e_fps_ema = 0.0
    total_helmet_detections = 0
    total_no_helmet_detections = 0
    frames_with_violation = 0

    tracemalloc.start()
    mem_start_kb = tracemalloc.get_traced_memory()[0] / 1024.0
    t_stream_start = time.perf_counter()

    try:
        while True:
            t_frame_start = time.perf_counter()
            ret, frame = cap.read()
            if not ret:
                break

            t_infer_start = time.perf_counter()
            if frame_idx % max(1, detect_every_n) == 0 or last_results is None:
                last_results = model.predict(
                    source=frame,
                    imgsz=imgsz,
                    conf=conf_thresh,
                    device=device,
                    verbose=False,
                )
                yolo_calls += 1
                ran_yolo = True
            else:
                ran_yolo = False  # frame skipping: reuse the most recent boxes
            results = last_results
            t_infer_end = time.perf_counter()
            infer_ms = (t_infer_end - t_infer_start) * 1000.0

            # Estimate current frame E2E FPS for HUD display
            prev_fps = e2e_fps_ema if frame_idx > 0 else (1000.0 / max(0.1, infer_ms))
            annotated, n_h, n_nh = annotate_frame(
                frame,
                results[0],
                prev_fps,
                infer_ms,
                conf_thresh,
                detector_model=model,
                detector_device=device,
            )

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

            t_frame_end = time.perf_counter()
            e2e_ms = (t_frame_end - t_frame_start) * 1000.0
            inst_e2e_fps = 1000.0 / max(0.1, e2e_ms)
            e2e_fps_ema = inst_e2e_fps if frame_idx == 0 else (0.85 * e2e_fps_ema + 0.15 * inst_e2e_fps)

            recent_e2e_fps.append(inst_e2e_fps)
            sum_e2e_fps += inst_e2e_fps
            if ran_yolo:
                recent_infer_ms.append(infer_ms)
                sum_infer_ms += infer_ms

            total_helmet_detections += n_h
            total_no_helmet_detections += n_nh
            if n_nh > 0:
                frames_with_violation += 1

            frame_idx += 1
            if max_frames > 0 and frame_idx >= max_frames:
                break
    finally:
        # Always release camera & destroy windows so webcam light turns off cleanly
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
            cv2.waitKey(1)

    total_stream_sec = time.perf_counter() - t_stream_start
    mem_end_kb = tracemalloc.get_traced_memory()[0] / 1024.0
    tracemalloc.stop()

    # True wall-clock end-to-end FPS (avoids harmonic-vs-arithmetic mean inflation when detect_every_n > 1)
    avg_e2e_fps = round(frame_idx / max(1e-6, total_stream_sec), 2) if detect_every_n > 1 else round(sum_e2e_fps / max(1, frame_idx), 2)
    median_e2e_fps = round(float(np.median(recent_e2e_fps)), 2) if recent_e2e_fps else 0.0
    avg_infer_ms = round(sum_infer_ms / max(1, yolo_calls), 2)
    model_only_fps = round(1000.0 / max(0.1, avg_infer_ms), 2) if avg_infer_ms > 0 else 0.0

    summary = {
        "source": str(source),
        "input_type": "webcam" if is_webcam else "video_file",
        "hardware": hw_desc,
        "device": device,
        "model": Path(model_path).name,
        "requested_resolution": f"{cam_width}x{cam_height}" if is_webcam else "native",
        "actual_resolution": f"{actual_w}x{actual_h}",
        "imgsz": imgsz,
        "detect_every_n_frames": detect_every_n,
        "yolo_calls": yolo_calls,
        "conf_threshold": conf_thresh,
        "frames_processed": frame_idx,
        "headline_end_to_end_fps": avg_e2e_fps,
        "median_end_to_end_fps": median_e2e_fps,
        "model_only_inference_fps": model_only_fps,
        "average_inference_ms": avg_infer_ms,
        "total_helmet_detections": total_helmet_detections,
        "total_no_helmet_detections": total_no_helmet_detections,
        "frames_with_violation": frames_with_violation,
        "memory_delta_kb": round(mem_end_kb - mem_start_kb, 2),
        "clean_exit_camera_released": True,
        "saved_video": str(save_video) if save_video else None,
    }

    if save_summary is not None:
        save_summary.parent.mkdir(parents=True, exist_ok=True)
        save_summary.write_text(json.dumps(summary, indent=2))

    return summary


def main():
    parser = argparse.ArgumentParser(description="SiteSentinel Real-Time Webcam & Video Detector")
    parser.add_argument("--source", type=str, default="0", help="Webcam index ('0') or path to video file")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to YOLOv8 weights (.pt, or .onnx for ONNX Runtime)")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold (e.g. 0.3, 0.5, 0.7)")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size (640 / 480 / 416 / 320)")
    parser.add_argument("--skip", type=int, default=1, help="Run detection on every Nth frame (1 = every frame)")
    parser.add_argument("--device", type=str, default=None, help="Force device ('mps', 'cpu', '0')")
    parser.add_argument("--cam-width", type=int, default=1280, help="Requested webcam width")
    parser.add_argument("--cam-height", type=int, default=720, help="Requested webcam height")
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
        device_override=args.device,
        cam_width=args.cam_width,
        cam_height=args.cam_height,
        show=args.show,
        save_video=args.save_video,
        max_frames=args.max_frames,
        save_summary=args.save_summary,
        detect_every_n=args.skip,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
