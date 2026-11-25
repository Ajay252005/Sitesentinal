#!/usr/bin/env python3
"""
Checkpoint 8 — Speed optimisation benchmark (before / after FPS for every change).

Three optimisations are measured one at a time against the same baseline
(PyTorch .pt, imgsz=640, detection on every frame), and then combined:

  1. Smaller input size        imgsz 640 -> 480 -> 416 -> 320
  2. Frame skipping            run YOLO on every 2nd / 3rd frame, reuse the last boxes in between
  3. ONNX export               models/best.onnx through ONNX Runtime (CPUExecutionProvider)

The FPS is END-TO-END for the real SiteSentinel pipeline:
  read frame -> YOLO (or reuse) -> same-head dedup -> violation state machine -> HUD drawing -> MP4 write

Hardware profiles (each run in its own subprocess so thread settings never leak between profiles):
  cpu_2t   Apple M4 CPU limited to 2 threads  (closest local stand-in for the free 2-vCPU Hugging Face Space)
  cpu_all  Apple M4 CPU, default thread pool
  mps      Apple M4 GPU (PyTorch only; reference point for Checkpoint 5)

Accuracy cost of each change is measured separately:
  accuracy   held-out TEST split mAP for every imgsz / backend
  violation  5-video labelled violation suite (Checkpoint 6) for every imgsz / skip combination

Usage:
  python3 scripts/benchmark_optimizations.py all            # everything -> data/checkpoint8_optimization.json
  python3 scripts/benchmark_optimizations.py speed --profile cpu_2t
  python3 scripts/benchmark_optimizations.py accuracy
  python3 scripts/benchmark_optimizations.py violation
"""

import argparse
import json
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PT = ROOT / "models" / "best.pt"
ONNX_DYN = ROOT / "models" / "best.onnx"
ONNX_STATIC = ROOT / "models" / "best_640_static.onnx"
DATA_YAML = ROOT / "data" / "data.yaml"
OUT_JSON = ROOT / "data" / "checkpoint8_optimization.json"
CONF = 0.35

SPEED_VIDEOS = [
    ROOT / "assets" / "sample_construction_video.mp4",      # 640x640, 30 FPS, 120 frames
    ROOT / "assets" / "sample_field_inspection_video.mp4",  # 800x600, 24 FPS, 90 frames
]

# (label, weights, imgsz, skip)
SPEED_CONFIGS = [
    ("A. Baseline (PyTorch, 640, every frame)", "pt", 640, 1),
    ("B1. imgsz 480", "pt", 480, 1),
    ("B2. imgsz 416", "pt", 416, 1),
    ("B3. imgsz 320", "pt", 320, 1),
    ("C1. Detect every 2nd frame", "pt", 640, 2),
    ("C2. Detect every 3rd frame", "pt", 640, 3),
    ("D1. ONNX Runtime (dynamic), 640", "onnx", 640, 1),
    ("D2. ONNX Runtime (static), 640", "onnx_static", 640, 1),
    ("E1. ONNX + 480 + every 2nd frame", "onnx", 480, 2),
    ("E2. ONNX + 416 + every 2nd frame", "onnx", 416, 2),
    ("E3. ONNX + 416 + every 3rd frame", "onnx", 416, 3),
]

VIOLATION_SUITE = [
    ("Video 1", "video1_all_helmets.mp4", 0),
    ("Video 2", "video2_single_long_violation.mp4", 1),
    ("Video 3", "video3_takeoff_and_puton.mp4", 2),
    ("Video 4", "video4_multi_person_mixed.mp4", 2),
    ("Video 5", "video5_quick_walkpast.mp4", 0),
]


def weights_path(kind: str) -> Path:
    return {"pt": PT, "onnx": ONNX_DYN, "onnx_static": ONNX_STATIC}[kind]


def limit_threads(n: int):
    """Limit both PyTorch and ONNX Runtime (via Ultralytics) to n intra-op threads."""
    import torch
    import ultralytics.nn.backends.onnx as ort_backend

    torch.set_num_threads(n)
    ort_backend.cpu_threads = lambda _n: n


# ------------------------------------------------------------------------------------------------
# 1. SPEED
# ------------------------------------------------------------------------------------------------
def run_pipeline(model, device: str, imgsz: int, skip: int) -> dict:
    from violation_logic import ViolationConfig, ViolationEngine, extract_and_clean_detections
    from violation_monitor import render_violation_hud

    tmp = Path(tempfile.mkdtemp(prefix="ss_bench_"))
    frames = 0
    infer_ms = []
    t_start = time.perf_counter()
    for vid in SPEED_VIDEOS:
        cap = cv2.VideoCapture(str(vid))
        w, h = int(cap.get(3)), int(cap.get(4))
        fps = cap.get(5) or 25.0
        writer = cv2.VideoWriter(str(tmp / f"{vid.stem}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        cfg = ViolationConfig(conf_threshold=CONF, log_csv_path=tmp / "log.csv", evidence_dir=tmp / "ev")
        engine = ViolationEngine(config=cfg, source_name=vid.name)
        last = ([], [], 0)
        idx = 0
        fps_ema = 0.0
        while True:
            t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if (idx - 1) % skip == 0:
                ti = time.perf_counter()
                res = model.predict(source=frame, imgsz=imgsz, conf=CONF, device=device, verbose=False)[0]
                last = extract_and_clean_detections(res, CONF, cfg.same_head_iou_thresh)
                infer_ms.append((time.perf_counter() - ti) * 1000.0)
            helmets, no_helmets, conflicts = last
            max_c = max((d["conf"] for d in no_helmets), default=0.0)
            trig = engine.step(idx, idx / fps, len(helmets), len(no_helmets), max_c, conflicts)
            out = render_violation_hud(frame, helmets, no_helmets, engine, fps_ema, idx, trig)
            if trig:
                engine.log_violation(out, idx, idx / fps, len(helmets), len(no_helmets), max_c)
            writer.write(out)
            inst = 1.0 / max(1e-6, time.perf_counter() - t0)
            fps_ema = inst if idx == 1 else 0.85 * fps_ema + 0.15 * inst
            frames += 1
        cap.release()
        writer.release()
    total = time.perf_counter() - t_start
    shutil.rmtree(tmp, ignore_errors=True)
    mean_ms = statistics.mean(infer_ms)
    return {
        "frames": frames,
        "yolo_calls": len(infer_ms),
        "total_sec": round(total, 3),
        "e2e_fps": round(frames / total, 2),
        "mean_infer_ms": round(mean_ms, 2),
        "model_only_fps": round(1000.0 / mean_ms, 2),
    }


def speed(profile: str, repeats: int = 2) -> dict:
    from ultralytics import YOLO

    if profile == "cpu_2t":
        limit_threads(2)
        device = "cpu"
    elif profile == "cpu_all":
        device = "cpu"
    elif profile == "mps":
        device = "mps"
    else:
        raise ValueError(profile)

    import torch

    rows = []
    for label, kind, imgsz, skip in SPEED_CONFIGS:
        if profile == "mps" and kind != "pt":
            continue  # ONNX Runtime has no MPS provider; the GPU profile is a PyTorch reference only
        model = YOLO(str(weights_path(kind)), task="detect")
        warm = cv2.VideoCapture(str(SPEED_VIDEOS[0])).read()[1]
        for _ in range(3):
            model.predict(source=warm, imgsz=imgsz, conf=CONF, device=device, verbose=False)
        runs = [run_pipeline(model, device, imgsz, skip) for _ in range(repeats)]
        row = {
            "config": label,
            "weights": weights_path(kind).name,
            "backend": "PyTorch" if kind == "pt" else "ONNX Runtime",
            "imgsz": imgsz,
            "detect_every_n_frames": skip,
            "e2e_fps": round(statistics.mean(r["e2e_fps"] for r in runs), 2),
            "model_only_fps": round(statistics.mean(r["model_only_fps"] for r in runs), 2),
            "mean_infer_ms": round(statistics.mean(r["mean_infer_ms"] for r in runs), 2),
            "runs": runs,
        }
        rows.append(row)
        print(f"[{profile}] {label:42s} E2E {row['e2e_fps']:6.2f} FPS | model {row['model_only_fps']:6.2f} FPS "
              f"({row['mean_infer_ms']:.1f} ms)", flush=True)
        del model
    base = rows[0]["e2e_fps"]
    for r in rows:
        r["speedup_vs_baseline"] = round(r["e2e_fps"] / base, 2)
    return {
        "profile": profile,
        "device": device,
        "torch_threads": torch.get_num_threads(),
        "frames_per_run": rows[0]["runs"][0]["frames"],
        "repeats": repeats,
        "rows": rows,
    }


# ------------------------------------------------------------------------------------------------
# 2. ACCURACY (held-out test split)
# ------------------------------------------------------------------------------------------------
def accuracy() -> list[dict]:
    import os
    import torch
    from ultralytics import YOLO

    gpu = "mps" if torch.backends.mps.is_available() else "cpu"
    combos = [("pt", s, gpu) for s in (640, 480, 416, 320)] + [("onnx", 640, "cpu"), ("onnx", 480, "cpu"), ("onnx", 416, "cpu")]
    out = []
    prev_cwd = Path.cwd()
    try:
        os.chdir(ROOT / "data")
        for kind, imgsz, dev in combos:
            model = YOLO(str(weights_path(kind)), task="detect")
            m = model.val(data=str(DATA_YAML), split="test", imgsz=imgsz, batch=16,
                          device=dev, plots=False, verbose=False, workers=0)
            ap50 = [float(x) for x in m.box.ap50]
            row = {
                "backend": "PyTorch" if kind == "pt" else "ONNX Runtime",
                "imgsz": imgsz,
                "device": dev,
                "precision": round(float(m.box.mp) * 100, 2),
                "recall": round(float(m.box.mr) * 100, 2),
                "map50": round(float(m.box.map50) * 100, 2),
                "map50_95": round(float(m.box.map) * 100, 2),
                "helmet_ap50": round(ap50[0] * 100, 2),
                "no_helmet_ap50": round(ap50[1] * 100, 2),
            }
            out.append(row)
            print(f"[accuracy] {row}", flush=True)
    finally:
        os.chdir(prev_cwd)
    return out


# ------------------------------------------------------------------------------------------------
# 3. VIOLATION SUITE (does skipping / smaller input break the Checkpoint 6 alert logic?)
# ------------------------------------------------------------------------------------------------
def violation() -> list[dict]:
    import torch
    from ultralytics import YOLO
    from violation_logic import ViolationConfig, ViolationEngine, extract_and_clean_detections

    gpu = "mps" if torch.backends.mps.is_available() else "cpu"
    det_sets = [
        ("pt", 640, gpu),
        ("pt", 480, gpu),
        ("pt", 416, gpu),
        ("pt", 320, gpu),
        ("onnx", 640, "cpu"),
        ("onnx", 480, "cpu"),
        ("onnx", 416, "cpu"),
    ]
    tmp = Path(tempfile.mkdtemp(prefix="ss_viol_"))
    results = []
    for kind, imgsz, dev in det_sets:
        model = YOLO(str(weights_path(kind)), task="detect")
        cache = {}
        for vid_id, fname, _ in VIOLATION_SUITE:
            cap = cv2.VideoCapture(str(ROOT / "assets" / "violation_test_set" / fname))
            per_frame = []
            prev_frame = None
            prev_dets = None
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if prev_frame is not None and float(np.mean(np.abs(frame.astype(np.int16) - prev_frame.astype(np.int16)))) < 3.0:
                    dets = prev_dets
                else:
                    res = model.predict(source=frame, imgsz=imgsz, conf=CONF, device=dev, verbose=False)[0]
                    dets = extract_and_clean_detections(res, CONF)
                    prev_frame = frame
                    prev_dets = dets
                per_frame.append(dets)
            cap.release()
            cache[vid_id] = per_frame
        for skip in (1, 2, 3):
            tp = fn = fp = 0
            per_video = {}
            for vid_id, fname, expected in VIOLATION_SUITE:
                cfg = ViolationConfig(conf_threshold=CONF, log_csv_path=tmp / "v.csv", evidence_dir=tmp / "ev")
                eng = ViolationEngine(config=cfg, source_name=fname)
                times = []
                last = ([], [], 0)
                for i, dets in enumerate(cache[vid_id], 1):
                    if (i - 1) % skip == 0:
                        last = dets  # skipped frames reuse the most recent detections
                    h, nh, c = last
                    if eng.step(i, i / 10.0, len(h), len(nh), max((d["conf"] for d in nh), default=0.0), c):
                        times.append(round(i / 10.0, 1))
                fired = len(times)
                t = min(expected, fired)
                tp += t
                fn += max(0, expected - fired)
                fp += max(0, fired - expected)
                per_video[vid_id] = {"expected": expected, "fired": fired, "alert_times_sec": times}
            row = {
                "backend": "PyTorch" if kind == "pt" else "ONNX Runtime",
                "imgsz": imgsz,
                "detect_every_n_frames": skip,
                "true_alerts": tp,
                "missed": fn,
                "false_alarms": fp,
                "violation_recall_pct": round(tp / 5 * 100, 1),
                "violation_precision_pct": round(tp / max(1, tp + fp) * 100, 1),
                "per_video": per_video,
            }
            results.append(row)
            print(f"[violation] {kind} {imgsz} skip={skip}: TP={tp} FN={fn} FP={fp} {per_video}", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["all", "speed", "accuracy", "violation"])
    ap.add_argument("--profile", default="cpu_2t", choices=["cpu_2t", "cpu_all", "mps"])
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--reuse-speed-from", type=Path, default=None, help="Directory with existing tmp*_{prof}.json files")
    args = ap.parse_args()

    if args.cmd == "speed":
        res = speed(args.profile, args.repeats)
    elif args.cmd == "accuracy":
        res = accuracy()
    elif args.cmd == "violation":
        res = violation()
    else:
        report = {
            "machine": f"{platform.machine()} / {platform.processor() or 'Apple M4'} / macOS {platform.mac_ver()[0]}",
            "speed_videos": [str(v.relative_to(ROOT)) for v in SPEED_VIDEOS],
            "conf_threshold": CONF,
            "speed": {},
        }
        for prof in ("cpu_2t", "cpu_all", "mps"):
            existing = sorted(args.reuse_speed_from.glob(f"tmp*_{prof}.json")) if args.reuse_speed_from else []
            if existing:
                report["speed"][prof] = json.loads(existing[-1].read_text())
            else:
                part = Path(tempfile.mkstemp(suffix=f"_{prof}.json")[1])
                subprocess.run([sys.executable, __file__, "speed", "--profile", prof, "--repeats", str(args.repeats),
                                "--json-out", str(part)], check=True, cwd=ROOT)
                report["speed"][prof] = json.loads(part.read_text())
        report["accuracy_test_split"] = accuracy()
        report["violation_suite"] = violation()
        OUT_JSON.write_text(json.dumps(report, indent=2))
        print(f"Saved {OUT_JSON}")
        return
    if args.json_out:
        args.json_out.write_text(json.dumps(res, indent=2))
    else:
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
