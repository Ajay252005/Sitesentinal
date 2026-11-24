#!/usr/bin/env python3
"""
SiteSentinel — YOLOv8 Training CLI (Checkpoint 3).
Supports all three Checkpoint 3 experiment modes:
  1. scratch   : yolov8n.yaml from scratch (pretrained=False, 10 epochs)
  2. baseline  : yolov8n.pt COCO pretrained baseline (pretrained=True, 10 epochs)
  3. final     : yolov8s.pt final model (pretrained=True, 60 epochs, cosine LR + tuned augmentation)

Usage:
  python3 src/train.py --mode baseline
  python3 src/train.py --mode scratch
  python3 src/train.py --mode final
"""

import argparse
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "data" / "data.yaml"
DEFAULT_RUNS = ROOT / "runs" / "detect"
MODELS_DIR = ROOT / "models"


def get_device() -> str:
    if torch.cuda.is_available():
        return "0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def run_training(mode: str, data_yaml: Path, project_dir: Path, epochs_override: int | None = None):
    device = get_device()

    if mode == "scratch":
        model = YOLO("yolov8n.yaml")
        run_name = "run1_scratch_yolov8n"
        kwargs = dict(
            data=str(data_yaml),
            epochs=epochs_override or 10,
            pretrained=False,
            imgsz=640,
            batch=32,
            optimizer="AdamW",
            lr0=0.002,
            warmup_epochs=1.0,
            device=device,
            project=str(project_dir),
            name=run_name,
            exist_ok=True,
            plots=True,
        )
    elif mode == "baseline":
        model = YOLO("yolov8n.pt")
        run_name = "run2_baseline_yolov8n"
        kwargs = dict(
            data=str(data_yaml),
            epochs=epochs_override or 10,
            pretrained=True,
            imgsz=640,
            batch=32,
            optimizer="AdamW",
            lr0=0.0015,
            warmup_epochs=1.0,
            device=device,
            project=str(project_dir),
            name=run_name,
            exist_ok=True,
            plots=True,
        )
    elif mode == "final":
        model = YOLO("yolov8s.pt")
        run_name = "run3_final_yolov8s"
        kwargs = dict(
            data=str(data_yaml),
            epochs=epochs_override or 60,
            pretrained=True,
            imgsz=640,
            batch=32,
            optimizer="AdamW",
            lr0=0.001,
            lrf=0.01,
            cos_lr=True,
            patience=15,
            close_mosaic=10,
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            degrees=5.0,
            translate=0.1,
            scale=0.5,
            fliplr=0.5,
            mosaic=1.0,
            mixup=0.1,
            device=device,
            project=str(project_dir),
            name=run_name,
            exist_ok=True,
            plots=True,
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    results = model.train(**kwargs)
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if mode == "final" and best_pt.exists():
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, MODELS_DIR / "best.pt")
        print(f"Copied final best.pt -> {MODELS_DIR / 'best.pt'}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SiteSentinel YOLOv8 Trainer")
    parser.add_argument("--mode", choices=["scratch", "baseline", "final"], required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--project", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    run_training(args.mode, args.data, args.project, args.epochs)
