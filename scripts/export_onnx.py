#!/usr/bin/env python3
"""
Checkpoint 8 — Export the final YOLOv8s weights (models/best.pt) to ONNX.

Produces:
  models/best.onnx            dynamic input shape (works with any --imgsz: 640 / 480 / 416 / 320)
  models/best_640_static.onnx fixed 640x640 input (used only to compare static vs dynamic speed)

Usage:
  python3 scripts/export_onnx.py            # export both
  python3 scripts/export_onnx.py --dynamic-only
"""

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
PT_PATH = ROOT / "models" / "best.pt"


def export(dynamic: bool, imgsz: int, dst: Path) -> Path:
    model = YOLO(str(PT_PATH))
    out = model.export(format="onnx", imgsz=imgsz, dynamic=dynamic, simplify=True, opset=17, device="cpu")
    out = Path(out)
    if out.resolve() != dst.resolve():
        shutil.move(str(out), str(dst))
    print(f"[export] {dst.relative_to(ROOT)}  dynamic={dynamic}  imgsz={imgsz}  size={dst.stat().st_size / 1e6:.2f} MB")
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dynamic-only", action="store_true")
    args = ap.parse_args()
    # Static first: Ultralytics always writes to models/best.onnx, so the dynamic export must come last.
    if not args.dynamic_only:
        export(False, 640, ROOT / "models" / "best_640_static.onnx")
    export(True, 640, ROOT / "models" / "best.onnx")


if __name__ == "__main__":
    main()
