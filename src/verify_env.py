#!/usr/bin/env python3
"""
Environment, hardware accelerator, and dataset configuration checker (`src/verify_env.py`).
Runs both inside Google Colab (CUDA T4 GPU) and locally (CUDA / Apple MPS / CPU).
"""

import json
import sys
from pathlib import Path

import torch
import yaml


def check_environment(data_yaml_path: str = "data/data.yaml") -> dict:
    import roboflow
    import ultralytics

    # 1. Hardware acceleration check (Colab T4 CUDA, Apple Silicon MPS, or CPU)
    cuda_available = torch.cuda.is_available()
    mps_available = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

    if cuda_available:
        device = "cuda:0"
        device_name = torch.cuda.get_device_name(0)
    elif mps_available:
        device = "mps"
        device_name = "Apple Silicon Metal (MPS)"
    else:
        device = "cpu"
        device_name = "CPU"

    # 2. Dataset & data.yaml visibility check
    yaml_file = Path(data_yaml_path).resolve()
    if not yaml_file.exists():
        raise FileNotFoundError(f"data.yaml not found at {yaml_file}")

    cfg = yaml.safe_load(yaml_file.read_text())
    raw_path = Path(cfg.get("path", "."))
    base_dir = raw_path if raw_path.is_absolute() else (yaml_file.parent / raw_path).resolve()
    if not base_dir.exists():
        base_dir = yaml_file.parent

    splits = {}
    for key in ["train", "val", "test"]:
        rel = cfg.get(key)
        img_dir = (base_dir / rel).resolve()
        lbl_dir = img_dir.parent / "labels"
        imgs = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")) if img_dir.exists() else []
        lbls = list(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []
        splits[key] = {
            "images_dir": str(img_dir),
            "exists": img_dir.exists() and lbl_dir.exists(),
            "image_count": len(imgs),
            "label_count": len(lbls),
        }

    status = {
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "ultralytics_version": ultralytics.__version__,
        "roboflow_version": getattr(roboflow, "__version__", "installed"),
        "cuda_available": cuda_available,
        "mps_available": mps_available,
        "selected_device": device,
        "device_name": device_name,
        "data_yaml": str(yaml_file),
        "nc": cfg.get("nc"),
        "names": cfg.get("names"),
        "splits": splits,
        "dataset_ready": all(s["exists"] and s["image_count"] > 0 and s["image_count"] == s["label_count"] for s in splits.values()),
    }
    return status


if __name__ == "__main__":
    report = check_environment()
    print(json.dumps(report, indent=2))
    if not report["dataset_ready"]:
        sys.exit(1)
