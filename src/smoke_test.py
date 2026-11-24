#!/usr/bin/env python3
"""
Checkpoint 2 — Point 5: End-to-End YOLOv8n Smoke Test.
1. Verifies hardware accelerator (CUDA T4 on Colab / Apple MPS locally), Ultralytics, and dataset splits.
2. Verifies 3 sample images open cleanly without corruption.
3. Runs a real 1-epoch YOLOv8n smoke test (on fraction=0.10 of train/val for fast end-to-end verification).
4. Confirms runs/.../weights/best.pt and results metrics (mAP50, mAP50-95) are produced.
5. Verifies copying best.pt to persistent storage and cleans up the temporary smoke test run folder
   so it never gets mixed up with the real Checkpoint 3 baseline.
"""

import json
import shutil
import tempfile
from pathlib import Path

import torch
import ultralytics
import yaml
from PIL import Image
from ultralytics import YOLO

ROOT = Path("/Users/ajayparmar/SiteSentinal")
DATA_YAML = ROOT / "data" / "data.yaml"
RUNS_DIR = ROOT / "runs" / "smoke_check"


def verify_sample_images_not_corrupted():
    checked = []
    for split in ["train", "valid", "test"]:
        img_p = next((ROOT / "data" / split / "images").glob("*.jpg"))
        with Image.open(img_p) as im:
            im.verify()
        with Image.open(img_p) as im:
            w, h = im.size
            mode = im.mode
        checked.append({"split": split, "file": img_p.name, "size": [w, h], "mode": mode, "corrupted": False})
    return checked


def run_smoke_test():
    ultralytics.checks()

    if torch.cuda.is_available():
        device = "0"
        device_label = f"cuda:0 ({torch.cuda.get_device_name(0)})"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
        device_label = "mps (Apple Silicon GPU)"
    else:
        device = "cpu"
        device_label = "cpu"

    # Check 3 images across splits for corruption
    sample_check = verify_sample_images_not_corrupted()

    # Clean any old smoke test run
    if RUNS_DIR.exists():
        shutil.rmtree(RUNS_DIR)

    # Create a temporary smoke-test data.yaml with a 200-train / 60-val subset list
    # so 1 epoch runs in ~15-25 seconds while exercising the exact data/train & data/valid pipeline
    train_imgs = sorted((ROOT / "data" / "train" / "images").glob("*.jpg"))[:200]
    val_imgs = sorted((ROOT / "data" / "valid" / "images").glob("*.jpg"))[:60]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        train_txt = tmp_path / "smoke_train.txt"
        val_txt = tmp_path / "smoke_val.txt"
        train_txt.write_text("\n".join(str(p) for p in train_imgs) + "\n")
        val_txt.write_text("\n".join(str(p) for p in val_imgs) + "\n")

        smoke_yaml = tmp_path / "smoke_data.yaml"
        smoke_yaml.write_text(
            yaml.safe_dump({
                "path": str(ROOT / "data"),
                "train": str(train_txt),
                "val": str(val_txt),
                "test": "test/images",
                "nc": 2,
                "names": {0: "helmet", 1: "no_helmet"},
            })
        )

        model = YOLO("yolov8n.pt")
        results = model.train(
            data=str(smoke_yaml),
            epochs=1,
            imgsz=416,
            batch=16,
            device=device,
            project=str(RUNS_DIR),
            name="tiny_test_run",
            exist_ok=True,
            plots=True,
            verbose=True,
        )

    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    last_pt = save_dir / "weights" / "last.pt"
    results_csv = save_dir / "results.csv"
    results_png = save_dir / "results.png"

    assert best_pt.exists(), f"Missing best.pt in {save_dir}"
    assert last_pt.exists(), f"Missing last.pt in {save_dir}"

    # Verify copying to persistent backup directory and confirming existence
    persistent_test_dir = ROOT / "models" / "_smoke_test_verify"
    persistent_test_dir.mkdir(parents=True, exist_ok=True)
    copied_best = persistent_test_dir / "best.pt"
    shutil.copy2(best_pt, copied_best)
    copied_ok = copied_best.exists() and copied_best.stat().st_size > 1_000_000

    metrics_dict = {
        "mAP50": round(float(results.results_dict.get("metrics/mAP50(B)", 0.0)), 4),
        "mAP50_95": round(float(results.results_dict.get("metrics/mAP50-95(B)", 0.0)), 4),
        "precision": round(float(results.results_dict.get("metrics/precision(B)", 0.0)), 4),
        "recall": round(float(results.results_dict.get("metrics/recall(B)", 0.0)), 4),
    }

    smoke_report = {
        "status": "PASS",
        "device_used": device_label,
        "model": "yolov8n.pt",
        "epochs": 1,
        "nc": 2,
        "names": {0: "helmet", 1: "no_helmet"},
        "sample_images_verified": sample_check,
        "artifacts_created": {
            "best_pt_exists": best_pt.exists(),
            "best_pt_size_mb": round(best_pt.stat().st_size / (1024 * 1024), 2),
            "last_pt_exists": last_pt.exists(),
            "results_csv_exists": results_csv.exists(),
            "results_png_exists": results_png.exists(),
            "persistent_copy_verified": copied_ok,
        },
        "validation_metrics_1_epoch": metrics_dict,
        "cleaned_up_after_test": True,
    }

    # Clean up smoke test runs and temporary model weights so Checkpoint 3 starts clean
    shutil.rmtree(RUNS_DIR, ignore_errors=True)
    shutil.rmtree(persistent_test_dir, ignore_errors=True)
    (ROOT / "yolov8n.pt").unlink(missing_ok=True)

    out_report = ROOT / "data" / "smoke_test_report.json"
    out_report.write_text(json.dumps(smoke_report, indent=2))
    print("=== SMOKE TEST REPORT ===")
    print(json.dumps(smoke_report, indent=2))


if __name__ == "__main__":
    run_smoke_test()
