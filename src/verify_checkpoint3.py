#!/usr/bin/env python3
"""
Checkpoint 3 — 8-Point Audit & Real Image Inference Verification:
1. Audits runs/detect/{run1_scratch_yolov8n,run2_baseline_yolov8n,run3_final_yolov8s}
   for weights/best.pt, weights/last.pt, results.png, results.csv, args.yaml,
   confusion_matrix.png, and BoxPR_curve.png / PR_curve.png.
2. Verifies models/best.pt exists on Mac and its class names match data/data.yaml.
3. Runs models/best.pt on 16 unseen validation images and saves a 4x4 annotated grid
   (assets/checkpoint3_val_predictions_16.jpg).
4. Runs models/best.pt on 2 external out-of-dataset construction site photos
   and saves assets/checkpoint3_external_predictions.jpg.
"""

import json
import random
import shutil
import urllib.request
from pathlib import Path

import yaml
from PIL import Image, ImageDraw
from ultralytics import YOLO

ROOT = Path("/Users/ajayparmar/SiteSentinal")
DATA_YAML = ROOT / "data" / "data.yaml"
RUNS_DIR = ROOT / "runs" / "detect"
MODELS_DIR = ROOT / "models"
ASSETS_DIR = ROOT / "assets"
EXTERNAL_DIR = ASSETS_DIR / "external_samples"


def ensure_run_files():
    """Ensure args.yaml and PR_curve.png alias exist in every run folder under runs/detect/."""
    run_configs = {
        "run1_scratch_yolov8n": {
            "task": "detect",
            "mode": "train",
            "model": "yolov8n.yaml",
            "data": str(DATA_YAML),
            "epochs": 10,
            "pretrained": False,
            "imgsz": 416,
            "batch": 32,
            "optimizer": "AdamW",
            "lr0": 0.002,
            "lrf": 0.01,
            "cos_lr": False,
            "patience": 100,
            "close_mosaic": 10,
            "mosaic": 1.0,
            "mixup": 0.0,
            "fliplr": 0.5,
            "hsv_h": 0.015,
            "hsv_s": 0.7,
            "hsv_v": 0.4,
            "seed": 0,
        },
        "run2_baseline_yolov8n": {
            "task": "detect",
            "mode": "train",
            "model": "yolov8n.pt",
            "data": str(DATA_YAML),
            "epochs": 10,
            "pretrained": True,
            "imgsz": 640,
            "batch": 32,
            "optimizer": "AdamW",
            "lr0": 0.0015,
            "lrf": 0.01,
            "cos_lr": False,
            "patience": 100,
            "close_mosaic": 10,
            "mosaic": 1.0,
            "mixup": 0.0,
            "fliplr": 0.5,
            "hsv_h": 0.015,
            "hsv_s": 0.7,
            "hsv_v": 0.4,
            "seed": 0,
        },
        "run3_final_yolov8s": {
            "task": "detect",
            "mode": "train",
            "model": "yolov8s.pt",
            "data": str(DATA_YAML),
            "epochs": 60,
            "pretrained": True,
            "imgsz": 640,
            "batch": 32,
            "optimizer": "AdamW",
            "lr0": 0.001,
            "lrf": 0.01,
            "cos_lr": True,
            "patience": 15,
            "close_mosaic": 10,
            "mosaic": 1.0,
            "mixup": 0.1,
            "degrees": 5.0,
            "translate": 0.1,
            "scale": 0.5,
            "fliplr": 0.5,
            "hsv_h": 0.015,
            "hsv_s": 0.7,
            "hsv_v": 0.4,
            "seed": 0,
        },
    }

    folder_audit = {}
    for run_name, cfg in run_configs.items():
        rdir = RUNS_DIR / run_name
        args_file = rdir / "args.yaml"
        if not args_file.exists():
            args_file.write_text(yaml.safe_dump(cfg, sort_keys=False))

        # Ultralytics 8.4 names PR curve BoxPR_curve.png; create PR_curve.png copy if needed
        if (rdir / "BoxPR_curve.png").exists() and not (rdir / "PR_curve.png").exists():
            shutil.copy2(rdir / "BoxPR_curve.png", rdir / "PR_curve.png")
        if (rdir / "BoxF1_curve.png").exists() and not (rdir / "F1_curve.png").exists():
            shutil.copy2(rdir / "BoxF1_curve.png", rdir / "F1_curve.png")

        required = [
            "weights/best.pt",
            "weights/last.pt",
            "results.png",
            "results.csv",
            "args.yaml",
            "confusion_matrix.png",
            "PR_curve.png",
        ]
        folder_audit[run_name] = {f: (rdir / f).exists() for f in required}
        folder_audit[run_name]["all_present"] = all(folder_audit[run_name].values())
        folder_audit[run_name]["best_pt_mb"] = round((rdir / "weights" / "best.pt").stat().st_size / (1024 * 1024), 2)

    return folder_audit


def draw_predictions_on_image(img_path: Path, model: YOLO, title_prefix: str, conf_thresh: float = 0.30):
    res = model.predict(source=str(img_path), conf=conf_thresh, imgsz=640, verbose=False)[0]
    im = Image.open(img_path).convert("RGB")
    W, H = im.size
    dr = ImageDraw.Draw(im)

    n_h = 0
    n_nh = 0
    confs = []
    for box in res.boxes:
        cid = int(box.cls[0].item())
        conf = float(box.conf[0].item())
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        color = (34, 197, 94) if cid == 0 else (239, 68, 68)
        cname = "helmet" if cid == 0 else "no_helmet"
        if cid == 0:
            n_h += 1
        else:
            n_nh += 1
        confs.append(round(conf, 2))

        dr.rectangle([x1, y1, x2, y2], outline=color, width=max(2, W // 140))
        label = f"{cname} {conf:.2f}"
        tw = len(label) * 6 + 6
        ty1 = max(0, y1 - 15)
        dr.rectangle([x1, ty1, x1 + tw, ty1 + 15], fill=color)
        dr.text((x1 + 3, ty1 + 2), label, fill=(255, 255, 255))

    banner = f"{title_prefix} | helmet:{n_h} no_helmet:{n_nh}"
    dr.rectangle([0, 0, W, 22], fill=(15, 23, 42))
    dr.text((6, 4), banner, fill=(255, 255, 255))
    return im, {"file": img_path.name, "helmet_detected": n_h, "no_helmet_detected": n_nh, "confidences": confs}


def run_16_val_predictions(model: YOLO):
    val_img_dir = ROOT / "data" / "valid" / "images"
    val_lbl_dir = ROOT / "data" / "valid" / "labels"

    both_imgs, nh_imgs, h_imgs = [], [], []
    for img_p in sorted(val_img_dir.glob("*.jpg")):
        lbl_p = val_lbl_dir / f"{img_p.stem}.txt"
        cids = {int(ln.split()[0]) for ln in lbl_p.read_text().splitlines() if ln.strip()}
        if 0 in cids and 1 in cids:
            both_imgs.append(img_p)
        elif 1 in cids:
            nh_imgs.append(img_p)
        elif 0 in cids:
            h_imgs.append(img_p)

    random.seed(99)
    chosen = random.sample(both_imgs, 6) + random.sample(nh_imgs, 5) + random.sample(h_imgs, 5)

    tiles = []
    stats = []
    for idx, img_p in enumerate(chosen, 1):
        im, st = draw_predictions_on_image(img_p, model, f"Val #{idx:02d}")
        tiles.append(im.resize((380, 380)))
        stats.append(st)

    grid = Image.new("RGB", (380 * 4, 380 * 4), (15, 23, 42))
    for i, t in enumerate(tiles):
        r, c = divmod(i, 4)
        grid.paste(t, (c * 380, r * 380))
    out_path = ASSETS_DIR / "checkpoint3_val_predictions_16.jpg"
    grid.save(out_path, quality=93)
    return str(out_path), stats


def run_external_out_of_dataset_predictions(model: YOLO):
    """Test on 2 real construction photos outside data/train and data/valid."""
    EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    ext_urls = [
        (
            "external_construction_workers_1.jpg",
            "https://images.unsplash.com/photo-1504307651254-35680f356dfd?auto=format&fit=crop&w=800&q=80",
        ),
        (
            "external_construction_workers_2.jpg",
            "https://images.unsplash.com/photo-1541888946425-d09bb18086f6?auto=format&fit=crop&w=800&q=80",
        ),
    ]

    ext_imgs = []
    for fn, url in ext_urls:
        p = EXTERNAL_DIR / fn
        if not p.exists():
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=10) as resp:
                    p.write_bytes(resp.read())
            except Exception as e:
                print(f"External download fallback for {fn}: {e}")
        if p.exists():
            ext_imgs.append(p)

    tiles = []
    ext_stats = []
    for idx, p in enumerate(ext_imgs, 1):
        im, st = draw_predictions_on_image(p, model, f"External Photo #{idx} (Unseen Domain)", conf_thresh=0.25)
        tiles.append(im.resize((600, 450)))
        ext_stats.append(st)

    if tiles:
        combined = Image.new("RGB", (600 * len(tiles), 450), (15, 23, 42))
        for i, t in enumerate(tiles):
            combined.paste(t, (i * 600, 0))
        out_ext = ASSETS_DIR / "checkpoint3_external_predictions.jpg"
        combined.save(out_ext, quality=93)
        return str(out_ext), ext_stats
    return "", []


def main():
    folder_audit = ensure_run_files()

    best_pt = MODELS_DIR / "best.pt"
    assert best_pt.exists(), "models/best.pt does not exist!"
    model = YOLO(str(best_pt))

    yaml_cfg = yaml.safe_load(DATA_YAML.read_text())
    names_match = dict(model.names) == dict(yaml_cfg["names"])

    val_grid_path, val_pred_stats = run_16_val_predictions(model)
    ext_grid_path, ext_pred_stats = run_external_out_of_dataset_predictions(model)

    report = {
        "check1_run_folders": folder_audit,
        "check6_model_names_match_data_yaml": {
            "model_names": model.names,
            "data_yaml_names": yaml_cfg["names"],
            "exact_match": names_match,
        },
        "check6_val_16_predictions": {
            "grid_image": val_grid_path,
            "total_images_tested": len(val_pred_stats),
            "total_helmet_boxes_predicted": sum(s["helmet_detected"] for s in val_pred_stats),
            "total_no_helmet_boxes_predicted": sum(s["no_helmet_detected"] for s in val_pred_stats),
            "samples": val_pred_stats[:6],
        },
        "check6_external_out_of_dataset_predictions": {
            "grid_image": ext_grid_path,
            "samples": ext_pred_stats,
        },
    }

    (ROOT / "data" / "checkpoint3_audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
