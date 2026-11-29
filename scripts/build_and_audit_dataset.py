#!/usr/bin/env python3
"""
Builds and audits the 2-class ('helmet', 'no_helmet') YOLOv8 dataset splits
(`data/train`, `data/valid`, `data/test`) and checks for duplicate images across splits.
"""

import hashlib
import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "dataset_raw" / "data"
DATA_DIR = ROOT / "data"
DATASET_SYMLINK = ROOT / "dataset"
ASSETS_DIR = ROOT / "assets"
SAMPLES_DIR = ASSETS_DIR / "sample_inspections"


def collect_raw_records():
    records = []
    for s in ["train", "val", "test"]:
        img_dir = RAW_DIR / s / "images"
        lbl_dir = RAW_DIR / s / "labels"
        if not img_dir.exists():
            continue
        for img_p in sorted(img_dir.glob("*.jpg")):
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            if not lbl_p.exists():
                continue
            raw_lines = [ln.strip() for ln in lbl_p.read_text().splitlines() if ln.strip()]
            remapped_lines = []
            n_h = 0
            n_nh = 0
            for ln in raw_lines:
                parts = ln.split()
                if len(parts) != 5:
                    continue
                raw_cid = int(parts[0])
                xc, yc, w, h = [float(v) for v in parts[1:]]
                # Filter tiny edge-reflection artifacts (<1.2% width/height right on image border)
                if (w < 0.012 or h < 0.012) and (xc < 0.015 or xc > 0.985 or yc < 0.015 or yc > 0.985):
                    continue
                # Raw dataset has 1=helmet, 0=no_helmet (head). Remap to 0=helmet, 1=no_helmet.
                new_cid = 0 if raw_cid == 1 else 1
                if new_cid == 0:
                    n_h += 1
                else:
                    n_nh += 1
                remapped_lines.append(f"{new_cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

            if remapped_lines:
                base_id = img_p.name.split(".rf.")[0]
                records.append({
                    "img_path": img_p,
                    "base_id": base_id,
                    "lines": remapped_lines,
                    "n_helmet": n_h,
                    "n_no_helmet": n_nh,
                })
    return records


def build_clean_dataset():
    if RAW_DIR.exists():
        records = collect_raw_records()
        # Deduplicate by base_id just in case
        seen_bases = set()
        unique_records = []
        for r in records:
            if r["base_id"] not in seen_bases:
                seen_bases.add(r["base_id"])
                unique_records.append(r)

        random.seed(42)
        with_no_helmet = [r for r in unique_records if r["n_no_helmet"] > 0]
        only_helmet = [r for r in unique_records if r["n_no_helmet"] == 0]
        random.shuffle(with_no_helmet)
        random.shuffle(only_helmet)

        # Select 5,000 unique images (all 1,307 with no_helmet + 3,693 with helmet)
        # Stratified 70 / 20 / 10 split -> 3,500 train / 1,000 valid / 500 test
        target_total = 5000
        need_only_h = target_total - len(with_no_helmet)
        only_helmet = only_helmet[:need_only_h]

        n_nh_train = int(round(len(with_no_helmet) * 0.70))
        n_nh_val = int(round(len(with_no_helmet) * 0.20))

        train_recs = with_no_helmet[:n_nh_train] + only_helmet[: 3500 - n_nh_train]
        val_recs = (
            with_no_helmet[n_nh_train : n_nh_train + n_nh_val]
            + only_helmet[3500 - n_nh_train : 3500 - n_nh_train + (1000 - n_nh_val)]
        )
        test_recs = (
            with_no_helmet[n_nh_train + n_nh_val :]
            + only_helmet[3500 - n_nh_train + (1000 - n_nh_val) :]
        )

        random.shuffle(train_recs)
        random.shuffle(val_recs)
        random.shuffle(test_recs)

        # Clean existing data/ and dataset/ directories
        if DATASET_SYMLINK.is_symlink() or DATASET_SYMLINK.is_file():
            DATASET_SYMLINK.unlink()
        elif DATASET_SYMLINK.exists():
            shutil.rmtree(DATASET_SYMLINK)
        if DATA_DIR.exists():
            shutil.rmtree(DATA_DIR)

        splits_map = {"train": train_recs, "valid": val_recs, "test": test_recs}
        for split_name, split_records in splits_map.items():
            img_out = DATA_DIR / split_name / "images"
            lbl_out = DATA_DIR / split_name / "labels"
            img_out.mkdir(parents=True, exist_ok=True)
            lbl_out.mkdir(parents=True, exist_ok=True)
            for rec in split_records:
                dst_img = img_out / rec["img_path"].name
                dst_lbl = lbl_out / f"{rec['img_path'].stem}.txt"
                shutil.move(str(rec["img_path"]), str(dst_img))
                dst_lbl.write_text("\n".join(rec["lines"]) + "\n")

        shutil.rmtree(ROOT / "dataset_raw", ignore_errors=True)

    # Write clean data.yaml inside data/
    data_yaml_content = """# SiteSentinel — YOLOv8 Dataset Configuration
# Dataset: Hard Hat Workers (Roboflow Universe / Kaggle YOLOv8 Object Detection)
# Roboflow Universe: https://universe.roboflow.com/joseph-nelson/hard-hat-workers
# Kaggle Mirror: https://www.kaggle.com/datasets/mustafatayyipbayram/ppe-detection
# License: CC BY 4.0 / Public Domain

path: ../data
train: train/images
val: valid/images
test: test/images

nc: 2
names:
  0: helmet
  1: no_helmet
"""
    (DATA_DIR / "data.yaml").write_text(data_yaml_content)

    # Create symlink dataset -> data for backwards compatibility
    if not DATASET_SYMLINK.exists():
        os.symlink("data", str(DATASET_SYMLINK))


def audit_and_render():
    splits = ["train", "valid", "test"]
    split_stats = {}
    class_counts = {s: Counter() for s in splits}
    total_counts = Counter()
    base_names_by_split = {s: set() for s in splits}
    md5_by_split = {s: set() for s in splits}
    all_candidates = []
    box_areas = []
    crowd_counts = []
    brightness_vals = []
    sample_label_files = []

    for s in splits:
        img_dir = DATA_DIR / s / "images"
        lbl_dir = DATA_DIR / s / "labels"
        imgs = sorted(img_dir.glob("*.jpg"))
        lbls = sorted(lbl_dir.glob("*.txt"))

        img_stems = {p.stem for p in imgs}
        lbl_stems = {p.stem for p in lbls}
        missing_lbls = len(img_stems - lbl_stems)
        orphan_lbls = len(lbl_stems - img_stems)

        empty_files = 0
        invalid_lines = 0
        polygon_lines = 0
        out_of_range_coords = 0
        invalid_class_ids = 0
        total_boxes = 0

        for idx, img_p in enumerate(imgs):
            base_names_by_split[s].add(img_p.name.split(".rf.")[0])
            md5_by_split[s].add(hashlib.md5(img_p.read_bytes()).hexdigest())
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            lines = [ln.strip() for ln in lbl_p.read_text().splitlines() if ln.strip()]
            if len(sample_label_files) < 4 and len(lines) >= 2:
                sample_label_files.append((f"data/{s}/labels/{lbl_p.name}", lines[:4]))

            if not lines:
                empty_files += 1
                continue

            boxes = []
            present = set()
            for ln in lines:
                parts = ln.split()
                if len(parts) > 5:
                    polygon_lines += 1
                if len(parts) != 5:
                    invalid_lines += 1
                    continue
                cid = int(parts[0])
                xc, yc, w, h = [float(v) for v in parts[1:]]
                if cid not in (0, 1):
                    invalid_class_ids += 1
                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                    out_of_range_coords += 1
                class_counts[s][cid] += 1
                total_counts[cid] += 1
                total_boxes += 1
                present.add(cid)
                boxes.append((cid, xc, yc, w, h))
                box_areas.append(w * h)

            crowd_counts.append(len(boxes))
            if idx % 20 == 0:
                arr = np.asarray(Image.open(img_p).convert("L"), dtype=np.float32)
                brightness_vals.append(float(arr.mean()))

            all_candidates.append((s, img_p, boxes, present))

        split_stats[s] = {
            "images": len(imgs),
            "labels": len(lbls),
            "missing_labels": missing_lbls,
            "orphan_labels": orphan_lbls,
            "empty_background_files": empty_files,
            "total_boxes": total_boxes,
            "helmet_boxes": class_counts[s][0],
            "no_helmet_boxes": class_counts[s][1],
            "polygon_lines": polygon_lines,
            "invalid_lines": invalid_lines,
            "invalid_class_ids": invalid_class_ids,
            "out_of_range_coords": out_of_range_coords,
            "unique_base_names": len(base_names_by_split[s]),
        }

    # Check 8: Data leakage across splits (both filename base_id and MD5 image hash)
    leakage = {
        "base_name_overlap_train_valid": len(base_names_by_split["train"] & base_names_by_split["valid"]),
        "base_name_overlap_train_test": len(base_names_by_split["train"] & base_names_by_split["test"]),
        "base_name_overlap_valid_test": len(base_names_by_split["valid"] & base_names_by_split["test"]),
        "md5_overlap_train_valid": len(md5_by_split["train"] & md5_by_split["valid"]),
        "md5_overlap_train_test": len(md5_by_split["train"] & md5_by_split["test"]),
        "md5_overlap_valid_test": len(md5_by_split["valid"] & md5_by_split["test"]),
    }

    # Check 5: Render 20 random images with boxes drawn
    if SAMPLES_DIR.exists():
        shutil.rmtree(SAMPLES_DIR)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    (ASSETS_DIR / "check_cid.jpg").unlink(missing_ok=True)

    random.seed(77)
    both = [c for c in all_candidates if 0 in c[3] and 1 in c[3]]
    only_nh = [c for c in all_candidates if 1 in c[3] and 0 not in c[3]]
    only_h = [c for c in all_candidates if 0 in c[3] and 1 not in c[3]]

    selected_20 = (
        random.sample(both, 8)
        + random.sample(only_nh, 6)
        + random.sample(only_h, 6)
    )

    tiles = []
    for idx, (s, img_p, boxes, _) in enumerate(selected_20, 1):
        im = Image.open(img_p).convert("RGB")
        W, H = im.size
        dr = ImageDraw.Draw(im)
        for cid, xc, yc, bw, bh in boxes:
            x1 = int((xc - bw / 2) * W)
            y1 = int((yc - bh / 2) * H)
            x2 = int((xc + bw / 2) * W)
            y2 = int((yc + bh / 2) * H)
            color = (34, 197, 94) if cid == 0 else (239, 68, 68)
            tag = "helmet" if cid == 0 else "no_helmet"
            dr.rectangle([x1, y1, x2, y2], outline=color, width=3)
            tw = len(tag) * 6 + 6
            ty1 = max(0, y1 - 14)
            dr.rectangle([x1, ty1, x1 + tw, ty1 + 14], fill=color)
            dr.text((x1 + 3, ty1 + 1), tag, fill=(255, 255, 255))

        nh_cnt = sum(1 for b in boxes if b[0] == 1)
        h_cnt = sum(1 for b in boxes if b[0] == 0)
        banner = f"#{idx:02d} [{s}] helmet:{h_cnt} no_helmet:{nh_cnt}"
        dr.rectangle([0, 0, W, 20], fill=(15, 23, 42))
        dr.text((6, 4), banner, fill=(255, 255, 255))

        out_file = SAMPLES_DIR / f"sample_{idx:02d}_{s}.jpg"
        im.save(out_file, quality=92)
        tiles.append(im.resize((360, 360)))

    # Save 5x4 grid (20 samples) and 5x2 grid (first 10 samples)
    grid20 = Image.new("RGB", (360 * 5, 360 * 4), (15, 23, 42))
    for i, t in enumerate(tiles):
        r, c = divmod(i, 5)
        grid20.paste(t, (c * 360, r * 360))
    grid20.save(ASSETS_DIR / "sample_grid_20.jpg", quality=92)

    grid10 = Image.new("RGB", (360 * 5, 360 * 2), (15, 23, 42))
    for i, t in enumerate(tiles[:10]):
        r, c = divmod(i, 5)
        grid10.paste(t, (c * 360, r * 360))
    grid10.save(ASSETS_DIR / "sample_grid_10.jpg", quality=92)

    # Check 7: Variety metrics
    small_boxes = sum(1 for a in box_areas if a < 0.01)
    med_boxes = sum(1 for a in box_areas if 0.01 <= a < 0.05)
    large_boxes = sum(1 for a in box_areas if a >= 0.05)

    variety = {
        "distance_scale_distribution": {
            "far_small_boxes (<1% area)": small_boxes,
            "medium_distance_boxes (1%-5% area)": med_boxes,
            "close_up_large_boxes (>=5% area)": large_boxes,
        },
        "crowd_density": {
            "single_person_images (1 box)": sum(1 for c in crowd_counts if c == 1),
            "small_group_images (2-4 boxes)": sum(1 for c in crowd_counts if 2 <= c <= 4),
            "crowded_site_images (5+ boxes)": sum(1 for c in crowd_counts if c >= 5),
            "max_boxes_in_single_image": max(crowd_counts),
        },
        "lighting_brightness_sampled": {
            "dim_or_indoor (<95 mean luma)": sum(1 for b in brightness_vals if b < 95),
            "normal_daylight (95-150 mean luma)": sum(1 for b in brightness_vals if 95 <= b < 150),
            "bright_sunlight (>=150 mean luma)": sum(1 for b in brightness_vals if b >= 150),
        },
    }

    report = {
        "total_images": sum(split_stats[s]["images"] for s in splits),
        "total_boxes": sum(split_stats[s]["total_boxes"] for s in splits),
        "total_helmet_boxes": total_counts[0],
        "total_no_helmet_boxes": total_counts[1],
        "class_balance_ratio_helmet_to_no_helmet": round(total_counts[0] / max(1, total_counts[1]), 2),
        "split_stats": split_stats,
        "leakage_audit": leakage,
        "variety_audit": variety,
        "sample_label_files": sample_label_files,
    }

    (DATA_DIR / "dataset_stats.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    build_clean_dataset()
    audit_and_render()
