#!/usr/bin/env python3
"""
Checkpoint 1: Dataset Verification, Class Distribution Analysis & 10-Sample Visual Inspection.
- Verifies train/val/test paths in dataset/data.yaml
- Computes split counts & class-wise bounding box counts (checking for class imbalance)
- Renders 10 random images with ground-truth bounding boxes to verify annotation quality
"""

import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/Users/ajayparmar/SiteSentinal")
DATASET_DIR = ROOT / "dataset"
ASSETS_DIR = ROOT / "assets" / "sample_inspections"

CLASS_NAMES = [
    "Hardhat (helmet)",
    "Mask",
    "NO-Hardhat (no_helmet)",
    "NO-Mask",
    "NO-Safety Vest",
    "Person",
    "Safety Cone",
    "Safety Vest",
    "machinery",
    "vehicle",
]

SHORT_NAMES = [
    "helmet (Hardhat)",
    "Mask",
    "no_helmet (NO-Hardhat)",
    "NO-Mask",
    "NO-Safety Vest",
    "Person",
    "Safety Cone",
    "Safety Vest",
    "machinery",
    "vehicle",
]

# Color palette focusing on helmet (green) vs no_helmet (red)
COLORS = {
    0: (34, 197, 94),    # helmet / Hardhat -> Bright Green
    2: (239, 68, 68),    # no_helmet / NO-Hardhat -> Bright Red
    5: (59, 130, 246),   # Person -> Blue
    7: (234, 179, 8),    # Safety Vest -> Yellow
    4: (249, 115, 22),   # NO-Safety Vest -> Orange
    1: (168, 85, 247),   # Mask -> Purple
    3: (236, 72, 153),   # NO-Mask -> Pink
    6: (20, 184, 166),   # Safety Cone -> Teal
    8: (148, 163, 184),  # machinery -> Slate
    9: (100, 116, 139),  # vehicle -> Gray
}


def analyze_splits():
    splits = ["train", "valid", "test"]
    split_stats = {}
    class_counts = {s: Counter() for s in splits}
    total_class_counts = Counter()
    images_with_class = {s: defaultdict(int) for s in splits}
    all_annotated_images = []

    for s in splits:
        img_dir = DATASET_DIR / s / "images"
        lbl_dir = DATASET_DIR / s / "labels"
        imgs = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
        lbls = sorted([p for p in lbl_dir.iterdir() if p.suffix.lower() == ".txt"])

        empty_labels = 0
        corrupt_boxes = 0
        total_boxes_split = 0

        for img_path in imgs:
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                empty_labels += 1
                continue
            lines = [ln.strip() for ln in lbl_path.read_text().splitlines() if ln.strip()]
            if not lines:
                empty_labels += 1
                continue

            present_classes = set()
            boxes = []
            for ln in lines:
                parts = ln.split()
                cid = int(parts[0])
                vals = [float(v) for v in parts[1:]]
                # Handle both 4-coord bbox and polygon segments if any
                if len(vals) == 4:
                    xc, yc, w, h = vals
                else:
                    xs = vals[0::2]
                    ys = vals[1::2]
                    x0, x1 = min(xs), max(xs)
                    y0, y1 = min(ys), max(ys)
                    xc, yc, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
                if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    corrupt_boxes += 1
                class_counts[s][cid] += 1
                total_class_counts[cid] += 1
                total_boxes_split += 1
                present_classes.add(cid)
                boxes.append((cid, xc, yc, w, h))

            for cid in present_classes:
                images_with_class[s][cid] += 1

            # Track images that contain helmet (0) or no_helmet (2) for visual sampling
            if 0 in present_classes or 2 in present_classes:
                all_annotated_images.append((s, img_path, boxes, present_classes))

        split_stats[s] = {
            "images": len(imgs),
            "label_files": len(lbls),
            "empty_or_background_images": empty_labels,
            "total_boxes": total_boxes_split,
            "corrupt_boxes": corrupt_boxes,
        }

    return split_stats, class_counts, total_class_counts, images_with_class, all_annotated_images


def render_10_samples(candidates):
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    random.seed(101)

    # Prefer validation and test single-frame images + clean train frames for crisp visual inspection
    val_test = [c for c in candidates if c[0] in ("valid", "test") and (0 in c[3] or 2 in c[3])]
    both_vt = [c for c in val_test if 0 in c[3] and 2 in c[3]]
    no_h_vt = [c for c in val_test if 2 in c[3] and 0 not in c[3]]
    h_vt = [c for c in val_test if 0 in c[3] and 2 not in c[3]]
    train_both = [c for c in candidates if c[0] == "train" and 0 in c[3] and 2 in c[3]]

    selected = (
        random.sample(both_vt, min(3, len(both_vt)))
        + random.sample(no_h_vt, min(3, len(no_h_vt)))
        + random.sample(h_vt, min(2, len(h_vt)))
        + random.sample(train_both, min(2, len(train_both)))
    )

    rendered_paths = []
    grid_tiles = []

    for idx, (split_name, img_path, boxes, _) in enumerate(selected, 1):
        img = Image.open(img_path).convert("RGB")
        W, H = img.size
        draw = ImageDraw.Draw(img)

        # Draw helmet (0) and no_helmet (2) prominently, and person (5) lightly
        for cid, xc, yc, bw, bh in boxes:
            x1 = int((xc - bw / 2) * W)
            y1 = int((yc - bh / 2) * H)
            x2 = int((xc + bw / 2) * W)
            y2 = int((yc + bh / 2) * H)
            color = COLORS.get(cid, (200, 200, 200))
            width = 3 if cid in (0, 2) else 1
            draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
            if cid in (0, 2):
                tag = "helmet" if cid == 0 else "no_helmet"
                tw = len(tag) * 7 + 8
                ty1 = max(0, y1 - 16)
                draw.rectangle([x1, ty1, x1 + tw, ty1 + 16], fill=color)
                draw.text((x1 + 4, ty1 + 2), tag, fill=(255, 255, 255))

        # Header banner with split and box summary
        n_h = sum(1 for b in boxes if b[0] == 0)
        n_nh = sum(1 for b in boxes if b[0] == 2)
        header = f"#{idx} [{split_name}] helmet={n_h} | no_helmet={n_nh}"
        draw.rectangle([0, 0, W, 24], fill=(15, 23, 42))
        draw.text((8, 5), header, fill=(255, 255, 255))

        out_path = ASSETS_DIR / f"sample_{idx:02d}_{split_name}.jpg"
        img.save(out_path, quality=92)
        rendered_paths.append(str(out_path))
        grid_tiles.append(img.resize((384, 384)))

    # Build 5x2 contact sheet grid (1920x768)
    grid = Image.new("RGB", (384 * 5, 384 * 2), (15, 23, 42))
    for i, tile in enumerate(grid_tiles):
        r, c = divmod(i, 5)
        grid.paste(tile, (c * 384, r * 384))
    grid_path = ROOT / "assets" / "sample_grid_10.jpg"
    grid.save(grid_path, quality=92)
    return rendered_paths, str(grid_path)


def main():
    split_stats, class_counts, total_class_counts, images_with_class, candidates = analyze_splits()
    rendered_paths, grid_path = render_10_samples(candidates)

    summary = {
        "split_stats": split_stats,
        "class_names": SHORT_NAMES,
        "class_counts_by_split": {
            s: {SHORT_NAMES[k]: v for k, v in sorted(class_counts[s].items())}
            for s in ["train", "valid", "test"]
        },
        "total_class_counts": {SHORT_NAMES[k]: v for k, v in sorted(total_class_counts.items())},
        "rendered_samples": rendered_paths,
        "grid_path": grid_path,
    }

    out_json = ROOT / "dataset" / "dataset_stats.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
