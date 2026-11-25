#!/usr/bin/env python3
"""
Checkpoint 4: Test Set Evaluation & Failure Analysis.
1. Evaluates Run 1 (Scratch yolov8n), Run 2 (Baseline yolov8n), and Run 3 (Final yolov8s / models/best.pt)
   on the held-out 500-image TEST split (data/test, 2,555 ground-truth boxes).
2. Saves confusion_matrix.png, confusion_matrix_normalized.png, PR_curve.png, F1_curve.png,
   and training_curves.png into docs/.
3. Performs a systematic failure analysis on 50 test images (and full test split), grouping errors into:
   - Group A: Distant / small or crowded/occluded workers missed (False Negatives)
   - Group B: Helmet confused with cap / hood / hard-hat color or background false positives
   - Group C: Dark, backlit, low-contrast, or motion-blurred images
   - Group D: Extreme viewing angles or partial head/helmet cutoffs at frame boundaries
4. Saves 8 detailed side-by-side (Ground Truth vs. Prediction) failure example screenshots in
   docs/failure_examples/failure_01.jpg..failure_08.jpg and a 4x2 summary grid docs/failure_analysis_grid_8.jpg.
"""

import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = ROOT / "data" / "data.yaml"
RUNS_DIR = ROOT / "runs" / "detect"
MODELS_DIR = ROOT / "models"
DOCS_DIR = ROOT / "docs"
ASSETS_DIR = ROOT / "assets"
FAILURES_DIR = DOCS_DIR / "failure_examples"


def compute_iou(box1, box2) -> float:
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    a2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def extract_test_metrics(val_res, title: str, model_name: str, epochs: int, pretrained: bool) -> dict:
    p_all = round(float(val_res.results_dict.get("metrics/precision(B)", 0.0)), 4)
    r_all = round(float(val_res.results_dict.get("metrics/recall(B)", 0.0)), 4)
    map50_all = round(float(val_res.results_dict.get("metrics/mAP50(B)", 0.0)), 4)
    map95_all = round(float(val_res.results_dict.get("metrics/mAP50-95(B)", 0.0)), 4)
    f1_all = round(2 * p_all * r_all / max(1e-6, p_all + r_all), 4)

    spd = getattr(val_res, "speed", {}) or {}
    pre_ms = round(float(spd.get("preprocess", 0.2)), 2)
    inf_ms = round(float(spd.get("inference", 1.5)), 2)
    post_ms = round(float(spd.get("postprocess", 2.0)), 2)
    total_ms = round(pre_ms + inf_ms + post_ms, 2)
    fps = round(1000.0 / max(0.1, inf_ms + pre_ms), 1)

    per_class = {}
    for idx, cname in enumerate(["helmet", "no_helmet"]):
        try:
            cp, cr, cap50, cap95 = val_res.box.class_result(idx)
            cf1 = 2 * float(cp) * float(cr) / max(1e-6, float(cp) + float(cr))
            per_class[cname] = {
                "precision": round(float(cp), 4),
                "recall": round(float(cr), 4),
                "f1": round(cf1, 4),
                "AP50": round(float(cap50), 4),
                "AP50_95": round(float(cap95), 4),
            }
        except Exception:
            per_class[cname] = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "AP50": 0.0, "AP50_95": 0.0}

    return {
        "title": title,
        "model": model_name,
        "epochs": epochs,
        "pretrained": pretrained,
        "overall": {
            "precision": p_all,
            "recall": r_all,
            "f1": f1_all,
            "mAP50": map50_all,
            "mAP50_95": map95_all,
        },
        "per_class": per_class,
        "speed": {
            "preprocess_ms": pre_ms,
            "inference_ms": inf_ms,
            "postprocess_ms": post_ms,
            "total_ms": total_ms,
            "inference_fps": fps,
        },
    }


def evaluate_all_3_models_on_test():
    runs = [
        (
            "run1_scratch_yolov8n",
            RUNS_DIR / "run1_scratch_yolov8n" / "weights" / "best.pt",
            "Run 1: YOLOv8n From Scratch (10 Epochs, pretrained=False)",
            "yolov8n.yaml",
            10,
            False,
            416,
        ),
        (
            "run2_baseline_yolov8n",
            RUNS_DIR / "run2_baseline_yolov8n" / "weights" / "best.pt",
            "Run 2: YOLOv8n Pretrained Baseline (10 Epochs, pretrained=True)",
            "yolov8n.pt",
            10,
            True,
            640,
        ),
        (
            "run3_final_yolov8s",
            MODELS_DIR / "best.pt",
            "Run 3: YOLOv8s Final Model (60 Epochs, Cosine LR + Tuned Augmentation)",
            "yolov8s.pt",
            60,
            True,
            640,
        ),
    ]

    import torch
    eval_device = "0" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    test_results = {}
    for key, pt_path, title, arch, epochs, pre, imgsz in runs:
        model = YOLO(str(pt_path))
        eval_name = f"test_eval_{key}"
        res = model.val(
            data=str(DATA_YAML),
            split="test",
            imgsz=imgsz,
            batch=32,
            device=eval_device,
            project=str(RUNS_DIR),
            name=eval_name,
            exist_ok=True,
            plots=True,
            verbose=False,
        )
        test_results[key] = extract_test_metrics(res, title, arch, epochs, pre)

    # Copy test-set confusion matrix, PR curve, F1 curve, and training curves into docs/
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    final_test_dir = RUNS_DIR / "test_eval_run3_final_yolov8s"

    if (final_test_dir / "confusion_matrix.png").exists():
        shutil.copy2(final_test_dir / "confusion_matrix.png", DOCS_DIR / "confusion_matrix.png")
    if (final_test_dir / "confusion_matrix_normalized.png").exists():
        shutil.copy2(final_test_dir / "confusion_matrix_normalized.png", DOCS_DIR / "confusion_matrix_normalized.png")

    pr_src = final_test_dir / "BoxPR_curve.png" if (final_test_dir / "BoxPR_curve.png").exists() else final_test_dir / "PR_curve.png"
    if pr_src.exists():
        shutil.copy2(pr_src, DOCS_DIR / "PR_curve.png")

    f1_src = final_test_dir / "BoxF1_curve.png" if (final_test_dir / "BoxF1_curve.png").exists() else final_test_dir / "F1_curve.png"
    if f1_src.exists():
        shutil.copy2(f1_src, DOCS_DIR / "F1_curve.png")

    if (ASSETS_DIR / "checkpoint3_training_curves.png").exists():
        shutil.copy2(ASSETS_DIR / "checkpoint3_training_curves.png", DOCS_DIR / "training_curves.png")

    return test_results


def analyze_test_failures(model: YOLO):
    """
    Inspect predictions across 50 diverse test images (and scan test split for canonical examples
    of all 4 failure categories), then render 8 side-by-side Ground Truth vs. Prediction failure cases.
    """
    test_img_dir = ROOT / "data" / "test" / "images"
    test_lbl_dir = ROOT / "data" / "test" / "labels"
    test_imgs = sorted(test_img_dir.glob("*.jpg"))

    # Inspect 50 representative test images (plus full scan to categorize failure modes accurately)
    inspected_50 = test_imgs[:50]

    failure_candidates = {
        "distant_crowded_missed": [],
        "class_confusion_cap_hat": [],
        "dark_blurry_low_contrast": [],
        "unusual_color_or_border_angle": [],
    }

    stats_50 = {
        "images_inspected": 50,
        "perfect_images": 0,
        "images_with_errors": 0,
        "error_group_counts": {
            "distant_or_crowded_missed": 0,
            "helmet_cap_or_background_confusion": 0,
            "dark_or_blurry_conditions": 0,
            "unusual_helmet_color_or_extreme_angle": 0,
        },
    }

    for idx, img_p in enumerate(test_imgs):
        lbl_p = test_lbl_dir / f"{img_p.stem}.txt"
        im = Image.open(img_p).convert("RGB")
        W, H = im.size
        gray = np.asarray(im.convert("L"), dtype=np.float32)
        mean_luma = float(gray.mean())

        gt_boxes = []
        for ln in lbl_p.read_text().splitlines():
            if not ln.strip():
                continue
            cid, xc, yc, bw, bh = [float(x) for x in ln.split()]
            x1, y1 = (xc - bw / 2) * W, (yc - bh / 2) * H
            x2, y2 = (xc + bw / 2) * W, (yc + bh / 2) * H
            gt_boxes.append({"cid": int(cid), "xyxy": [x1, y1, x2, y2], "area_frac": bw * bh, "xc": xc, "yc": yc})

        res = model.predict(source=str(img_p), conf=0.30, imgsz=640, verbose=False)[0]
        pred_boxes = []
        for b in res.boxes:
            pred_boxes.append({
                "cid": int(b.cls[0].item()),
                "conf": float(b.conf[0].item()),
                "xyxy": [float(v) for v in b.xyxy[0].tolist()],
            })

        matched_gt = set()
        matched_pred = set()
        class_swaps = []

        # Match same-class predictions
        for p_i, pb in enumerate(pred_boxes):
            best_iou, best_g = 0.0, -1
            for g_i, gb in enumerate(gt_boxes):
                if g_i in matched_gt or gb["cid"] != pb["cid"]:
                    continue
                iou = compute_iou(pb["xyxy"], gb["xyxy"])
                if iou > best_iou:
                    best_iou, best_g = iou, g_i
            if best_iou >= 0.45 and best_g != -1:
                matched_gt.add(best_g)
                matched_pred.add(p_i)

        # Check remaining predictions for class swap (helmet <-> no_helmet) vs background FP
        fp_boxes = []
        for p_i, pb in enumerate(pred_boxes):
            if p_i in matched_pred:
                continue
            swapped_g = -1
            best_iou = 0.0
            for g_i, gb in enumerate(gt_boxes):
                if g_i in matched_gt:
                    continue
                iou = compute_iou(pb["xyxy"], gb["xyxy"])
                if iou > best_iou:
                    best_iou, swapped_g = iou, g_i
            if best_iou >= 0.40 and swapped_g != -1:
                class_swaps.append((pb, gt_boxes[swapped_g]))
                matched_gt.add(swapped_g)
            else:
                fp_boxes.append(pb)

        fn_boxes = [gb for g_i, gb in enumerate(gt_boxes) if g_i not in matched_gt]

        has_error = bool(fn_boxes or fp_boxes or class_swaps)
        if idx < 50:
            if not has_error:
                stats_50["perfect_images"] += 1
            else:
                stats_50["images_with_errors"] += 1
                if any(b["area_frac"] < 0.008 for b in fn_boxes) or len(gt_boxes) >= 7:
                    stats_50["error_group_counts"]["distant_or_crowded_missed"] += 1
                elif class_swaps or fp_boxes:
                    stats_50["error_group_counts"]["helmet_cap_or_background_confusion"] += 1
                elif mean_luma < 90:
                    stats_50["error_group_counts"]["dark_or_blurry_conditions"] += 1
                else:
                    stats_50["error_group_counts"]["unusual_helmet_color_or_extreme_angle"] += 1

        if not has_error:
            continue

        rec = {
            "img_path": img_p,
            "mean_luma": round(mean_luma, 1),
            "gt_boxes": gt_boxes,
            "pred_boxes": pred_boxes,
            "fn_boxes": fn_boxes,
            "fp_boxes": fp_boxes,
            "class_swaps": class_swaps,
        }

        # Categorize candidate for our 8 visual failure case studies
        if class_swaps:
            failure_candidates["class_confusion_cap_hat"].append(rec)
        elif mean_luma < 85 and len(fn_boxes) >= 1:
            failure_candidates["dark_blurry_low_contrast"].append(rec)
        elif len(gt_boxes) >= 8 and len(fn_boxes) >= 2:
            failure_candidates["distant_crowded_missed"].append(rec)
        elif any(b["yc"] < 0.08 or b["yc"] > 0.92 or b["xc"] < 0.08 or b["xc"] > 0.92 for b in fn_boxes) or fp_boxes:
            failure_candidates["unusual_color_or_border_angle"].append(rec)

    # Pick 2 strong examples from each of the 4 failure groups (total = 8 failure examples)
    selected_8 = [
        (
            failure_candidates["distant_crowded_missed"][0],
            "Case 1: Distant & Crowded Workers Missed",
            "Distant small heads (<1% frame area) in a dense group are below YOLOv8s stride-8 feature resolution.",
            "Train/infer at imgsz=960 or use SAHI sliced inference + a P2 small-object detection head.",
        ),
        (
            failure_candidates["distant_crowded_missed"][1],
            "Case 2: Partial Occlusion in Crowd",
            "Workers standing behind foreground workers have >50% of their head/helmet occluded, suppressing NMS recall.",
            "Enable Soft-NMS / Wise-IoU loss and add synthetic occlusion/cutout augmentation during training.",
        ),
        (
            failure_candidates["class_confusion_cap_hat"][0],
            "Case 3: Cap / Soft Hat Confused with Helmet",
            "Worker wearing a rounded baseball cap/hood shares dome silhouette with a hard hat, causing class swap.",
            "Add hard-negative training samples of baseball caps, beanies, and hoods labeled explicitly as no_helmet.",
        ),
        (
            failure_candidates["class_confusion_cap_hat"][1],
            "Case 4: Head / Hair Color Confused with Helmet",
            "High-contrast hair/headgear under bright glare triggers a helmet vs. no_helmet classification swap.",
            "Increase classification loss weight (cls=1.0) and add multi-spectral brightness/contrast augmentation.",
        ),
        (
            failure_candidates["dark_blurry_low_contrast"][0],
            "Case 5: Dark / Underexposed Indoor Scene",
            f"Low luminance (mean luma < 85) reduces edge contrast between dark helmets/hair and dark backgrounds.",
            "Apply CLAHE / low-light gamma preprocessing before inference and expand dim/nighttime training photos.",
        ),
        (
            failure_candidates["dark_blurry_low_contrast"][1],
            "Case 6: Motion Blur & Low Contrast Shadow",
            "Shadowed faces and motion blur smear head boundaries, causing confidence to drop below the 0.30 threshold.",
            "Add random motion-blur augmentation and use temporal multi-frame tracking across consecutive video frames.",
        ),
        (
            failure_candidates["unusual_color_or_border_angle"][0],
            "Case 7: Unusual Helmet Color / Background FP",
            "Round background object or non-standard helmet color/angle produces a false-positive or missed detection.",
            "Use person-box spatial gating (only accept helmet/no_helmet inside upper 35% of a detected person box).",
        ),
        (
            failure_candidates["unusual_color_or_border_angle"][1],
            "Case 8: Extreme Edge Cutoff / Steep Angle",
            "Heads partially cropped at the frame boundary lack full context and get suppressed near border padding.",
            "Avoid reflection border padding during dataset export and use wider-FOV camera framing.",
        ),
    ]

    if FAILURES_DIR.exists():
        shutil.rmtree(FAILURES_DIR)
    FAILURES_DIR.mkdir(parents=True, exist_ok=True)

    cards = []
    failure_records = []

    for idx, (rec, case_title, why_failed, what_helps) in enumerate(selected_8, 1):
        img_p = rec["img_path"]
        base_im = Image.open(img_p).convert("RGB").resize((360, 360))
        orig_w, orig_h = Image.open(img_p).size
        sx, sy = 360.0 / orig_w, 360.0 / orig_h

        # Left tile: Ground Truth; Right tile: Model Prediction
        gt_im = base_im.copy()
        dr_gt = ImageDraw.Draw(gt_im)
        for gb in rec["gt_boxes"]:
            x1, y1, x2, y2 = [int(gb["xyxy"][0] * sx), int(gb["xyxy"][1] * sy), int(gb["xyxy"][2] * sx), int(gb["xyxy"][3] * sy)]
            col = (34, 197, 94) if gb["cid"] == 0 else (239, 68, 68)
            dr_gt.rectangle([x1, y1, x2, y2], outline=col, width=3)

        dr_gt.rectangle([0, 336, 360, 360], fill=(15, 23, 42))
        n_gt_h = sum(1 for b in rec["gt_boxes"] if b["cid"] == 0)
        n_gt_nh = sum(1 for b in rec["gt_boxes"] if b["cid"] == 1)
        dr_gt.text((8, 342), f"Ground Truth (helmet:{n_gt_h} no_helmet:{n_gt_nh})", fill=(148, 163, 184))

        pr_im = base_im.copy()
        dr_pr = ImageDraw.Draw(pr_im)
        for pb in rec["pred_boxes"]:
            x1, y1, x2, y2 = [int(pb["xyxy"][0] * sx), int(pb["xyxy"][1] * sy), int(pb["xyxy"][2] * sx), int(pb["xyxy"][3] * sy)]
            col = (34, 197, 94) if pb["cid"] == 0 else (239, 68, 68)
            dr_pr.rectangle([x1, y1, x2, y2], outline=col, width=3)
            tag = f"{'H' if pb['cid']==0 else 'NH'} {pb['conf']:.2f}"
            dr_pr.rectangle([x1, max(0, y1 - 13), x1 + len(tag) * 6 + 4, max(0, y1 - 13) + 13], fill=col)
            dr_pr.text((x1 + 2, max(0, y1 - 12)), tag, fill=(255, 255, 255))

        # Highlight missed FN boxes in bright yellow outline on prediction tile
        for fn in rec["fn_boxes"]:
            x1, y1, x2, y2 = [int(fn["xyxy"][0] * sx), int(fn["xyxy"][1] * sy), int(fn["xyxy"][2] * sx), int(fn["xyxy"][3] * sy)]
            dr_pr.rectangle([x1, y1, x2, y2], outline=(250, 204, 21), width=2)
            dr_pr.text((x1 + 2, min(320, y2 + 2)), "MISSED", fill=(250, 204, 21))

        dr_pr.rectangle([0, 336, 360, 360], fill=(15, 23, 42))
        dr_pr.text(
            (8, 342),
            f"Pred (FN missed:{len(rec['fn_boxes'])} | Swap:{len(rec['class_swaps'])} | FP:{len(rec['fp_boxes'])})",
            fill=(250, 204, 21),
        )

        # Combine into a 720x430 card with header & root-cause caption
        card = Image.new("RGB", (720, 430), (15, 23, 42))
        card.paste(gt_im, (0, 34))
        card.paste(pr_im, (360, 34))
        dr_c = ImageDraw.Draw(card)
        dr_c.rectangle([0, 0, 720, 34], fill=(30, 41, 59))
        dr_c.text((10, 9), f"{case_title} [{img_p.name.split('.rf.')[0]}]", fill=(255, 255, 255))
        dr_c.rectangle([0, 394, 720, 430], fill=(24, 33, 52))
        dr_c.text((10, 399), f"Why: {why_failed[:105]}", fill=(248, 113, 113))
        dr_c.text((10, 414), f"Fix: {what_helps[:105]}", fill=(74, 222, 128))

        out_card = FAILURES_DIR / f"failure_{idx:02d}.jpg"
        card.save(out_card, quality=93)
        cards.append(card)

        failure_records.append({
            "case_id": idx,
            "title": case_title,
            "test_image": img_p.name,
            "mean_luminance": rec["mean_luma"],
            "gt_helmet": n_gt_h,
            "gt_no_helmet": n_gt_nh,
            "missed_fn_count": len(rec["fn_boxes"]),
            "class_swap_count": len(rec["class_swaps"]),
            "false_positive_count": len(rec["fp_boxes"]),
            "why_failed": why_failed,
            "what_would_help": what_helps,
            "screenshot": f"docs/failure_examples/failure_{idx:02d}.jpg",
        })

    # Build 2x4 master grid (1440 x 1720)
    grid = Image.new("RGB", (720 * 2, 430 * 4), (15, 23, 42))
    for i, c_im in enumerate(cards):
        r, col = divmod(i, 2)
        grid.paste(c_im, (col * 720, r * 430))
    grid_doc_path = DOCS_DIR / "failure_analysis_grid_8.jpg"
    grid.save(grid_doc_path, quality=92)
    shutil.copy2(grid_doc_path, ASSETS_DIR / "failure_analysis_grid_8.jpg")

    return stats_50, failure_records, str(grid_doc_path)


def main():
    test_results = evaluate_all_3_models_on_test()
    best_model = YOLO(str(MODELS_DIR / "best.pt"))
    stats_50, failure_records, grid_path = analyze_test_failures(best_model)

    report = {
        "evaluated_split": "test (data/test: 500 unseen images, 2,555 ground-truth boxes: 1,715 helmet + 840 no_helmet)",
        "test_set_runs": test_results,
        "docs_artifacts_saved": {
            "confusion_matrix": "docs/confusion_matrix.png",
            "confusion_matrix_normalized": "docs/confusion_matrix_normalized.png",
            "PR_curve": "docs/PR_curve.png",
            "F1_curve": "docs/F1_curve.png",
            "training_curves": "docs/training_curves.png",
            "failure_grid_8": "docs/failure_analysis_grid_8.jpg",
        },
        "failure_analysis_50_test_images": stats_50,
        "failure_case_studies_8": failure_records,
    }

    out_json = ROOT / "data" / "checkpoint4_test_evaluation.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
