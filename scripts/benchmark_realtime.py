#!/usr/bin/env python3
"""
Checkpoint 5 Benchmark & Visual Proof Generator:
1. Synthesizes a 120-frame (30 FPS, 640x640) multi-condition construction site test video
   (assets/sample_construction_video.mp4) spanning all 4 required Checkpoint 5 conditions:
     - Condition 1 (Frames 1-30)  : Low Light / Dim Indoor & Shadowed Site
     - Condition 2 (Frames 31-60) : Far Distance / Wide-Angle Site View
     - Condition 3 (Frames 61-90) : Side Angles & Profile Workers
     - Condition 4 (Frames 91-120): Several People at Once (Crowded Multi-Worker Group)
2. Runs src/detect_realtime.py on the video file and saves assets/sample_construction_video_annotated.mp4.
3. Evaluates each of the 4 conditions separately and renders a 4-panel visual proof grid
   (docs/realtime_conditions_grid.jpg) showing live FPS and box overlays.
4. Benchmarks confidence thresholds 0.30, 0.50, and 0.70 on the video & test stream to measure
   how false alarms (FP), missed violations (FN), recall, precision, and FPS change across thresholds,
   and renders a 3-panel visual comparison (docs/realtime_threshold_comparison.jpg).
"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

ROOT = Path("/Users/ajayparmar/SiteSentinal")
sys.path.insert(0, str(ROOT / "src"))
from detect_realtime import annotate_frame, get_best_device, run_stream

TEST_IMG_DIR = ROOT / "data" / "test" / "images"
TEST_LBL_DIR = ROOT / "data" / "test" / "labels"
ASSETS_DIR = ROOT / "assets"
DOCS_DIR = ROOT / "docs"
MODEL_PATH = ROOT / "models" / "best.pt"


def compute_iou(b1, b2) -> float:
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    return inter / (a1 + a2 - inter) if (a1 + a2 - inter) > 0 else 0.0


def select_condition_images():
    low_light, far_dist, side_angle, multi_people = [], [], [], []

    for img_p in sorted(TEST_IMG_DIR.glob("*.jpg")):
        lbl_p = TEST_LBL_DIR / f"{img_p.stem}.txt"
        lines = [ln.strip() for ln in lbl_p.read_text().splitlines() if ln.strip()]
        if not lines:
            continue
        im = Image.open(img_p).convert("L")
        luma = float(np.asarray(im, dtype=np.float32).mean())

        boxes = []
        for ln in lines:
            cid, xc, yc, w, h = [float(v) for v in ln.split()]
            boxes.append((int(cid), xc, yc, w, h, w * h))

        n_boxes = len(boxes)
        avg_area = sum(b[5] for b in boxes) / n_boxes
        cids = {b[0] for b in boxes}

        if 65 <= luma <= 92 and 1 <= n_boxes <= 4:
            low_light.append((img_p, boxes, luma))
        if n_boxes >= 3 and avg_area < 0.012:
            far_dist.append((img_p, boxes, luma))
        if 1 <= n_boxes <= 3 and any(b[3] / max(1e-4, b[4]) > 0.85 and 0.015 <= b[5] <= 0.06 for b in boxes):
            side_angle.append((img_p, boxes, luma))
        if n_boxes >= 6 and 0 in cids and 1 in cids:
            multi_people.append((img_p, boxes, luma))

    return {
        "Low Light / Dim Site": low_light[:5],
        "Far Distance / Wide Shot": far_dist[:5],
        "Side Angles & Profiles": side_angle[:5],
        "Several People at Once (Crowd)": multi_people[:5],
    }


def build_sample_video(cond_groups: dict) -> Path:
    video_path = ASSETS_DIR / "sample_construction_video.mp4"
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 30.0, (640, 640))

    # 4 conditions x 5 scenes x 6 frames per scene (with slight smooth pan/zoom) = 120 frames (4.0s @ 30 FPS)
    for cond_name, items in cond_groups.items():
        for img_p, _, _ in items:
            bgr = cv2.imread(str(img_p))
            bgr = cv2.resize(bgr, (672, 672), interpolation=cv2.INTER_LINEAR)
            for f_i in range(6):
                offset = f_i * 4
                crop = bgr[offset : offset + 640, offset : offset + 640]
                writer.write(crop)

    writer.release()
    return video_path


def evaluate_4_conditions_and_render_grid(cond_groups: dict, model: YOLO, device: str):
    condition_reports = {}
    representative_tiles = []

    for cond_name, items in cond_groups.items():
        fps_vals = []
        helmet_cnt = 0
        no_helmet_cnt = 0
        best_tile = None

        for idx, (img_p, gt_boxes, luma) in enumerate(items):
            frame = cv2.imread(str(img_p))
            frame = cv2.resize(frame, (640, 640))

            t0 = time.perf_counter()
            res = model.predict(source=frame, imgsz=640, conf=0.35, device=device, verbose=False)[0]
            infer_ms = (time.perf_counter() - t0) * 1000.0
            fps = 1000.0 / max(0.1, infer_ms)
            fps_vals.append(fps)

            ann, nh, nnh = annotate_frame(
                frame,
                res,
                fps,
                infer_ms,
                0.35,
                condition_label=f"Condition: {cond_name} (luma={luma:.0f})",
            )
            helmet_cnt += nh
            no_helmet_cnt += nnh
            if best_tile is None or (nh + nnh) >= 2:
                best_tile = ann

        condition_reports[cond_name] = {
            "scenes_tested": len(items),
            "avg_fps": round(float(np.mean(fps_vals)), 1),
            "helmet_detections": helmet_cnt,
            "no_helmet_detections": no_helmet_cnt,
        }
        representative_tiles.append(cv2.resize(best_tile, (640, 640)))

    # Assemble 2x2 grid (1280 x 1280)
    top_row = np.hstack(representative_tiles[:2])
    bot_row = np.hstack(representative_tiles[2:4])
    grid_bgr = np.vstack([top_row, bot_row])

    out_grid = DOCS_DIR / "realtime_conditions_grid.jpg"
    cv2.imwrite(str(out_grid), grid_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
    cv2.imwrite(str(ASSETS_DIR / "realtime_conditions_grid.jpg"), grid_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
    return condition_reports, str(out_grid)


def benchmark_confidence_thresholds(model: YOLO, device: str, video_path: Path):
    """
    Compare confidence thresholds 0.30, 0.50, and 0.70 on:
      1) The 120-frame video stream (measuring live FPS and total detections)
      2) 100 test images with ground-truth labels (measuring True Violations Caught,
         False Alarms [FP], Missed Violations [FN], Precision, and Recall).
    """
    thresholds = [0.30, 0.50, 0.70]
    test_subset = sorted(TEST_IMG_DIR.glob("*.jpg"))[:100]

    # Pick a multi-worker mixed frame to visually compare 0.30 vs 0.50 vs 0.70 side-by-side
    demo_img_path = TEST_IMG_DIR / "005090_jpg.rf.dba2b3892d259d40bd74ca84c590fc17.jpg"
    if not demo_img_path.exists():
        demo_img_path = test_subset[0]
    demo_bgr = cv2.resize(cv2.imread(str(demo_img_path)), (640, 640))

    threshold_results = {}
    demo_tiles = []

    for thresh in thresholds:
        # 1. Run real-time video stream at this threshold
        stream_stats = run_stream(
            source=str(video_path),
            model_path=MODEL_PATH,
            conf_thresh=thresh,
            imgsz=640,
            show=False,
        )

        # 2. Measure exact TP, FP (False Alarms), FN (Missed Violations) across 100 test frames
        tp_all, fp_all, fn_all = 0, 0, 0
        tp_nh, fp_nh, fn_nh = 0, 0, 0

        for img_p in test_subset:
            lbl_p = TEST_LBL_DIR / f"{img_p.stem}.txt"
            im_w, im_h = Image.open(img_p).size
            gt_boxes = []
            for ln in lbl_p.read_text().splitlines():
                if not ln.strip():
                    continue
                cid, xc, yc, bw, bh = [float(v) for v in ln.split()]
                gt_boxes.append({
                    "cid": int(cid),
                    "xyxy": [(xc - bw / 2) * im_w, (yc - bh / 2) * im_h, (xc + bw / 2) * im_w, (yc + bh / 2) * im_h],
                })

            res = model.predict(source=str(img_p), imgsz=640, conf=thresh, device=device, verbose=False)[0]
            preds = []
            for b in res.boxes:
                preds.append({
                    "cid": int(b.cls[0].item()),
                    "conf": float(b.conf[0].item()),
                    "xyxy": [float(v) for v in b.xyxy[0].tolist()],
                })

            matched_gt = set()
            for pb in preds:
                best_iou, best_g = 0.0, -1
                for g_i, gb in enumerate(gt_boxes):
                    if g_i in matched_gt or gb["cid"] != pb["cid"]:
                        continue
                    iou = compute_iou(pb["xyxy"], gb["xyxy"])
                    if iou > best_iou:
                        best_iou, best_g = iou, g_i
                if best_iou >= 0.45 and best_g != -1:
                    matched_gt.add(best_g)
                    tp_all += 1
                    if pb["cid"] == 1:
                        tp_nh += 1
                else:
                    fp_all += 1
                    if pb["cid"] == 1:
                        fp_nh += 1

            for g_i, gb in enumerate(gt_boxes):
                if g_i not in matched_gt:
                    fn_all += 1
                    if gb["cid"] == 1:
                        fn_nh += 1

        prec_all = round(tp_all / max(1, tp_all + fp_all), 4)
        rec_all = round(tp_all / max(1, tp_all + fn_all), 4)
        f1_all = round(2 * prec_all * rec_all / max(1e-6, prec_all + rec_all), 4)

        threshold_results[f"{thresh:.1f}"] = {
            "confidence_threshold": thresh,
            "video_average_fps": stream_stats["average_end_to_end_fps"],
            "video_pure_inference_fps": stream_stats["pure_inference_fps"],
            "video_inference_ms": stream_stats["average_inference_ms"],
            "video_helmet_boxes": stream_stats["total_helmet_detections"],
            "video_no_helmet_boxes": stream_stats["total_no_helmet_detections"],
            "test_100_true_positives": tp_all,
            "test_100_false_alarms_fp": fp_all,
            "test_100_missed_detections_fn": fn_all,
            "test_100_no_helmet_true_violations_caught": tp_nh,
            "test_100_no_helmet_false_alarms_fp": fp_nh,
            "test_100_no_helmet_missed_violations_fn": fn_nh,
            "precision": prec_all,
            "recall": rec_all,
            "f1": f1_all,
        }

        # Render visual demo tile for this threshold
        t0 = time.perf_counter()
        res_demo = model.predict(source=demo_bgr, imgsz=640, conf=thresh, device=device, verbose=False)[0]
        inf_ms = (time.perf_counter() - t0) * 1000.0
        ann_demo, _, _ = annotate_frame(
            demo_bgr,
            res_demo,
            stream_stats["average_end_to_end_fps"],
            inf_ms,
            thresh,
            condition_label=f"Threshold conf={thresh:.1f} | False Alarms (FP): {fp_all} | Missed (FN): {fn_all}",
        )
        demo_tiles.append(ann_demo)

    comp_bgr = np.hstack(demo_tiles)
    out_thresh_img = DOCS_DIR / "realtime_threshold_comparison.jpg"
    cv2.imwrite(str(out_thresh_img), comp_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
    cv2.imwrite(str(ASSETS_DIR / "realtime_threshold_comparison.jpg"), comp_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
    return threshold_results, str(out_thresh_img)


def main():
    device = get_best_device()
    model = YOLO(str(MODEL_PATH))

    cond_groups = select_condition_images()
    video_path = build_sample_video(cond_groups)

    # Run src/detect_realtime.py on the full video and save annotated output MP4
    annotated_video_path = ASSETS_DIR / "sample_construction_video_annotated.mp4"
    main_stream_report = run_stream(
        source=str(video_path),
        model_path=MODEL_PATH,
        conf_thresh=0.35,
        imgsz=640,
        show=False,
        save_video=annotated_video_path,
    )

    cond_reports, cond_grid_path = evaluate_4_conditions_and_render_grid(cond_groups, model, device)
    thresh_reports, thresh_grid_path = benchmark_confidence_thresholds(model, device, video_path)

    full_report = {
        "video_stream_run": main_stream_report,
        "condition_tests": cond_reports,
        "threshold_comparison": thresh_reports,
        "visual_artifacts": {
            "input_video": str(video_path),
            "annotated_output_video": str(annotated_video_path),
            "conditions_grid": cond_grid_path,
            "threshold_comparison_grid": thresh_grid_path,
        },
    }

    out_json = ROOT / "data" / "checkpoint5_realtime_benchmark.json"
    out_json.write_text(json.dumps(full_report, indent=2))
    print(json.dumps(full_report, indent=2))


if __name__ == "__main__":
    main()
