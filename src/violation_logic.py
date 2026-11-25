#!/usr/bin/env python3
"""
SiteSentinel — Checkpoint 6: Modular Violation Logic (`src/violation_logic.py`).

Centralizes all violation thresholds, cooldown parameters, same-person overlapping box
deduplication, consecutive-frame confirmation, timestamped evidence photo saving, and
append-only CSV logging in one standalone module called by detection scripts.
"""

import csv
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tvm
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
POSE_MODEL_PATH = ROOT / "models" / "yolov8n-pose.pt"
VERIFIER_MODEL_PATH = ROOT / "models" / "headgear_verifier.pt"

_POSE_INSTANCE: YOLO | None = None
_VERIFIER_INSTANCE: nn.Module | None = None
_VERIFIER_DEVICE: str = "cpu"
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def get_pose_estimator() -> YOLO | None:
    """Lazy singleton loader for yolov8n-pose.pt (used for live webcam & close-up dynamic head tracking)."""
    global _POSE_INSTANCE
    if _POSE_INSTANCE is None and POSE_MODEL_PATH.exists():
        _POSE_INSTANCE = YOLO(str(POSE_MODEL_PATH))
    return _POSE_INSTANCE


def get_headgear_verifier() -> tuple[nn.Module | None, str]:
    """Lazy singleton loader for models/headgear_verifier.pt (0=helmet, 1=no_helmet_bare, 2=no_helmet_turban)."""
    global _VERIFIER_INSTANCE, _VERIFIER_DEVICE
    if _VERIFIER_INSTANCE is None and VERIFIER_MODEL_PATH.exists():
        _VERIFIER_DEVICE = (
            "cuda:0" if torch.cuda.is_available()
            else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
        )
        ckpt = torch.load(str(VERIFIER_MODEL_PATH), map_location="cpu", weights_only=True)
        model = tvm.mobilenet_v3_small(weights=None)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, 3)
        model.load_state_dict(ckpt["state_dict"])
        model.to(_VERIFIER_DEVICE).eval()
        _VERIFIER_INSTANCE = model
    return _VERIFIER_INSTANCE, _VERIFIER_DEVICE


def classify_head_crop(frame_bgr: np.ndarray, xyxy: tuple[int, int, int, int], pad_frac: float = 0.14) -> dict | None:
    """
    Run models/headgear_verifier.pt on a head box in frame_bgr.
    Returns {'p_helmet': float, 'p_bare': float, 'p_turban': float, 'pred_cls': int}.
    """
    verifier, device = get_headgear_verifier()
    if verifier is None or frame_bgr is None or frame_bgr.size == 0:
        return None
    H, W = frame_bgr.shape[:2]
    x1, y1, x2, y2 = xyxy
    bw, bh = x2 - x1, y2 - y1
    if bw < 14 or bh < 14:
        return None
    px, py = int(bw * pad_frac), int(bh * pad_frac)
    cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
    cx2, cy2 = min(W, x2 + px), min(H, y2 + py)
    if (cx2 - cx1) < 14 or (cy2 - cy1) < 14:
        return None
    crop_rgb = cv2.cvtColor(frame_bgr[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2RGB)
    resized = cv2.resize(crop_rgb, (128, 128), interpolation=cv2.INTER_AREA)
    norm = (resized.astype(np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
    tensor = torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = verifier(tensor)[0]
        probs = torch.softmax(logits, dim=0).cpu().numpy()
    return {
        "p_helmet": float(probs[0]),
        "p_bare": float(probs[1]),
        "p_turban": float(probs[2]),
        "pred_cls": int(np.argmax(probs)),
    }


def head_box_from_pose_keypoints(kpts_xy, kpts_conf, person_xyxy, img_w: int, img_h: int) -> tuple[int, int, int, int] | None:
    """
    Derive a tight dynamic head bounding box (hx1, hy1, hx2, hy2) from COCO pose facial & shoulder keypoints.
    Requires at least 2 visible facial keypoints (with >= 0.35 confidence) including at least 1 front-face
    keypoint (nose/eye >= 0.40) so partial arms, raised elbows, or hands are never mistaken for a second head.
    """
    px1, py1, px2, py2 = [float(v) for v in person_xyxy]
    pw, ph = px2 - px1, py2 - py1
    if pw < 24 or ph < 24:
        return None
    face_pts = [
        (float(kpts_xy[i][0]), float(kpts_xy[i][1]))
        for i in range(5)
        if float(kpts_conf[i]) >= 0.35 and float(kpts_xy[i][0]) > 1.0 and float(kpts_xy[i][1]) > 1.0
    ]
    front_face_ok = any(
        float(kpts_conf[i]) >= 0.40 and float(kpts_xy[i][0]) > 1.0 and float(kpts_xy[i][1]) > 1.0
        for i in (0, 1, 2)
    )
    sh_pts = [
        (float(kpts_xy[i][0]), float(kpts_xy[i][1]))
        for i in (5, 6)
        if float(kpts_conf[i]) >= 0.25 and float(kpts_xy[i][0]) > 1.0 and float(kpts_xy[i][1]) > 1.0
    ]
    if len(face_pts) >= 2 and front_face_ok:
        fx = [p[0] for p in face_pts]
        fy = [p[1] for p in face_pts]
        cx = sum(fx) / len(fx)
        cy = sum(fy) / len(fy)
        # Ensure facial keypoints are in the upper portion of the person box (not on a lower arm/torso artifact)
        if cy > py1 + ph * 0.68:
            return None
        span_x = max(max(fx) - min(fx), pw * 0.18, 24.0)
        if sh_pts:
            sh_y = min(p[1] for p in sh_pts)
            if sh_y < cy - 8.0:
                return None
            head_h = max(span_x * 2.0, (sh_y - cy) * 1.85, ph * 0.22)
        else:
            head_h = max(span_x * 2.25, ph * 0.36)
        head_w = max(span_x * 1.90, head_h * 0.84)
        hx1 = int(max(0, cx - head_w * 0.53))
        hx2 = int(min(img_w, cx + head_w * 0.53))
        hy1 = int(max(0, min(fy) - head_h * 0.68))
        hy2 = int(min(img_h, max(fy) + head_h * 0.44))
        if (hx2 - hx1) >= 18 and (hy2 - hy1) >= 18:
            return (hx1, hy1, hx2, hy2)
    return None

# ==============================================================================
# CENTRALIZED VIOLATION SETTINGS (Change thresholds & cooldown in one place)
# ==============================================================================
DEFAULT_CONF_THRESHOLD = 0.35
DEFAULT_CONFIRM_FRAMES = 8          # Consecutive frames with no_helmet to confirm violation
DEFAULT_COOLDOWN_FRAMES = 45        # Minimum frames between alerts (~1.5s-1.8s at 25-30 FPS)
DEFAULT_RESET_CLEAR_FRAMES = 4      # Compliant frames required to end an active violation episode
DEFAULT_ALERT_BANNER_FRAMES = 25    # Frames to display the red warning banner after trigger
DEFAULT_SAME_HEAD_IOU_THRESH = 0.45 # IoU threshold to resolve helmet + no_helmet on same head
DEFAULT_LOG_CSV = ROOT / "logs" / "violations.csv"
DEFAULT_EVIDENCE_DIR = ROOT / "violations"


@dataclass
class ViolationConfig:
    """Single source of truth for all violation detection & logging settings."""
    conf_threshold: float = DEFAULT_CONF_THRESHOLD
    confirm_frames: int = DEFAULT_CONFIRM_FRAMES
    cooldown_frames: int = DEFAULT_COOLDOWN_FRAMES
    reset_clear_frames: int = DEFAULT_RESET_CLEAR_FRAMES
    alert_banner_frames: int = DEFAULT_ALERT_BANNER_FRAMES
    same_head_iou_thresh: float = DEFAULT_SAME_HEAD_IOU_THRESH
    log_csv_path: Path = DEFAULT_LOG_CSV
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR


def compute_box_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def deduplicate_same_person_boxes(
    helmets: list[dict],
    no_helmets: list[dict],
    iou_thresh: float = DEFAULT_SAME_HEAD_IOU_THRESH,
) -> tuple[list[dict], list[dict], int]:
    """
    Edge-Case Handler (Checkpoint 6 Point 8):
    If the model predicts both 'helmet' and 'no_helmet' overlapping on the same person's head
    (IoU >= iou_thresh), keep only the higher-confidence prediction so one person isn't
    counted as both compliant and non-compliant simultaneously.
    """
    if not helmets or not no_helmets:
        return helmets, no_helmets, 0

    drop_h = set()
    drop_nh = set()
    conflicts_resolved = 0

    for h_idx, h_box in enumerate(helmets):
        for nh_idx, nh_box in enumerate(no_helmets):
            if nh_idx in drop_nh or h_idx in drop_h:
                continue
            iou = compute_box_iou(h_box["xyxy"], nh_box["xyxy"])
            if iou >= iou_thresh:
                conflicts_resolved += 1
                if h_box["conf"] >= nh_box["conf"]:
                    drop_nh.add(nh_idx)
                else:
                    drop_h.add(h_idx)

    clean_h = [b for i, b in enumerate(helmets) if i not in drop_h]
    clean_nh = [b for i, b in enumerate(no_helmets) if i not in drop_nh]
    return clean_h, clean_nh, conflicts_resolved


def _box_containment(inner: tuple[int, int, int, int], outer: tuple[int, int, int, int]) -> float:
    """Fraction of `inner` box area that lies inside `outer` box."""
    x1 = max(inner[0], outer[0])
    y1 = max(inner[1], outer[1])
    x2 = min(inner[2], outer[2])
    y2 = min(inner[3], outer[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_inner = max(1, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / area_inner


def extract_and_clean_detections(
    result,
    conf_thresh: float = DEFAULT_CONF_THRESHOLD,
    same_head_iou_thresh: float = DEFAULT_SAME_HEAD_IOU_THRESH,
    frame_bgr: np.ndarray | None = None,
    enable_pose_webcam: bool = False,
    detector_model: YOLO | None = None,
    detector_device: str | None = None,
) -> tuple[list[dict], list[dict], int]:
    """
    Extract helmet (0) and no_helmet (1) boxes above conf_thresh, resolve same-head overlaps,
    verify candidate helmet boxes against models/headgear_verifier.pt so turbans/cloth wraps/bare heads
    are never counted as helmets, and (when frame_bgr is provided) use yolov8n-pose.pt to track
    close-up or dynamically moving live webcam heads that fall outside YOLO's distant-worker scale prior.
    """
    helmets = []
    no_helmets = []
    H, W = frame_bgr.shape[:2] if (frame_bgr is not None and frame_bgr.ndim >= 2) else (640, 640)

    if result.boxes is not None:
        for box in result.boxes:
            cid = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            if conf < conf_thresh:
                continue
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            item = {"cid": cid, "conf": conf, "xyxy": (x1, y1, x2, y2)}
            if cid == 0:
                # Verify candidate helmet against Headgear & Turban Verifier if frame_bgr is available
                if frame_bgr is not None:
                    v_res = classify_head_crop(frame_bgr, (x1, y1, x2, y2), pad_frac=0.14)
                    box_scale = max((x2 - x1) / max(1, W), (y2 - y1) / max(1, H))
                    if v_res is not None:
                        # 1) If verifier identifies a cap/turban/muffler/hood covering (p_turban), flip to no_helmet
                        # 2) If verifier identifies a bare head or non-helmet (p_helmet < 0.42), flip to no_helmet
                        is_non_helmet_covering = v_res["p_turban"] >= 0.35 and v_res["p_turban"] > v_res["p_helmet"]
                        is_false_bare_helmet = (
                            (v_res["p_bare"] >= 0.60 and v_res["p_bare"] > v_res["p_helmet"])
                            or ((v_res["p_turban"] + v_res["p_bare"]) >= 0.62 and (conf < 0.72 or box_scale >= 0.13))
                        )
                        if is_non_helmet_covering or is_false_bare_helmet:
                            new_conf = round(max(conf, v_res["p_turban"] + v_res["p_bare"]), 4)
                            no_helmets.append({"cid": 1, "conf": min(0.99, new_conf), "xyxy": (x1, y1, x2, y2)})
                            continue
                helmets.append(item)
            else:
                no_helmets.append(item)

    helmets, no_helmets, conflicts = deduplicate_same_person_boxes(helmets, no_helmets, same_head_iou_thresh)

    # Dynamic Pose Head Localization & Turban Check:
    # Run when enable_pose_webcam=True (Live Webcam / CLI stream / single image) OR when YOLO found 0 boxes
    # on a frame that may contain a close-up person or turban portrait.
    should_run_pose = frame_bgr is not None and (
        enable_pose_webcam
        or (len(helmets) == 0 and len(no_helmets) == 0)
        or any(max((b["xyxy"][2] - b["xyxy"][0]) / max(1, W), (b["xyxy"][3] - b["xyxy"][1]) / max(1, H)) >= 0.13 for b in helmets)
    )
    if should_run_pose:
        pose_model = get_pose_estimator()
        if pose_model is not None:
            pr = pose_model.predict(source=frame_bgr, imgsz=640, conf=0.30, verbose=False)[0]
            raw_pose_candidates: list[tuple[tuple[int, int, int, int], float, tuple[int, int, int, int]]] = []
            if pr.keypoints is not None and pr.boxes is not None and len(pr.boxes) > 0:
                for idx in range(len(pr.boxes)):
                    p_conf = float(pr.boxes.conf[idx].item())
                    if p_conf < 0.35:
                        continue
                    p_xyxy_list = pr.boxes.xyxy[idx].tolist()
                    p_box = tuple(int(v) for v in p_xyxy_list)
                    hb = head_box_from_pose_keypoints(
                        pr.keypoints.xy[idx],
                        pr.keypoints.conf[idx],
                        p_xyxy_list,
                        W,
                        H,
                    )
                    if hb is not None:
                        raw_pose_candidates.append((hb, p_conf, p_box))

            # Deduplicate overlapping pose person detections (e.g., when a user raises an arm over their head on webcam
            # and YOLO-pose predicts a secondary lower-confidence person box on the raised arm inside the primary person box).
            raw_pose_candidates.sort(key=lambda x: x[1], reverse=True)
            candidate_pose_heads: list[tuple[tuple[int, int, int, int], float]] = []
            kept_person_boxes: list[tuple[int, int, int, int]] = []
            for hb, p_conf, p_box in raw_pose_candidates:
                is_duplicate = False
                for prev_hb, _ in candidate_pose_heads:
                    if (
                        compute_box_iou(hb, prev_hb) >= 0.18
                        or _box_containment(hb, prev_hb) >= 0.35
                        or _box_containment(prev_hb, hb) >= 0.35
                    ):
                        is_duplicate = True
                        break
                if not is_duplicate:
                    for prev_pbox in kept_person_boxes:
                        # If a lower-confidence pose head or person box lies inside the primary person's bounding box
                        if _box_containment(hb, prev_pbox) >= 0.65 and _box_containment(p_box, prev_pbox) >= 0.55:
                            is_duplicate = True
                            break
                if not is_duplicate:
                    candidate_pose_heads.append((hb, p_conf))
                    kept_person_boxes.append(p_box)

            # Extreme close-up webcam fallback: if a user's face fills the webcam frame so closely that 1x pose
            # finds no keypoints, run a 0.40x zoomed-out padded pass and map head coordinates back to native frame.
            if not candidate_pose_heads and enable_pose_webcam and len(helmets) == 0 and len(no_helmets) == 0 and min(W, H) >= 180:
                sf = 0.40
                cw, ch = max(64, int(W * sf)), max(64, int(H * sf))
                small = cv2.resize(frame_bgr, (cw, ch))
                canvas = np.full((H, W, 3), 114, dtype=np.uint8)
                ox, oy = (W - cw) // 2, (H - ch) // 2
                canvas[oy : oy + ch, ox : ox + cw] = small
                pr_z = pose_model.predict(source=canvas, imgsz=640, conf=0.28, verbose=False)[0]
                if pr_z.keypoints is not None and pr_z.boxes is not None and len(pr_z.boxes) > 0:
                    for idx in range(len(pr_z.boxes)):
                        p_conf = float(pr_z.boxes.conf[idx].item())
                        if p_conf < 0.35:
                            continue
                        hb_z = head_box_from_pose_keypoints(
                            pr_z.keypoints.xy[idx],
                            pr_z.keypoints.conf[idx],
                            pr_z.boxes.xyxy[idx].tolist(),
                            W,
                            H,
                        )
                        if hb_z is not None:
                            ux1 = int(np.clip((hb_z[0] - ox) / sf, 0, W))
                            uy1 = int(np.clip((hb_z[1] - oy) / sf, 0, H))
                            ux2 = int(np.clip((hb_z[2] - ox) / sf, 0, W))
                            uy2 = int(np.clip((hb_z[3] - oy) / sf, 0, H))
                            if (ux2 - ux1) >= 20 and (uy2 - uy1) >= 20:
                                candidate_pose_heads.append(((ux1, uy1, ux2, uy2), p_conf))
                                break

            # Multi-scale close-up helmet check for Live Webcam / Close-up Portraits:
            # Because models/best.pt was trained on medium/distant construction scenes (heads 3%-15% of frame),
            # a real helmet worn close to a webcam (head_scale >= 0.16) can be missed at 1.0x scale.
            # If detector_model is provided and we have a close-up pose head with no 1.0x helmet box,
            # run detector_model once on a 0.32x zoomed-out padded canvas and map any verified helmet back!
            if (
                detector_model is not None
                and enable_pose_webcam
                and candidate_pose_heads
                and len(helmets) == 0
                and max(max((hb[2] - hb[0]) / max(1, W), (hb[3] - hb[1]) / max(1, H)) for hb, _ in candidate_pose_heads) >= 0.16
            ):
                sf_det = 0.32
                cw, ch = max(64, int(W * sf_det)), max(64, int(H * sf_det))
                small_det = cv2.resize(frame_bgr, (cw, ch))
                canvas_det = np.full((H, W, 3), 114, dtype=np.uint8)
                ox, oy = (W - cw) // 2, (H - ch) // 2
                canvas_det[oy : oy + ch, ox : ox + cw] = small_det
                z_conf = max(0.24, float(conf_thresh) * 0.75)
                z_res = detector_model.predict(
                    source=canvas_det,
                    imgsz=640,
                    conf=z_conf,
                    device=detector_device,
                    verbose=False,
                )[0]
                if z_res.boxes is not None:
                    for z_box in z_res.boxes:
                        z_cid = int(z_box.cls[0].item())
                        z_c = float(z_box.conf[0].item())
                        if z_cid != 0 or z_c < z_conf:
                            continue
                        zx1, zy1, zx2, zy2 = z_box.xyxy[0].tolist()
                        ux1 = int(np.clip((zx1 - ox) / sf_det, 0, W))
                        uy1 = int(np.clip((zy1 - oy) / sf_det, 0, H))
                        ux2 = int(np.clip((zx2 - ox) / sf_det, 0, W))
                        uy2 = int(np.clip((zy2 - oy) / sf_det, 0, H))
                        if (ux2 - ux1) < 24 or (uy2 - uy1) < 24:
                            continue
                        u_box = (ux1, uy1, ux2, uy2)
                        # Must overlap a detected pose head AND pass the strict headgear verifier as a real hard hat
                        if any(compute_box_iou(hb, u_box) >= 0.20 or _box_containment(u_box, hb) >= 0.45 for hb, _ in candidate_pose_heads):
                            v_z = classify_head_crop(frame_bgr, u_box, pad_frac=0.12)
                            if (
                                v_z is not None
                                and v_z["p_helmet"] >= 0.58
                                and v_z["p_turban"] < 0.30
                                and v_z["p_bare"] < 0.35
                            ):
                                helmets.append({"cid": 0, "conf": round(max(z_c, v_z["p_helmet"]), 4), "xyxy": u_box})

            # In close-up/medium portraits & webcam frames (where pose detects human heads >= 16% of frame),
            # drop any stray YOLO `helmet` box that does not lie on any detected human head (e.g. a hand holding
            # turban cloth, a background shelf object, or a wall decoration).
            if candidate_pose_heads:
                max_pose_scale = max(
                    max((hb[2] - hb[0]) / max(1, W), (hb[3] - hb[1]) / max(1, H))
                    for hb, _ in candidate_pose_heads
                )
                if max_pose_scale >= 0.16 and helmets:
                    valid_helmets = []
                    for h_box in helmets:
                        hcx = 0.5 * (h_box["xyxy"][0] + h_box["xyxy"][2])
                        hcy = 0.5 * (h_box["xyxy"][1] + h_box["xyxy"][3])
                        on_any_head = any(
                            compute_box_iou(hb, h_box["xyxy"]) >= 0.15
                            or ((hb[0] <= hcx <= hb[2]) and (hb[1] <= hcy <= hb[3]))
                            for hb, _ in candidate_pose_heads
                        )
                        if on_any_head:
                            valid_helmets.append(h_box)
                    helmets = valid_helmets

            for hb, p_conf in candidate_pose_heads:
                    # Check if this pose head overlaps any existing helmet or no_helmet box
                    matched_nh = any(
                        compute_box_iou(hb, b["xyxy"]) >= 0.20
                        or _box_containment(hb, b["xyxy"]) >= 0.40
                        or _box_containment(b["xyxy"], hb) >= 0.40
                        for b in no_helmets
                    )
                    if matched_nh:
                        continue

                    overlapping_h_idx = None
                    best_h_iou = 0.0
                    for h_i, h_box in enumerate(helmets):
                        iou = compute_box_iou(hb, h_box["xyxy"])
                        # Also check if YOLO box center lies inside pose head box (e.g. YOLO boxed top dome of a turban)
                        hcx = 0.5 * (h_box["xyxy"][0] + h_box["xyxy"][2])
                        hcy = 0.5 * (h_box["xyxy"][1] + h_box["xyxy"][3])
                        center_inside = (hb[0] <= hcx <= hb[2]) and (hb[1] <= hcy <= hb[3])
                        if iou >= 0.20 or center_inside:
                            if iou >= best_h_iou:
                                best_h_iou = iou
                                overlapping_h_idx = h_i

                    v_pose = classify_head_crop(frame_bgr, hb, pad_frac=0.08)
                    if overlapping_h_idx is not None:
                        # A YOLO helmet box overlaps this person's head: double-check full pose head (crown + forehead/temples).
                        # If the verifier sees ANY non-helmet covering (turban, cap, muffler, scarf, hood) or bare head,
                        # flip the detection to `no_helmet` immediately.
                        if v_pose is not None and (
                            (v_pose["p_turban"] >= 0.38 and v_pose["p_turban"] > v_pose["p_helmet"])
                            or (v_pose["p_bare"] >= 0.55 and v_pose["p_bare"] > v_pose["p_helmet"])
                            or ((v_pose["p_turban"] + v_pose["p_bare"]) >= 0.62 and helmets[overlapping_h_idx]["conf"] < 0.78)
                        ):
                            old_h = helmets.pop(overlapping_h_idx)
                            nh_conf = round(max(old_h["conf"], v_pose["p_turban"] + v_pose["p_bare"]), 4)
                            no_helmets.append({"cid": 1, "conf": min(0.99, nh_conf), "xyxy": hb})
                            conflicts += 1
                    else:
                        # CRITICAL RULE: YOLO (`models/best.pt`) did NOT detect a construction helmet on this person's head!
                        # Pose-recovered heads (e.g. bare head on live webcam, baseball cap like c.webp, turban like
                        # Sikh_wearing_turban.jpg, or muffler/scarf covering the head) must ALWAYS be marked `1: no_helmet`
                        # and NEVER invented as a `0: helmet`!
                        head_scale = max((hb[2] - hb[0]) / max(1, W), (hb[3] - hb[1]) / max(1, H))
                        if head_scale >= 0.045:
                            nh_c = round(
                                max(
                                    0.72,
                                    (v_pose["p_turban"] + v_pose["p_bare"]) if v_pose is not None else 0.78,
                                    p_conf * 0.88,
                                ),
                                4,
                            )
                            no_helmets.append({"cid": 1, "conf": min(0.98, nh_c), "xyxy": hb})

    return helmets, no_helmets, conflicts


@dataclass
class ViolationEngine:
    """
    Multi-frame consecutive violation confirmation, episode latching, cooldown,
    timestamped photo capture, and append-only CSV logging.
    """
    config: ViolationConfig = field(default_factory=ViolationConfig)
    source_name: str = "stream"

    consecutive_no_helmet: int = 0
    consecutive_clear: int = 0
    cooldown_remaining: int = 0
    alert_banner_remaining: int = 0
    episode_active: bool = False
    session_violations: int = 0
    next_violation_id: int = 1
    last_alert_id: int = 0
    last_evidence_path: str = ""
    same_head_conflicts_resolved: int = 0
    events: list[dict] = field(default_factory=list)

    CSV_HEADERS = [
        "violation_id",
        "timestamp_iso",
        "violation_type",
        "source",
        "frame_number",
        "video_time_sec",
        "no_helmet_count",
        "helmet_count",
        "max_no_helmet_conf",
        "consecutive_frames",
        "cooldown_frames",
        "evidence_photo_path",
    ]

    def __post_init__(self):
        self.config.log_csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.config.evidence_dir.mkdir(parents=True, exist_ok=True)

        # Append-only CSV support: if file already exists, read last violation_id so new runs append cleanly
        if not self.config.log_csv_path.exists() or self.config.log_csv_path.stat().st_size == 0:
            with open(self.config.log_csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(self.CSV_HEADERS)
            self.next_violation_id = 1
        else:
            existing_rows = 0
            last_id = 0
            with open(self.config.log_csv_path, "r", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    existing_rows += 1
                    try:
                        last_id = max(last_id, int(row.get("violation_id", existing_rows)))
                    except ValueError:
                        last_id = existing_rows
            self.next_violation_id = last_id + 1

    def step(
        self,
        frame_idx: int,
        video_time_sec: float,
        n_helmet: int,
        n_no_helmet: int,
        max_nh_conf: float,
        conflicts_in_frame: int = 0,
        force_confirm: bool = False,
    ) -> bool:
        """
        Advance the state machine by one frame.
        Returns True on the exact frame a new violation is confirmed.
        When force_confirm=True (used by the 1.0-second real-time webcam timer), confirms as soon as
        1.0 second of wall-clock violation time has elapsed without artificially mutating consecutive_no_helmet.
        """
        self.same_head_conflicts_resolved += conflicts_in_frame

        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
        if self.alert_banner_remaining > 0:
            self.alert_banner_remaining -= 1

        if n_no_helmet > 0:
            self.consecutive_no_helmet += 1
            self.consecutive_clear = 0
        else:
            # On live_webcam, if a rapid head movement causes a 1-frame motion dropout (n_helmet == 0 and n_no_helmet == 0),
            # decay the streak gracefully by 1 instead of wiping it to 0; if a helmet is seen, reset to 0 immediately.
            if self.source_name == "live_webcam" and n_helmet == 0 and self.consecutive_no_helmet > 0:
                self.consecutive_no_helmet = max(0, self.consecutive_no_helmet - 1)
            else:
                self.consecutive_no_helmet = 0
            self.consecutive_clear += 1
            if self.consecutive_clear >= self.config.reset_clear_frames:
                self.episode_active = False

        triggered_now = False
        if (
            (self.consecutive_no_helmet >= self.config.confirm_frames or (force_confirm and n_no_helmet > 0))
            and not self.episode_active
            and self.cooldown_remaining == 0
        ):
            triggered_now = True
            self.episode_active = True
            self.session_violations += 1
            self.last_alert_id = self.next_violation_id
            self.next_violation_id += 1
            self.cooldown_remaining = self.config.cooldown_frames
            self.alert_banner_remaining = self.config.alert_banner_frames

        return triggered_now

    def log_violation(
        self,
        annotated_frame: np.ndarray,
        frame_idx: int,
        video_time_sec: float,
        n_helmet: int,
        n_no_helmet: int,
        max_nh_conf: float,
    ) -> dict:
        """Save timestamped evidence photo and append a row to the CSV log without overwriting."""
        now = datetime.now()
        ts_file = now.strftime("%Y%m%d_%H%M%S_%f")[:-3]
        ts_iso = now.isoformat(timespec="milliseconds")
        photo_name = f"violation_{self.last_alert_id:03d}_{ts_file}_frame{frame_idx:04d}.jpg"
        photo_path = self.config.evidence_dir / photo_name

        cv2.imwrite(str(photo_path), annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
        rel_photo = str(photo_path.relative_to(ROOT)) if photo_path.is_relative_to(ROOT) else str(photo_path)
        self.last_evidence_path = rel_photo

        event = {
            "violation_id": self.last_alert_id,
            "timestamp_iso": ts_iso,
            "violation_type": "NO_HELMET",
            "source": self.source_name,
            "frame_number": frame_idx,
            "video_time_sec": round(video_time_sec, 2),
            "no_helmet_count": n_no_helmet,
            "helmet_count": n_helmet,
            "max_no_helmet_conf": round(max_nh_conf, 4),
            "consecutive_frames": self.consecutive_no_helmet,
            "cooldown_frames": self.config.cooldown_frames,
            "evidence_photo_path": rel_photo,
        }
        self.events.append(event)

        with open(self.config.log_csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([event[col] for col in self.CSV_HEADERS])
            f.flush()

        return event
