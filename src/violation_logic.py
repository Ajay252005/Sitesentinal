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

ROOT = Path(__file__).resolve().parent.parent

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


def extract_and_clean_detections(
    result,
    conf_thresh: float = DEFAULT_CONF_THRESHOLD,
    same_head_iou_thresh: float = DEFAULT_SAME_HEAD_IOU_THRESH,
) -> tuple[list[dict], list[dict], int]:
    """Extract helmet (0) and no_helmet (1) boxes above conf_thresh and resolve same-head overlaps."""
    helmets = []
    no_helmets = []
    if result.boxes is not None:
        for box in result.boxes:
            cid = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            if conf < conf_thresh:
                continue
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            item = {"cid": cid, "conf": conf, "xyxy": (x1, y1, x2, y2)}
            if cid == 0:
                helmets.append(item)
            else:
                no_helmets.append(item)
    return deduplicate_same_person_boxes(helmets, no_helmets, same_head_iou_thresh)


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
    ) -> bool:
        """
        Advance the state machine by one frame.
        Returns True on the exact frame a new violation is confirmed.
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
            self.consecutive_no_helmet = 0
            self.consecutive_clear += 1
            if self.consecutive_clear >= self.config.reset_clear_frames:
                self.episode_active = False

        triggered_now = False
        if (
            self.consecutive_no_helmet >= self.config.confirm_frames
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
