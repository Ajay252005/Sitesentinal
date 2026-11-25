#!/usr/bin/env python3
"""
Train SiteSentinel's Headgear & Turban Verifier (`models/headgear_verifier.pt`).

Why this model is needed:
1. In the Hard Hat Workers training set, large close-up boxes (>25% of frame, i.e. laptop webcam scale)
   have a 24.3 : 1 class imbalance toward `helmet` (584 helmet vs. 24 no_helmet), and zero Sikh turbans
   (dastar / pagri / patka) labelled as `no_helmet`.
2. As a result, `models/best.pt` alone:
   - Misses close-up / dynamic moving bare heads on a laptop webcam, and
   - Misclassifies rounded cloth turbans (e.g., Patiala Shahi pagg / dastar) as `0: helmet`.

This script trains a fast MobileNetV3-Small 3-class head verifier (`models/headgear_verifier.pt`, ~6 MB, <1 ms/crop):
  - Class 0: `helmet`           (rigid molded construction hard hat)
  - Class 1: `no_helmet_bare`   (bare head, hair, face, forehead, plus best.pt hard-negative false-helmet heads)
  - Class 2: `no_helmet_turban` (real Sikh dastar / pagri / turban photos across all colors + procedural pleated turbans)
Both Class 1 and Class 2 map to `1: no_helmet` (safety violation).
"""

import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tvm
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
TRAIN_IMG_DIR = ROOT / "data" / "train" / "images"
TRAIN_LBL_DIR = ROOT / "data" / "train" / "labels"
VALID_IMG_DIR = ROOT / "data" / "valid" / "images"
VALID_LBL_DIR = ROOT / "data" / "valid" / "labels"
POSE_PATH = ROOT / "models" / "yolov8n-pose.pt"
VERIFIER_OUT = ROOT / "models" / "headgear_verifier.pt"
CROP_SIZE = 128


def expand_and_crop(bgr: np.ndarray, xyxy: tuple[int, int, int, int], pad_frac: float = 0.15) -> np.ndarray | None:
    H, W = bgr.shape[:2]
    x1, y1, x2, y2 = xyxy
    bw, bh = x2 - x1, y2 - y1
    if bw < 14 or bh < 14:
        return None
    px, py = int(bw * pad_frac), int(bh * pad_frac)
    cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
    cx2, cy2 = min(W, x2 + px), min(H, y2 + py)
    if (cx2 - cx1) < 14 or (cy2 - cy1) < 14:
        return None
    crop_rgb = cv2.cvtColor(bgr[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2RGB)
    return cv2.resize(crop_rgb, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)


def synthesize_pleated_turban_on_head(head_rgb: np.ndarray, color_rgb: tuple[int, int, int]) -> np.ndarray:
    """
    Render a realistic multi-layered pleated cloth turban (dastar/pagri) over the upper cranium
    and temples of a real head crop (128x128 RGB), with diagonal cloth folds (larhs), central V-notch
    above the brow, and matte fabric shading.
    """
    out = head_rgb.copy().astype(np.float32)
    H, W = CROP_SIZE, CROP_SIZE

    # Mask covering upper dome + left/right temple wraps with a central V-shaped forehead opening
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx - W * 0.5) / (W * 0.46)
    ny = (yy - H * 0.36) / (H * 0.34)
    dome = (nx ** 2 + ny ** 2) <= 1.0

    # V-shaped forehead opening below y = 0.28H..0.62H
    v_slope = random.uniform(0.95, 1.35)
    v_apex_y = H * random.uniform(0.24, 0.33)
    in_forehead_v = (yy > v_apex_y) & (np.abs(xx - W * 0.5) < (yy - v_apex_y) * v_slope)
    below_ears = yy > H * random.uniform(0.60, 0.68)
    turban_mask = dome & (~in_forehead_v) & (~below_ears)

    if not np.any(turban_mask):
        return head_rgb

    # Diagonal cloth pleats (larhs): left side tilts +28 deg, right side tilts -28 deg
    freq = random.uniform(0.38, 0.58)
    left_side = xx < W * 0.52
    angle_l = random.uniform(0.42, 0.62)
    angle_r = random.uniform(-0.62, -0.42)
    coord_l = xx * np.sin(angle_l) + yy * np.cos(angle_l)
    coord_r = xx * np.sin(angle_r) + yy * np.cos(angle_r)
    coord = np.where(left_side, coord_l, coord_r)

    pleat_wave = 0.88 + 0.14 * np.sin(coord * freq) + 0.05 * np.cos(coord * freq * 2.1)
    # Matte 3D cylindrical fabric shading (no plastic specular glare spot)
    shade_3d = 0.82 + 0.22 * (1.0 - 0.6 * (nx ** 2)) - 0.10 * np.clip(ny, -1, 1)
    fabric_noise = np.random.normal(0.0, 3.5, size=(H, W, 1)).astype(np.float32)

    base_col = np.array(color_rgb, dtype=np.float32).reshape(1, 1, 3)
    cloth = np.clip(base_col * (pleat_wave * shade_3d)[..., None] + fabric_noise, 0, 255)

    # Soft anti-aliased blend at cloth boundary
    mask_u8 = (turban_mask.astype(np.uint8) * 255)
    alpha = cv2.GaussianBlur(mask_u8, (5, 5), 1.2).astype(np.float32)[..., None] / 255.0
    blended = out * (1.0 - alpha) + cloth * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


def shift_hue_rgb(crop_rgb: np.ndarray, hue_delta_deg: int, sat_scale: float = 1.0, val_scale: float = 1.0) -> np.ndarray:
    hsv = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + hue_delta_deg // 2) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * sat_scale, 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * val_scale, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def extract_real_turban_crops(pose_model: YOLO) -> list[np.ndarray]:
    crops = []
    search_dirs = [Path("/tmp/turban_real"), Path("/tmp/turban_test")]
    files = []
    for d in search_dirs:
        if d.exists():
            files.extend(sorted(d.glob("*")))

    for p in files:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        H, W = bgr.shape[:2]
        pr = pose_model.predict(bgr, imgsz=640, conf=0.20, verbose=False)[0]
        if pr.keypoints is not None and len(pr.boxes) > 0:
            for idx in range(len(pr.boxes)):
                kxy = pr.keypoints.xy[idx]
                kcf = pr.keypoints.conf[idx]
                face_pts = [(float(kxy[i][0]), float(kxy[i][1])) for i in range(5) if float(kcf[i]) >= 0.20 and float(kxy[i][0]) > 1]
                sh_pts = [(float(kxy[i][0]), float(kxy[i][1])) for i in (5, 6) if float(kcf[i]) >= 0.20 and float(kxy[i][0]) > 1]
                if len(face_pts) >= 2:
                    fx = [pt[0] for pt in face_pts]
                    fy = [pt[1] for pt in face_pts]
                    cx, cy = sum(fx) / len(fx), sum(fy) / len(fy)
                    span_x = max(fx) - min(fx)
                    head_h = max(span_x * 2.1, ((min(pt[1] for pt in sh_pts) - cy) * 1.9) if sh_pts else span_x * 2.3)
                    head_w = max(span_x * 1.95, head_h * 0.85)
                    # Produce both tight turban+face crop and upper-dome-only crop (matching YOLO box styles)
                    for top_mult, bot_mult in [(0.72, 0.42), (0.78, 0.15), (0.62, 0.50)]:
                        hx1 = int(max(0, cx - head_w * 0.54))
                        hx2 = int(min(W, cx + head_w * 0.54))
                        hy1 = int(max(0, min(fy) - head_h * top_mult))
                        hy2 = int(min(H, max(fy) + head_h * bot_mult))
                        c = expand_and_crop(bgr, (hx1, hy1, hx2, hy2), pad_frac=0.05)
                        if c is not None:
                            crops.append(c)
    return crops


def build_dataset(pose_model: YOLO):
    random.seed(42)
    np.random.seed(42)

    helmet_crops = []
    bare_crops = []

    train_imgs = sorted(TRAIN_IMG_DIR.glob("*.jpg"))
    random.shuffle(train_imgs)

    for img_p in train_imgs[:900]:
        lbl_p = TRAIN_LBL_DIR / f"{img_p.stem}.txt"
        if not lbl_p.exists():
            continue
        bgr = cv2.imread(str(img_p))
        if bgr is None:
            continue
        H, W = bgr.shape[:2]
        for ln in lbl_p.read_text().splitlines():
            if not ln.strip():
                continue
            cid, xc, yc, bw, bh = [float(x) for x in ln.split()]
            if bw * W < 22 or bh * H < 22:
                continue
            x1, y1 = int((xc - bw / 2) * W), int((yc - bh / 2) * H)
            x2, y2 = int((xc + bw / 2) * W), int((yc + bh / 2) * H)
            crop = expand_and_crop(bgr, (x1, y1, x2, y2), pad_frac=0.14)
            if crop is None:
                continue
            if int(cid) == 0 and len(helmet_crops) < 1400:
                helmet_crops.append(crop)
            elif int(cid) == 1 and len(bare_crops) < 1400:
                bare_crops.append(crop)

    # Also mine hard-negative no_helmet boxes from valid/train where best.pt had false helmet tendency
    yolo_det = YOLO(str(ROOT / "models" / "best.pt"))
    for img_p in train_imgs[:350]:
        lbl_p = TRAIN_LBL_DIR / f"{img_p.stem}.txt"
        bgr = cv2.imread(str(img_p))
        if bgr is None:
            continue
        H, W = bgr.shape[:2]
        gts_nh = []
        for ln in lbl_p.read_text().splitlines():
            if not ln.strip():
                continue
            c, xc, yc, bw, bh = [float(x) for x in ln.split()]
            if int(c) == 1:
                gts_nh.append((int((xc - bw / 2) * W), int((yc - bh / 2) * H), int((xc + bw / 2) * W), int((yc + bh / 2) * H)))
        if not gts_nh:
            continue
        r = yolo_det.predict(bgr, imgsz=640, conf=0.15, device="mps", verbose=False)[0]
        for b in r.boxes:
            if int(b.cls[0]) == 0:
                px1, py1, px2, py2 = [int(v) for v in b.xyxy[0].tolist()]
                for gx1, gy1, gx2, gy2 in gts_nh:
                    ix1, iy1, ix2, iy2 = max(px1, gx1), max(py1, gy1), min(px2, gx2), min(py2, gy2)
                    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                    if inter > 0:
                        c = expand_and_crop(bgr, (gx1, gy1, gx2, gy2), pad_frac=0.12)
                        if c is not None:
                            # Duplicate hard negatives 3x so verifier strongly corrects them
                            bare_crops.extend([c, cv2.flip(c, 1), c])

    # Build Class 2: Real Sikh Turban / Dastar crops + color/angle augmentations + procedural pleated turbans
    real_turban_base = extract_real_turban_crops(pose_model)
    print(f"Extracted {len(real_turban_base)} base real turban head crops from downloaded portraits.")

    turban_crops = []
    for base_c in real_turban_base:
        for h_shift in range(0, 360, 24):
            for s_sc, v_sc in [(1.0, 1.0), (0.85, 0.90), (1.1, 1.05)]:
                aug = shift_hue_rgb(base_c, h_shift, s_sc, v_sc)
                turban_crops.append(aug)
                turban_crops.append(cv2.flip(aug, 1))
        # Also add dark/black and white/cream desaturated turban variants
        gray_3 = cv2.cvtColor(cv2.cvtColor(base_c, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        turban_crops.append(np.clip(gray_3.astype(np.float32) * 0.35, 0, 255).astype(np.uint8))  # Black turban
        turban_crops.append(np.clip(gray_3.astype(np.float32) * 1.25 + 25, 0, 255).astype(np.uint8))  # White turban

    # Add procedural pleated turbans rendered on real bare heads across 12 classic turban colors
    turban_palette = [
        (230, 115, 30),  # Saffron / Orange
        (25, 75, 195),   # Royal Blue / Patiala Shahi Blue
        (175, 25, 35),   # Crimson Red
        (115, 20, 38),   # Maroon
        (22, 32, 68),    # Navy Blue
        (28, 28, 32),    # Black
        (235, 235, 230), # White
        (235, 185, 25),  # Golden Yellow
        (25, 110, 60),   # Dark Green
        (210, 65, 115),  # Pink
        (95, 45, 130),   # Purple
        (150, 115, 80),  # Khaki / Beige
    ]
    for bc in bare_crops[:450]:
        col = random.choice(turban_palette)
        tc = synthesize_pleated_turban_on_head(bc, col)
        turban_crops.append(tc)

    random.shuffle(turban_crops)
    turban_crops = turban_crops[:1500]

    print(f"Dataset built: helmet={len(helmet_crops)}, no_helmet_bare={len(bare_crops)}, no_helmet_turban={len(turban_crops)}")
    return helmet_crops, bare_crops, turban_crops


def crops_to_tensors(helmet_crops, bare_crops, turban_crops):
    X, y = [], []
    for c in helmet_crops:
        X.append(c)
        y.append(0)
    for c in bare_crops:
        X.append(c)
        y.append(1)
    for c in turban_crops:
        X.append(c)
        y.append(2)

    idx = list(range(len(X)))
    random.seed(123)
    random.shuffle(idx)
    X = [X[i] for i in idx]
    y = [y[i] for i in idx]

    split = int(len(X) * 0.88)
    return (X[:split], y[:split]), (X[split:], y[split:])


class HeadgearDataset(torch.utils.data.Dataset):
    def __init__(self, crops: list[np.ndarray], labels: list[int], train: bool = True):
        self.crops = crops
        self.labels = labels
        self.train = train
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

    def __len__(self):
        return len(self.crops)

    def __getitem__(self, i):
        img = self.crops[i].copy()
        if self.train:
            if random.random() < 0.5:
                img = cv2.flip(img, 1)
            if random.random() < 0.25:
                # Simulate dynamic webcam motion blur
                k = random.choice([3, 5, 7])
                kernel = np.zeros((k, k), dtype=np.float32)
                kernel[k // 2, :] = 1.0 / k
                img = cv2.filter2D(img, -1, kernel)
            if random.random() < 0.35:
                alpha = random.uniform(0.75, 1.25)
                beta = random.uniform(-18, 18)
                img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        arr = (img.astype(np.float32) / 255.0 - self.mean) / self.std
        tensor = torch.from_numpy(arr.transpose(2, 0, 1))
        return tensor, torch.tensor(self.labels[i], dtype=torch.long)


def build_verifier_model(num_classes: int = 3) -> nn.Module:
    model = tvm.mobilenet_v3_small(weights=tvm.MobileNet_V3_Small_Weights.DEFAULT)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def main():
    device = "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"
    pose_model = YOLO(str(POSE_PATH))
    h_crops, b_crops, t_crops = build_dataset(pose_model)
    (X_tr, y_tr), (X_val, y_val) = crops_to_tensors(h_crops, b_crops, t_crops)

    tr_loader = torch.utils.data.DataLoader(HeadgearDataset(X_tr, y_tr, train=True), batch_size=64, shuffle=True)
    val_loader = torch.utils.data.DataLoader(HeadgearDataset(X_val, y_val, train=False), batch_size=64, shuffle=False)

    model = build_verifier_model(3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    for ep in range(1, 11):
        model.train()
        tr_loss = 0.0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            opt.step()
            tr_loss += float(loss.item()) * len(yb)
        sched.step()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                preds = model(xb).argmax(dim=1)
                correct += int((preds == yb).sum().item())
                total += len(yb)
        acc = correct / max(1, total) * 100.0
        print(f"Epoch {ep:02d}/10 | train_loss={tr_loss/len(X_tr):.4f} | val_acc={acc:.2f}%")
        if acc >= best_acc:
            best_acc = acc
            model_cpu = model.to("cpu").eval()
            torch.save({
                "state_dict": model_cpu.state_dict(),
                "classes": {0: "helmet", 1: "no_helmet_bare", 2: "no_helmet_turban"},
                "crop_size": CROP_SIZE,
                "val_acc": round(best_acc, 2),
            }, str(VERIFIER_OUT))
            model.to(device)

    print(f"Saved {VERIFIER_OUT} (size={VERIFIER_OUT.stat().st_size / 1e6:.2f} MB, best_val_acc={best_acc:.2f}%)")


if __name__ == "__main__":
    main()
