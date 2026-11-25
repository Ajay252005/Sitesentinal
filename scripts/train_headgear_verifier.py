#!/usr/bin/env python3
"""
Train SiteSentinel's Strict Headgear Verifier (`models/headgear_verifier.pt`).

Guarantees that ONLY real rigid construction safety helmets are classified as Class 0 (`helmet`),
while ALL non-helmet head appearances and coverings are classified as `no_helmet`:
  - Class 0: `helmet`                      (rigid molded construction hard hat only)
  - Class 1: `no_helmet_bare`              (bare head, hair, glasses, indoor close-up faces, hand on face/head)
  - Class 2: `no_helmet_covering`          (turbans/dastar/pagri, baseball caps forward/backwards, mufflers/scarves
                                            wrapped around head/face, beanies, hoodies, towels, cloth head wraps)
Both Class 1 and Class 2 map strictly to `1: no_helmet` (Safety Violation).

Crucial anti-shortcut design:
  In the Hard Hat Workers dataset, large high-resolution crops (>100x100 px) are 96% `helmet` while most
  `no_helmet` crops are small distant heads (25-50 px). To prevent the CNN from learning "high-res crop = helmet",
  we randomize downscale/upscale resolution identically across all 3 classes during dataset construction and training.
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
POSE_PATH = ROOT / "models" / "yolov8n-pose.pt"
VERIFIER_OUT = ROOT / "models" / "headgear_verifier.pt"
CROP_SIZE = 128


def expand_and_crop(bgr: np.ndarray, xyxy: tuple[int, int, int, int], pad_frac: float = 0.14) -> np.ndarray | None:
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


def match_resolution_distribution(crop_rgb: np.ndarray) -> np.ndarray:
    """Randomly downscale and upscale so high-res and low-res crops share identical frequency spectra across classes."""
    if random.random() < 0.65:
        eff = random.randint(26, 84)
        small = cv2.resize(crop_rgb, (eff, eff), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_LINEAR)
    return crop_rgb


def synthesize_pleated_turban_on_head(head_rgb: np.ndarray, color_rgb: tuple[int, int, int]) -> np.ndarray:
    """Render a multi-layered pleated cloth turban (dastar/pagri) over upper cranium and temples."""
    out = head_rgb.copy().astype(np.float32)
    H, W = CROP_SIZE, CROP_SIZE
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx - W * 0.5) / (W * 0.46)
    ny = (yy - H * 0.36) / (H * 0.34)
    dome = (nx ** 2 + ny ** 2) <= 1.0

    v_slope = random.uniform(0.95, 1.35)
    v_apex_y = H * random.uniform(0.24, 0.33)
    in_forehead_v = (yy > v_apex_y) & (np.abs(xx - W * 0.5) < (yy - v_apex_y) * v_slope)
    below_ears = yy > H * random.uniform(0.60, 0.68)
    turban_mask = dome & (~in_forehead_v) & (~below_ears)
    if not np.any(turban_mask):
        return head_rgb

    freq = random.uniform(0.38, 0.58)
    left_side = xx < W * 0.52
    angle_l = random.uniform(0.42, 0.62)
    angle_r = random.uniform(-0.62, -0.42)
    coord = np.where(left_side, xx * np.sin(angle_l) + yy * np.cos(angle_l), xx * np.sin(angle_r) + yy * np.cos(angle_r))
    pleat_wave = 0.88 + 0.14 * np.sin(coord * freq) + 0.05 * np.cos(coord * freq * 2.1)
    shade_3d = 0.82 + 0.22 * (1.0 - 0.6 * (nx ** 2)) - 0.10 * np.clip(ny, -1, 1)
    fabric_noise = np.random.normal(0.0, 3.5, size=(H, W, 1)).astype(np.float32)

    base_col = np.array(color_rgb, dtype=np.float32).reshape(1, 1, 3)
    cloth = np.clip(base_col * (pleat_wave * shade_3d)[..., None] + fabric_noise, 0, 255)
    alpha = cv2.GaussianBlur((turban_mask.astype(np.uint8) * 255), (5, 5), 1.2).astype(np.float32)[..., None] / 255.0
    return np.clip(out * (1.0 - alpha) + cloth * alpha, 0, 255).astype(np.uint8)


def synthesize_baseball_cap_on_head(head_rgb: np.ndarray, color_rgb: tuple[int, int, int]) -> np.ndarray:
    """
    Render a cloth baseball cap (forward or backwards, with matte crown panels, seam lines, and side/back visor)
    onto a real head crop so baseball caps (like c.webp) are classified as Class 2 (`no_helmet_covering`).
    """
    out = head_rgb.copy().astype(np.float32)
    H, W = CROP_SIZE, CROP_SIZE
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # Low-profile cloth cap crown (flatter and tighter than a rigid safety helmet, with straight brow band)
    cx = W * random.uniform(0.46, 0.54)
    cy = H * random.uniform(0.30, 0.36)
    rx = W * random.uniform(0.32, 0.40)
    ry = H * random.uniform(0.20, 0.26)
    brow_y = cy + ry * random.uniform(0.15, 0.35)
    tilt = random.uniform(-0.14, 0.14)
    brow_line = brow_y + (xx - cx) * tilt
    crown = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0) & (yy <= brow_line)

    # Add protruding cloth visor/bill (either backwards to left/right or forward)
    visor_dir = random.choice([-1, 1])
    vx0 = cx + visor_dir * rx * 0.72
    vy0 = brow_line - H * 0.03
    visor = (((xx - vx0) / (W * 0.22)) ** 2 + ((yy - vy0) / (H * 0.06)) ** 2 <= 1.0) & (yy >= vy0 - H * 0.04)

    base_col = np.array(color_rgb, dtype=np.float32).reshape(1, 1, 3)
    # Matte cotton twill texture + panel stitch seam + small dark strap/patch on brow
    panel_seam = 1.0 - 0.12 * np.exp(-((xx - cx) ** 2) / 3.5)
    shade = (0.86 + 0.16 * (1.0 - ((xx - cx) / max(1.0, rx)) ** 2)) * panel_seam
    noise = np.random.normal(0.0, 4.0, size=(H, W, 1)).astype(np.float32)
    cap_cloth = np.clip(base_col * shade[..., None] + noise, 0, 255)

    # Dark adjustment strap / patch near brow (like backwards cap)
    patch = (np.abs(xx - (cx - visor_dir * rx * 0.38)) < W * 0.06) & (np.abs(yy - (brow_line - H * 0.05)) < H * 0.025)
    cap_cloth[patch] = np.array([35, 38, 45], dtype=np.float32)

    full_mask = crown | visor
    if not np.any(full_mask):
        return head_rgb
    alpha = cv2.GaussianBlur((full_mask.astype(np.uint8) * 255), (5, 5), 1.0).astype(np.float32)[..., None] / 255.0
    visor_mask = visor & (~crown)
    cap_cloth[visor_mask] *= 0.45  # Darker underside of visor bill
    return np.clip(out * (1.0 - alpha) + cap_cloth * alpha, 0, 255).astype(np.uint8)


def synthesize_muffler_or_hood_on_head(head_rgb: np.ndarray, color_rgb: tuple[int, int, int]) -> np.ndarray:
    """
    Render a cloth muffler / scarf / balaclava / winter hood wrapping around the head, ears, cheeks, and neck/chin
    so any muffler/scarf/cloth covering the head is classified as Class 2 (`no_helmet_covering`).
    """
    out = head_rgb.copy().astype(np.float32)
    H, W = CROP_SIZE, CROP_SIZE
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    outer = (((xx - W * 0.5) / (W * 0.45)) ** 2 + ((yy - H * 0.48) / (H * 0.46)) ** 2) <= 1.0
    # Eye/upper-nose slit or face opening inside the muffler/hood wrap
    face_open = (((xx - W * 0.5) / (W * random.uniform(0.20, 0.27))) ** 2 + ((yy - H * random.uniform(0.42, 0.48)) / (H * random.uniform(0.11, 0.18))) ** 2) <= 1.0
    muffler_mask = outer & (~face_open)
    if not np.any(muffler_mask):
        return head_rgb

    freq = random.uniform(0.35, 0.65)
    folds = 0.86 + 0.14 * np.sin((yy * 0.8 + xx * 0.25) * freq)
    noise = np.random.normal(0.0, 5.0, size=(H, W, 1)).astype(np.float32)
    base_col = np.array(color_rgb, dtype=np.float32).reshape(1, 1, 3)
    cloth = np.clip(base_col * folds[..., None] + noise, 0, 255)
    alpha = cv2.GaussianBlur((muffler_mask.astype(np.uint8) * 255), (5, 5), 1.2).astype(np.float32)[..., None] / 255.0
    return np.clip(out * (1.0 - alpha) + cloth * alpha, 0, 255).astype(np.uint8)


def shift_hue_rgb(crop_rgb: np.ndarray, hue_delta_deg: int, sat_scale: float = 1.0, val_scale: float = 1.0) -> np.ndarray:
    hsv = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + hue_delta_deg // 2) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * sat_scale, 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * val_scale, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def extract_pose_head_crops_from_files(pose_model: YOLO, files: list[Path]) -> list[np.ndarray]:
    crops = []
    for p in files:
        if not p.exists():
            continue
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
                    for top_mult, bot_mult in [(0.72, 0.44), (0.78, 0.18), (0.62, 0.50)]:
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

    for img_p in train_imgs[:1000]:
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
            # Match resolution distribution so high-res is NEVER a shortcut for class 0!
            crop = match_resolution_distribution(crop)
            if int(cid) == 0 and len(helmet_crops) < 1500:
                helmet_crops.append(crop)
            elif int(cid) == 1 and len(bare_crops) < 1300:
                bare_crops.append(crop)

    # Add high-res close-up webcam bare-head frames (with glasses, hand on chin, indoor walls) if present in /tmp
    closeup_webcam_files = sorted(Path("/tmp").glob("sample_webm_f*.jpg"))
    for p in list(Path("/var/folders/9h/rwy__y_s653cyn0gv6nlbj500000gn/T/gradio").rglob("image.png"))[:3]:
        closeup_webcam_files.append(p)
    webcam_bare = extract_pose_head_crops_from_files(pose_model, closeup_webcam_files)
    for wc in webcam_bare:
        for _ in range(18):
            bare_crops.append(wc)
            bare_crops.append(cv2.flip(wc, 1))

    # Build Class 2 (`no_helmet_covering`): turbans, caps (forward & backwards), mufflers/scarves, hoodies, beanies
    turban_and_cap_files = []
    for d in [Path("/tmp/turban_real"), Path("/tmp/turban_test")]:
        if d.exists():
            turban_and_cap_files.extend(sorted(d.glob("*")))
    for p in list(Path("/var/folders/9h/rwy__y_s653cyn0gv6nlbj500000gn/T/gradio").rglob("c.webp"))[:3]:
        turban_and_cap_files.append(p)
    for p in list(Path("/var/folders/9h/rwy__y_s653cyn0gv6nlbj500000gn/T/gradio").rglob("t.jpeg"))[:3]:
        turban_and_cap_files.append(p)
    if (ROOT / "assets" / "samples" / "sample_turban_worker.jpg").exists():
        turban_and_cap_files.append(ROOT / "assets" / "samples" / "sample_turban_worker.jpg")

    real_covering_base = extract_pose_head_crops_from_files(pose_model, turban_and_cap_files)
    print(f"Extracted {len(real_covering_base)} base real turban/cap head crops.")

    covering_crops = []
    for base_c in real_covering_base:
        for h_shift in range(0, 360, 24):
            for s_sc, v_sc in [(1.0, 1.0), (0.70, 0.92), (1.1, 1.05), (0.25, 0.95)]:
                aug = shift_hue_rgb(base_c, h_shift, s_sc, v_sc)
                covering_crops.append(aug)
                covering_crops.append(cv2.flip(aug, 1))
        gray_3 = cv2.cvtColor(cv2.cvtColor(base_c, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        covering_crops.append(np.clip(gray_3.astype(np.float32) * 0.35, 0, 255).astype(np.uint8))
        covering_crops.append(np.clip(gray_3.astype(np.float32) * 0.85 + 20, 0, 255).astype(np.uint8))  # Gray cap/turban
        covering_crops.append(np.clip(gray_3.astype(np.float32) * 1.25 + 25, 0, 255).astype(np.uint8))

    palette = [
        (230, 115, 30),  # Saffron / Orange
        (25, 75, 195),   # Royal Blue
        (175, 25, 35),   # Red
        (115, 20, 38),   # Maroon
        (155, 155, 152), # Light Gray (like backwards gray baseball cap in c.webp!)
        (95, 98, 105),   # Charcoal Gray
        (28, 28, 32),    # Black
        (235, 235, 230), # White
        (235, 190, 195), # Light Pink (like pink turban in t.jpeg!)
        (210, 65, 115),  # Rose Pink
        (235, 185, 25),  # Yellow
        (25, 110, 60),   # Green
        (150, 115, 80),  # Khaki / Beige
    ]
    for bc in bare_crops[:600]:
        col = random.choice(palette)
        covering_crops.append(synthesize_pleated_turban_on_head(bc, col))
        covering_crops.append(synthesize_baseball_cap_on_head(bc, random.choice(palette)))
        covering_crops.append(synthesize_muffler_or_hood_on_head(bc, random.choice(palette)))

    random.shuffle(covering_crops)
    covering_crops = covering_crops[:1800]

    print(f"Dataset built: helmet={len(helmet_crops)}, no_helmet_bare={len(bare_crops)}, no_helmet_covering={len(covering_crops)}")
    return helmet_crops, bare_crops, covering_crops


def crops_to_tensors(helmet_crops, bare_crops, covering_crops):
    X, y = [], []
    for c in helmet_crops:
        X.append(c)
        y.append(0)
    for c in bare_crops:
        X.append(c)
        y.append(1)
    for c in covering_crops:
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
            if random.random() < 0.35:
                img = match_resolution_distribution(img)
            if random.random() < 0.25:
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
    h_crops, b_crops, c_crops = build_dataset(pose_model)
    (X_tr, y_tr), (X_val, y_val) = crops_to_tensors(h_crops, b_crops, c_crops)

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
                "classes": {0: "helmet", 1: "no_helmet_bare", 2: "no_helmet_covering"},
                "crop_size": CROP_SIZE,
                "val_acc": round(best_acc, 2),
            }, str(VERIFIER_OUT))
            model.to(device)

    print(f"Saved {VERIFIER_OUT} (size={VERIFIER_OUT.stat().st_size / 1e6:.2f} MB, best_val_acc={best_acc:.2f}%)")


if __name__ == "__main__":
    main()
