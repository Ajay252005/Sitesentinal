# Checkpoint 6: Multi-Frame Violation Confirmation, Alerting & Logging Report

This document details the implementation and verification of **SiteSentinel's Violation Logic** in [`src/violation_monitor.py`](../src/violation_monitor.py) and its evaluation in [`scripts/evaluate_violation_logic.py`](../scripts/evaluate_violation_logic.py).

---

## 1. How the Violation State Machine Works

Single-frame object detector outputs in live video streams can suffer from transient 1–2 frame false alarms (caused by specular glare, motion blur, or partial occlusion) as well as duplicate frame-by-frame alert spam when a worker remains in view. SiteSentinel resolves both issues using a three-stage state machine (`ViolationTracker` in [`src/violation_monitor.py`](../src/violation_monitor.py)):

1. **Consecutive-Frame Confirmation (`--confirm-frames 8`, default `8`)**:
   - Every frame with at least one `no_helmet` detection above `--conf 0.35` increments `consecutive_no_helmet += 1`.
   - Any frame with `0` `no_helmet` detections resets `consecutive_no_helmet = 0`.
   - Transient 1–7 frame glitches never reach the threshold and are silently filtered out.
2. **Three Actions on Confirmation (`consecutive_no_helmet >= 8` and `cooldown_remaining == 0`)**:
   - **On-Screen Red Warning**: Renders an `8 px` crimson alert border around the video frame and a high-contrast red alert banner:
     `ALERT: VIOLATION #N CONFIRMED (8 CONSECUTIVE FRAMES) - PHOTO & CSV LOGGED`
   - **Timestamped Evidence Photo**: Saves the annotated frame to `logs/evidence/violation_<id>_<YYYYMMDD_HHMMSS_mmm>_frame<NNNN>.jpg`.
   - **CSV Log Entry**: Appends and immediately flushes a structured record to `logs/violations.csv`.
3. **Cooldown Suppression (`--cooldown-frames 35`, default `35` frames)**:
   - After an alert fires, `cooldown_remaining` is set to `35` frames and decrements by `1` each frame, preventing the same continuous violation from generating dozens of duplicate alerts per second.
4. **Live On-Screen Counters (HUD)**:
   - Displays `Wearing Helmet: X`, `No Helmet: Y`, `Total Violations: V`, live `FPS`, `Streak: k/8f`, and `Cooldown: cf`.

---

## 2. How to Run the Violation Monitor

```bash
# 1. Run on the 150-frame mixed helmet / no-helmet test video
python3 src/violation_monitor.py \
  --source assets/violation_test_video.mp4 \
  --confirm-frames 8 \
  --cooldown-frames 35 \
  --reset-logs \
  --save-video assets/violation_test_video_annotated.mp4

# 2. Run on live webcam with live window display
python3 src/violation_monitor.py --source 0 --confirm-frames 8 --cooldown-frames 35 --show

# 3. Re-run the full Checkpoint 6 test video builder & false-alarm benchmark
python3 scripts/evaluate_violation_logic.py
```

---

## 3. Verification on the 150-Frame Mixed Test Video (`assets/violation_test_video.mp4`)

We constructed a 150-frame (`5.0s @ 30 FPS`, `640 × 640`) test video containing 5 ground-truth segments (including compliant crews, mixed compliant + non-compliant crews, and an injected 2-frame transient false-positive glitch):

| Segment | Frames | Ground-Truth Scenario | True Sustained Violation? | Expected Alert Frame | Actual Result (`confirm=8, cooldown=35`) |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **Segment 1** | `1–30` (`30f`) | Compliant crew (all wearing helmets) | No | None | **0 alerts** (`PASS`) |
| **Segment 2** | `31–55` (`25f`) | Mixed crew (`3` with helmets, `4` bare-headed) | **Yes (#1)** | **Frame 38** (`31 + 8 - 1`) | **Alert #1 triggered on Frame 38 (`1.27s`)**; photo & CSV logged; cooldown suppressed frames `39–55` (`PASS`) |
| **Segment 3** | `56–85` (`30f`) | Compliant crew + **2-frame transient `no_helmet` glitch at Frames `68–69`** | No (`2f < 8f`) | None | **0 false alarms** — streak reached `2/8f` on Frame 69 and reset to `0/8f` on Frame 70 (`PASS`) |
| **Segment 4** | `86–115` (`30f`) | Mixed crew (`2` with helmets, `7` bare-headed) | **Yes (#2)** | **Frame 93** (`86 + 8 - 1`) | **Alert #2 triggered on Frame 93 (`3.10s`)**; photo & CSV logged (`PASS`) |
| **Segment 5** | `116–150` (`35f`) | `10f` compliant transition (`116–125`) + `25f` mixed inspection group (`5` with helmets, `1` bare-headed, `126–150`) | **Yes (#3)** | **Frame 133** (`126 + 8 - 1`) | **Alert #3 triggered on Frame 133 (`4.43s`)**; photo & CSV logged (`PASS`) |

### Saved Timestamped Evidence Photos (`logs/evidence/` & `docs/violation_evidence/`)

![3 Confirmed Violation Evidence Snapshots](violation_evidence_showcase.jpg)

### Generated CSV Log ([`docs/violations_sample.csv`](violations_sample.csv))

```csv
violation_id,timestamp_iso,source,frame_number,video_time_sec,no_helmet_count,helmet_count,max_no_helmet_conf,consecutive_frames,cooldown_frames,evidence_photo_path
1,2026-11-24T16:42:44.961,violation_test_video.mp4,38,1.27,4,3,0.6071,8,35,logs/evidence/violation_01_20261124_164244_961_frame0038.jpg
2,2026-11-24T16:42:47.144,violation_test_video.mp4,93,3.1,7,2,0.5701,8,35,logs/evidence/violation_02_20261124_164247_144_frame0093.jpg
3,2026-11-24T16:42:48.767,violation_test_video.mp4,133,4.43,1,5,0.4588,8,35,logs/evidence/violation_03_20261124_164248_767_frame0133.jpg
```

---

## 4. False Alarm Rate Measurement (100-Frame Test Stream & 150-Frame Test Video)

We measured how many alerts were **correct** vs. **wrong (false alarms)** across both a **100-frame test stream** (`80` unique compliant helmet-only test frames + `20` sustained violation frames across `2` true events) and the **150-frame test video** (`3` true events + `1` transient 2-frame glitch):

| Evaluation Benchmark | Alerting Mode | Total Alerts Fired | Correct Violation Alerts | Wrong Alerts (False Alarms) | Duplicate Spam Alerts | **False Alarm Rate (`Wrong / Total Alerts`)** | **Alert Precision (`Correct / Total`)** | **Event Recall** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **100-Frame Test Sequence** (`80` compliant + `20` violation frames) | Naive 1-Frame (`confirm=1, cooldown=0`) | `22` | `20` (frames) | **`2`** (`2.5%` per compliant frame) | `18` | **`9.09%`** | `90.91%` | `100.0%` |
| **100-Frame Test Sequence** (`80` compliant + `20` violation frames) | **SiteSentinel (`confirm=8, cooldown=15`)** | **`2`** | **`2` (events)** | **`0`** | **`0`** | **`0.00%`** | **`100.00%`** | **`100.0%` (`2/2`)** |
| **150-Frame Test Video** (`3` true events + `2f` glitch) | Naive 1-Frame (`confirm=1, cooldown=0`) | `82` | `3` (events) | **`2`** (on Segment 3 glitch) | `77` | **`2.44%`** (+ `93.9%` duplicate spam) | `3.66%` (event-level) | `100.0%` |
| **150-Frame Test Video** (`3` true events + `2f` glitch) | **SiteSentinel (`confirm=8, cooldown=35`)** | **`3`** | **`3` (events)** | **`0`** | **`0`** | **`0.00%`** | **`100.00%`** | **`100.0%` (`3/3`)** |
