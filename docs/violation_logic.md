# Multi-Frame Violation Logic & Evaluation

This document describes the design and evaluation of SiteSentinel's temporal violation confirmation, cooldown latching, evidence snapshot capture, and CSV logging system:
- **Core State Machine:** [`src/violation_logic.py`](../src/violation_logic.py) (thresholds, same-head IoU deduplication, headgear verification, consecutive-frame counter, photo capture, and CSV logging).
- **CLI Runner:** [`src/violation_monitor.py`](../src/violation_monitor.py).
- **Evaluation Script:** [`scripts/evaluate_violation_logic.py`](../scripts/evaluate_violation_logic.py).

---

## 1. 5-Video Test Suite (100 Seconds Total)

We tested the violation state machine on five 20-second videos (`assets/violation_test_set/video1..video5.mp4`, 200 frames each at 10 FPS) covering typical site scenarios:

| Video | File (`assets/violation_test_set/`) | Duration | Scenario | Ground Truth | System Output (`confirm=8, cooldown=45, conf=0.35`) |
| :---: | :--- | :---: | :--- | :--- | :--- |
| **1** | `video1_all_helmets.mp4` | 20.0s | All workers wearing helmets (includes a 1-frame glare flicker at 0:09.0). | 0 violations | **0 alerts** (flicker reached 1/8 frames and reset) |
| **2** | `video2_single_long_violation.mp4` | 20.0s | Workers without helmets continuously from 0:03.0 to 0:18.0. | 1 violation (~0:03.8) | **1 alert at 0:03.8 (Frame 38)**; episode latch suppressed duplicate alerts |
| **3** | `video3_takeoff_and_puton.mp4` | 20.0s | Helmet off (0:02-0:08), back on (0:08-0:13), and off again (0:13-0:19). | 2 violations (~0:02.8, ~0:13.8) | **2 alerts at 0:02.8 (Frame 28) and 0:13.8 (Frame 138)** |
| **4** | `video4_multi_person_mixed.mp4` | 20.0s | Mixed group (some with helmets, some bare-headed across two intervals). | 2 violations (~0:02.8, ~0:13.8) | **2 alerts at 0:02.8 (Frame 28) and 0:13.8 (Frame 138)** |
| **5** | `video5_quick_walkpast.mp4` | 20.0s | Compliant crew with a bare-headed person walking past briefly (6 frames = 0.6s). | 0 sustained violations | **0 alerts** (streak reached 6/8 frames and reset on exit) |
| **Total** | **5 Videos (1,000 frames)** | **100.0s** | **5 test scenarios** | **5 violations** | **5 true alerts, 0 missed, 0 false alarms** |

---

## 2. Confirmation Threshold Ablation (1 vs. 5 vs. 8 vs. 15 Frames)

Since confirmation is counted in frames, the time window scales with frame rate (`Duration = confirm_frames / FPS`):

| Threshold (`confirm_frames`) | Window @ 30 FPS | Window @ 10 FPS | `--conf` | True Alerts (/ 5) | Missed | False Alarms | Recall | Precision | False Alarms / Min | Notes |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1 frame** | 0.03s | 0.10s | 0.35 | 5 | 0 | 2 | 100.0% | 71.43% | 1.20 / min | Triggers on 1-frame flicker (Video 1) and brief walk-past (Video 5). |
| **5 frames** | 0.17s | 0.50s | 0.35 | 5 | 0 | 1 | 100.0% | 83.33% | 0.60 / min | Filters 1-frame flicker, but triggers on the 6-frame walk-past (Video 5). |
| **8 frames (Default)** | **0.27s** | **0.80s** | **0.35** | **5** | **0** | **0** | **100.0%** | **100.0%** | **0.00 / min** | **Catches all 5 sustained violations with 0 false alarms.** |
| **15 frames** | 0.50s | 1.50s | 0.35 | 5 | 0 | 0 | 100.0% | 100.0% | 0.00 / min | Zero false alarms, but doubles latency (1.5s at 10 FPS). |

---

## 3. Evidence Snapshots & CSV Logging

- **1-to-1 Consistency:** Each confirmed violation saves an annotated JPEG in `violations/` and appends one row to `logs/violations.csv`.
- **Append-Only Persistence:** `ViolationEngine` reads the highest existing `violation_id` from `logs/violations.csv` on startup and appends new rows without overwriting previous sessions.

![Confirmed Violation Evidence Photos](violation_evidence_showcase.jpg)

### Sample CSV Output ([`docs/violations_sample.csv`](violations_sample.csv))

```csv
violation_id,timestamp_iso,violation_type,source,frame_number,video_time_sec,no_helmet_count,helmet_count,max_no_helmet_conf,consecutive_frames,cooldown_frames,evidence_photo_path
1,2026-11-24T16:56:13.450,NO_HELMET,video2_single_long_violation.mp4,38,3.8,2,5,0.4873,8,45,violations/violation_001_20261124_165613_450_frame0038.jpg
2,2026-11-24T16:56:20.945,NO_HELMET,video3_takeoff_and_puton.mp4,28,2.8,1,5,0.4598,8,45,violations/violation_002_20261124_165620_945_frame0028.jpg
3,2026-11-24T16:56:25.029,NO_HELMET,video3_takeoff_and_puton.mp4,138,13.8,2,3,0.6504,8,45,violations/violation_003_20261124_165625_029_frame0138.jpg
4,2026-11-24T16:56:28.439,NO_HELMET,video4_multi_person_mixed.mp4,28,2.8,3,3,0.6274,8,45,violations/violation_004_20261124_165628_439_frame0028.jpg
5,2026-11-24T16:56:32.862,NO_HELMET,video4_multi_person_mixed.mp4,138,13.8,3,2,0.6496,8,45,violations/violation_005_20261124_165632_862_frame0138.jpg
```

---

## 4. Edge Cases & Limitations

| Edge Case | System Behavior | Notes |
| :--- | :--- | :--- |
| **Soft cap, hood, turban, or scarf instead of a hard hat** | Flagged as `no_helmet` (red) by YOLOv8s + the 3-class MobileNetV3 headgear verifier. | Soft head coverings are treated as non-compliant. |
| **Partial head occlusion (hand or pipe)** | Detected when >= 40% of the head is visible; heavy occlusion (> 60%) can pause the consecutive-frame streak. | Documented in limitations. |
| **Person leaves frame and re-enters later** | Once the scene has 0 `no_helmet` boxes for 4 clear frames and the 45-frame cooldown expires, a subsequent appearance is logged as a new episode. | Frame-level episode tracking does not perform cross-camera person re-ID. |
| **Overlapping `helmet` and `no_helmet` boxes on the same head** | `deduplicate_same_person_boxes()` resolves overlaps with IoU >= 0.45 by keeping only the higher-confidence prediction. | Prevents conflicting labels on a single head. |
