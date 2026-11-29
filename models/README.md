# `models/` — Trained Model Weights

This folder contains the trained weights used by the SiteSentinel detector and web application:

- `models/best.pt`: Fine-tuned YOLOv8s helmet / no-helmet detector weights (21.45 MB, 84.03% test mAP@0.5).
- `models/headgear_verifier.pt`: 3-class MobileNetV3-Small headgear classifier weights (5.9 MB, 98.98% validation accuracy) used to distinguish rigid safety helmets from bare heads, caps, turbans, and scarves.
- `models/yolov8n-pose.pt`: Pretrained YOLOv8n-Pose keypoint estimator (6.5 MB) used for close-up and live webcam head tracking.
- `models/best.onnx`: ONNX export of `models/best.pt` for CPU inference (generated via `python3 scripts/export_onnx.py`).
