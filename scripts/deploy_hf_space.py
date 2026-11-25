#!/usr/bin/env python3
"""
Checkpoint 8 — Deploy SiteSentinel to a Hugging Face Space (Gradio SDK, free CPU hardware).

Only the files the app needs are uploaded (no dataset, no training runs):
  app.py, src/{__init__,app,violation_logic,violation_monitor}.py,
  models/best.pt + models/best.onnx, assets/samples/*.jpg, assets/violation_test_set/*.mp4,
  requirements.txt (headless OpenCV + CPU torch), packages.txt, and a Space README with the YAML config block.

Prerequisites (once):
  hf auth login                      # paste a token with "write" access from https://huggingface.co/settings/tokens
  python3 scripts/export_onnx.py     # creates models/best.onnx

Usage:
  python3 scripts/deploy_hf_space.py                         # -> https://huggingface.co/spaces/<your-username>/SiteSentinel
  python3 scripts/deploy_hf_space.py --repo-id user/MySpace
  python3 scripts/deploy_hf_space.py --dry-run               # only build the staging folder
"""

import argparse
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FILES = [
    "app.py",
    "requirements.txt",
    "packages.txt",
    "src/__init__.py",
    "src/app.py",
    "src/violation_logic.py",
    "src/violation_monitor.py",
    "models/best.pt",
    "models/best.onnx",
    "models/yolov8n-pose.pt",
    "models/headgear_verifier.pt",
]
GLOBS = ["assets/samples/*.jpg", "assets/violation_test_set/*.mp4"]


def space_readme(github_url: str | None) -> str:
    import gradio

    gh = f"\nSource code, training notebooks and full evaluation: {github_url}\n" if github_url else ""
    return f"""---
title: SiteSentinel
emoji: 🦺
colorFrom: yellow
colorTo: red
sdk: gradio
sdk_version: {gradio.__version__}
python_version: "3.11"
app_file: app.py
pinned: false
license: agpl-3.0
short_description: Helmet / no-helmet violation detection with YOLOv8
---

# SiteSentinel — Construction Helmet Violation Monitor

Fine-tuned **YOLOv8s** (84.03% mAP@0.5 on a held-out 500-image test set) that detects workers with and
without helmets, confirms a violation only after **8 consecutive frames**, and logs a timestamped photo + CSV row.

**How to use:** open the **Video Upload** tab, click one of the sample videos, then *Process Video*.
This Space runs on the free 2-vCPU tier with ONNX Runtime, so expect a few FPS rather than real-time GPU speed.
Video upload is the reliable mode; live webcam is a bonus and depends on browser permissions and network latency.
{gh}"""


def stage(github_url: str | None) -> Path:
    out = Path(tempfile.mkdtemp(prefix="sitesentinel_space_"))
    missing = []
    paths = [ROOT / f for f in FILES]
    for g in GLOBS:
        paths += sorted(ROOT.glob(g))
    for p in paths:
        if not p.exists():
            missing.append(str(p.relative_to(ROOT)))
            continue
        dst = out / p.relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
    if missing:
        raise SystemExit(f"Missing files (run scripts/export_onnx.py?): {missing}")
    (out / "README.md").write_text(space_readme(github_url))
    total = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"[stage] {sum(1 for f in out.rglob('*') if f.is_file())} files, {total:.1f} MB -> {out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default=None, help="<username>/<space-name> (default: <you>/SiteSentinel)")
    ap.add_argument("--github-url", default=None, help="Optional link to the GitHub repo shown on the Space card")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    folder = stage(args.github_url)
    if args.dry_run:
        return

    from huggingface_hub import HfApi

    api = HfApi()
    user = api.whoami()["name"]  # raises a clear error if `hf auth login` has not been run
    repo_id = args.repo_id or f"{user}/SiteSentinel"
    api.create_repo(repo_id, repo_type="space", space_sdk="gradio", private=args.private, exist_ok=True)
    api.upload_folder(
        folder_path=str(folder),
        repo_id=repo_id,
        repo_type="space",
        commit_message="Deploy SiteSentinel (Checkpoint 8)",
        delete_patterns=["*.py", "src/*.py", "assets/**", "models/**"],
    )
    print(f"[deploy] https://huggingface.co/spaces/{repo_id}")
    print(f"[deploy] direct app URL: https://{repo_id.replace('/', '-').replace('_', '-').lower()}.hf.space")


if __name__ == "__main__":
    main()
