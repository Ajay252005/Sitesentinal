#!/usr/bin/env python3
"""
Deploy SiteSentinel to a Hugging Face Space (Gradio SDK, CPU tier).

Uploads only the runtime files needed by the web app:
  app.py, src/{__init__,app,violation_logic,violation_monitor}.py,
  models/best.pt, models/best.onnx, models/yolov8n-pose.pt, models/headgear_verifier.pt,
  assets/samples/*.jpg, assets/violation_test_set/*.mp4,
  requirements.txt, packages.txt, and a Space README.

Prerequisites (once):
  hf auth login
  python3 scripts/export_onnx.py

Usage:
  python3 scripts/deploy_hf_space.py
  python3 scripts/deploy_hf_space.py --repo-id user/MySpace
  python3 scripts/deploy_hf_space.py --dry-run
"""

import argparse
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FILES = [
    "index.html",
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
    "models/yolov8n-pose.onnx",
    "models/headgear_verifier.pt",
    "models/headgear_verifier.onnx",
]
GLOBS = ["assets/samples/*.jpg", "assets/violation_test_set/*.mp4"]


def space_readme(github_url: str | None, sdk: str = "static") -> str:
    gh = f"\nSource code, training notebooks and full evaluation: {github_url}\n" if github_url else ""
    if sdk == "static":
        header = """---
title: SiteSentinel
emoji: 🦺
colorFrom: yellow
colorTo: red
sdk: static
pinned: false
license: agpl-3.0
short_description: Helmet / no-helmet violation detection with YOLOv8s ONNX
---"""
    else:
        import gradio
        header = f"""---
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
---"""
    return f"""{header}

# SiteSentinel — Construction Helmet Violation Monitor

Fine-tuned **YOLOv8s** (84.03% mAP@0.5 on a held-out 500-image test set) + **MobileNetV3 Headgear Verifier** (98.98% accuracy) that detects workers with and without helmets, confirms a violation after **8 consecutive frames**, and logs a timestamped photo + CSV row.
{gh}"""


def stage(github_url: str | None, sdk: str = "static") -> Path:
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
    (out / "README.md").write_text(space_readme(github_url, sdk))
    total = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"[stage] {sum(1 for f in out.rglob('*') if f.is_file())} files, {total:.1f} MB -> {out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default=None, help="<username>/<space-name> (default: <you>/SiteSentinel)")
    ap.add_argument("--github-url", default=None, help="Optional link to the GitHub repo shown on the Space card")
    ap.add_argument("--sdk", choices=["static", "gradio"], default="static", help="Space SDK (static is free on all accounts)")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    folder = stage(args.github_url, args.sdk)
    if args.dry_run:
        return

    from huggingface_hub import HfApi

    api = HfApi()
    user = api.whoami()["name"]  # raises a clear error if `hf auth login` has not been run
    repo_id = args.repo_id or f"{user}/SiteSentinel"
    api.create_repo(repo_id, repo_type="space", space_sdk=args.sdk, private=args.private, exist_ok=True)
    api.upload_folder(
        folder_path=str(folder),
        repo_id=repo_id,
        repo_type="space",
        commit_message="Deploy SiteSentinel web app",
        delete_patterns=["*.py", "src/*.py", "assets/**", "models/**"],
    )
    print(f"[deploy] https://huggingface.co/spaces/{repo_id}")
    print(f"[deploy] direct app URL: https://{repo_id.replace('/', '-').replace('_', '-').lower()}.hf.space")


if __name__ == "__main__":
    main()
