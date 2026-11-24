# `data/` — Dataset Directory

This folder holds the YOLOv8 object detection dataset configuration and split directories:

```text
data/
├── data.yaml            # YOLOv8 dataset config (nc: 2 -> 0: helmet, 1: no_helmet)
├── dataset_stats.json   # Automated 10-point audit statistics
├── train/               # 3,500 images + 3,500 labels (70%) — gitignored
├── valid/               # 1,000 images + 1,000 labels (20%) — gitignored
└── test/                #   500 images +   500 labels (10%) — gitignored
```

Raw image and label folders (`data/train/`, `data/valid/`, `data/test/`) are excluded in `.gitignore` to keep the Git repository lightweight. Run `python3 scripts/build_and_audit_dataset.py` or use `notebooks/SiteSentinel_Colab_Setup.ipynb` in Google Colab to populate and verify the splits.
