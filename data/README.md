# `data/` — Dataset Configuration & Evaluation Reports

This folder contains the YOLOv8 dataset configuration, dataset statistics, and JSON evaluation outputs:

```text
data/
├── data.yaml            # YOLOv8 dataset config (nc: 2 -> 0: helmet, 1: no_helmet)
├── dataset_stats.json   # Split counts and class distribution statistics
├── train/               # 3,500 images + 3,500 labels (70%) — gitignored
├── valid/               # 1,000 images + 1,000 labels (20%) — gitignored
└── test/                #   500 images +   500 labels (10%) — gitignored
```

Raw image and label directories (`data/train/`, `data/valid/`, `data/test/`) are excluded in `.gitignore` to keep the repository lightweight. Run `python3 scripts/build_and_audit_dataset.py` or use `notebooks/SiteSentinel_Colab_Setup.ipynb` to download and build the splits.
