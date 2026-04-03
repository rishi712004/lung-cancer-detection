#!/usr/bin/env python3
"""
Robust dataset preparer for LC25000 lung subset.

Behavior:
- Auto-detects the source folder among common names.
- Expects class subfolders: lung_aca, lung_scc, lung_n
- Creates train/val/test splits (70/15/15) inside data/<chosen_name>_split
- Copies images into new split folders preserving class names.

Usage: python prepare_dataset.py
"""
import os, shutil, random
from pathlib import Path

random.seed(42)

BASE = Path(__file__).resolve().parent
data_dir = BASE / "data"

candidates = [
    data_dir / "lung_cancer_split",
    data_dir / "lung_cancer_dataset",
    data_dir / "LC25000",
    data_dir / "lung_dataset",
    data_dir
]

src = None
for c in candidates:
    if c.exists() and c.is_dir():
        # check if contains lung_aca etc
        if any((c / sub).exists() for sub in ["lung_aca", "lung_scc", "lung_n"]):
            src = c
            break

if src is None:
    print("ERROR: could not find source folder with class directories.")
    print("Searched candidates:", [str(p) for p in candidates])
    print("Please ensure your raw dataset has subfolders named: lung_aca, lung_scc, lung_n")
    raise SystemExit(1)

print("Using source folder:", src)

# Decide target split folder (follow original naming convention)
target = data_dir / "lung_cancer_split"
print("Target split folder will be:", target)

# class names expected
classes = ["lung_aca", "lung_scc", "lung_n"]
for cl in classes:
    if not (src / cl).exists():
        print(f"ERROR: expected class folder missing: {src / cl}")
        raise SystemExit(1)

# create target structure
for part in ["train", "val", "test"]:
    for cl in classes:
        (target / part / cl).mkdir(parents=True, exist_ok=True)

# gather and copy
from math import floor
for cl in classes:
    src_dir = src / cl
    imgs = [p for p in src_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg",".jpeg",".png",".tif",".tiff"}]
    imgs = sorted(imgs)
    random.shuffle(imgs)
    n = len(imgs)
    n_train = int(floor(n * 0.70))
    n_val   = int(floor(n * 0.15))
    n_test  = n - n_train - n_val
    splits = {
        "train": imgs[:n_train],
        "val": imgs[n_train:n_train+n_val],
        "test": imgs[n_train+n_val:]
    }
    print(f"{cl}: total={n}, train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}")
    # copy files
    for part, items in splits.items():
        for p in items:
            dst = target / part / cl / p.name
            if not dst.exists():
                shutil.copy2(p, dst)

print("Done. Created splits under:", target)
