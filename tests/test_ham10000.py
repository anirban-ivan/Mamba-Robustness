"""Tests the HAM10000 loader on a small FAKE dataset with the real layout.

Run from the repo root:  python tests/test_ham10000.py [--tmp .cache/fake_ham]
(No real data needed; checks split logic, leakage, shapes, caching, determinism.)
"""
import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.data import (HAM_CLASSES, get_loader, get_split, prepare_ham10000, split_report)


def make_fake(root: str, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    for part in ("HAM10000_images_part_1", "HAM10000_images_part_2"):
        os.makedirs(os.path.join(root, part), exist_ok=True)
    rows, n = [], 0
    for c in HAM_CLASSES:
        for l in range(60 if c == "nv" else 14):
            lesion = f"HAM_{c}_{l:04d}"
            for _ in range(int(rng.integers(1, 4))):  # 1-3 images per lesion
                iid = f"ISIC_{n:07d}"
                part = "HAM10000_images_part_1" if n % 2 == 0 else "HAM10000_images_part_2"
                arr = rng.integers(0, 256, (450, 600, 3), dtype=np.uint8)  # 600x450 like HAM
                Image.fromarray(arr).save(os.path.join(root, part, iid + ".jpg"))
                rows.append({"lesion_id": lesion, "image_id": iid, "dx": c, "dx_type": "histo",
                             "age": 50.0, "sex": "male", "localization": "back"})
                n += 1
    pd.DataFrame(rows).to_csv(os.path.join(root, "HAM10000_metadata.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp", default=".cache/fake_ham")
    args = ap.parse_args()
    root = os.path.abspath(args.tmp)
    shutil.rmtree(root, ignore_errors=True)
    make_fake(root)
    size = 64
    cfg = {"dataset": "ham10000", "img_size": size, "data_root": root, "seed": 0,
           "cache_dir": os.path.join(root, "cache"), "split_dir": os.path.join(root, "splits"),
           "split_seed": 0}

    meta, images = prepare_ham10000(root, size, cfg["cache_dir"], cfg["split_dir"], 0)
    rep = split_report(meta)
    print("split report:", rep["n_images"], "lesions:", rep["n_lesions"])
    assert rep["lesions_in_more_than_one_split"] == 0, "lesion leakage"
    assert sum(rep["n_images"].values()) == len(meta)
    for s in ("train", "val", "test"):
        assert all(v > 0 for v in rep["class_counts"][s].values()), f"empty class in {s}"
    assert images.shape == (len(meta), 3, size, size) and images.dtype == torch.uint8

    # deterministic: same seed -> same split; different seed -> different split
    meta2, _ = prepare_ham10000(root, size, cfg["cache_dir"], cfg["split_dir"], 0)
    assert (meta["split"].values == meta2["split"].values).all()
    from src.data import make_lesion_split
    other = make_lesion_split(pd.read_csv(os.path.join(root, "HAM10000_metadata.csv")), seed=1)
    assert (other["split"].values != meta["split"].values).any()

    # cache is reused (file exists, second call fast path returns identical data)
    assert os.path.exists(os.path.join(cfg["cache_dir"], f"ham10000_{size}.npy"))
    _, images2 = prepare_ham10000(root, size, cfg["cache_dir"], cfg["split_dir"], 0)
    assert torch.equal(images, images2)

    # loaders: shape, range, dtype, label range, train aug only on train
    for s in ("train", "val", "test"):
        ds = get_split(cfg, s)
        assert len(ds) == rep["n_images"][s]
    loader = get_loader(cfg, "train", batch_size=8)
    x, y = next(iter(loader))
    assert x.shape == (8, 3, size, size) and x.dtype == torch.float32
    assert 0.0 <= x.min() and x.max() <= 1.0
    assert y.dtype == torch.long and 0 <= y.min() and y.max() < len(HAM_CLASSES)
    val_ds = get_split(cfg, "val")
    assert torch.equal(val_ds[0][0], val_ds[0][0]), "val/test must be deterministic (no aug)"

    # labels match the metadata diagnosis of the same image
    test_meta = meta[meta["split"] == "test"].reset_index(drop=True)
    test_ds = get_split(cfg, "test")
    assert HAM_CLASSES[test_ds[0][1]] == test_meta.loc[0, "dx"]
    print("ALL HAM10000 LOADER TESTS PASSED")


if __name__ == "__main__":
    main()
