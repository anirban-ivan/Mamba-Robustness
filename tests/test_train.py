"""Tests src/train.py on FAKE data (CPU, 64px, a few batches): training, resume, skip-when-done.

Run from the repo root:  python tests/test_train.py [--tmp .cache/fake_train]
VMamba is not tested here (it needs the compiled kernel, so it is checked on Kaggle).
"""
import argparse
import csv
import json
import os
import shutil
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))   # repo root, for `src`
sys.path.insert(0, HERE)                    # tests folder, for the fake-data maker

import torch
import yaml

from src.models import build_model, head_parameters
from src.train import train
from test_ham10000 import make_fake


def run_args(model, config_path, out, **extra):
    base = dict(model=model, seed=0, config=config_path, data_root=None, out=out, epochs=None,
                no_amp=True, max_batches=3, stop_after=None)
    base.update(extra)
    return SimpleNamespace(**base)


def count_rows(path):
    with open(path) as f:
        return len(list(csv.DictReader(f)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp", default=".cache/fake_train")
    root = os.path.abspath(ap.parse_args().tmp)
    shutil.rmtree(root, ignore_errors=True)
    make_fake(root)

    # a small config: fake data, 64px, batch 8, 2 epochs, no mixed precision
    with open("configs/default.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg.update(data_root=root, img_size=64, cache_dir=os.path.join(root, "cache"),
               split_dir=os.path.join(root, "splits"))
    cfg["train"].update(batch_size=8, epochs=2, amp=False)
    config_path = os.path.join(root, "config.yaml")
    with open(config_path, "w") as f:
        yaml.safe_dump(cfg, f)
    out = os.path.join(root, "out")

    # head parameters are found, and they are only a small part of the model
    for name in ("resnet50", "vit_small"):
        model = build_model(name, cfg["models"], 7, 64, pretrained=False)
        head = head_parameters(model)
        total = sum(p.numel() for p in model.parameters())
        assert 0 < sum(p.numel() for p in head) < total / 10, name
    print("[PASS] head parameters found for resnet50 and vit_small")

    # 1) stop after the first epoch: a resumable checkpoint exists, the run is not marked finished
    run = os.path.join(out, "runs", "resnet50_seed0_smoke")
    ckpt = os.path.join(out, "checkpoints", "resnet50_seed0_smoke")
    train(run_args("resnet50", config_path, out, stop_after=1))
    assert os.path.exists(os.path.join(ckpt, "last.pt"))
    assert not os.path.exists(os.path.join(run, "metrics.json"))
    assert count_rows(os.path.join(run, "log.csv")) == 1
    print("[PASS] stopped after epoch 1 with a resumable checkpoint")

    # 2) run again: it continues with epoch 2 and finishes
    train(run_args("resnet50", config_path, out))
    assert os.path.exists(os.path.join(run, "metrics.json"))
    assert os.path.exists(os.path.join(ckpt, "final.pt")) and os.path.exists(os.path.join(ckpt, "best.pt"))
    assert not os.path.exists(os.path.join(ckpt, "last.pt"))
    assert count_rows(os.path.join(run, "log.csv")) == 2
    print("[PASS] resumed, finished, wrote best.pt, final.pt and metrics.json")

    # best.pt belongs to the epoch with the lowest validation loss, even across a resume
    with open(os.path.join(run, "log.csv")) as f:
        rows = list(csv.DictReader(f))
    losses = [float(r["val_loss"]) for r in rows]
    with open(os.path.join(run, "metrics.json")) as f:
        metrics = json.load(f)
    assert metrics["best_epoch"] == losses.index(min(losses)) + 1, (metrics["best_epoch"], losses)
    assert abs(metrics["best_val_loss"] - min(losses)) < 1e-9
    best_state = torch.load(os.path.join(ckpt, "best.pt"), map_location="cpu")
    final_state = torch.load(os.path.join(ckpt, "final.pt"), map_location="cpu")
    same = all(torch.equal(best_state[k], final_state[k]) for k in best_state)
    assert same == (metrics["best_epoch"] == 2)    # identical only if the last epoch was the best
    print(f"[PASS] best.pt is epoch {metrics['best_epoch']}, the lowest validation loss {min(losses):.4f}")

    # 3) run again: a finished run is skipped (nothing is added to the log)
    train(run_args("resnet50", config_path, out))
    assert count_rows(os.path.join(run, "log.csv")) == 2
    print("[PASS] a finished run is skipped")

    # 4) the other timm model trains end to end too
    train(run_args("vit_small", config_path, out, epochs=1))
    assert os.path.exists(os.path.join(out, "runs", "vit_small_seed0_smoke", "metrics.json"))
    print("[PASS] vit_small trains end to end")

    print("ALL TRAINING TESTS PASSED")


if __name__ == "__main__":
    main()
