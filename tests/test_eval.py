"""Tests src/eval.py on FAKE data: train a tiny model for a few batches, then evaluate it.

Run from the repo root:  python tests/test_eval.py [--tmp .cache/fake_eval]
"""
import argparse
import os
import shutil
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import numpy as np
import pandas as pd
import torch
import yaml

from src.eval import CONDITIONS, METRICS, NOISE_STD, corrupt, evaluate_runs
from src.train import train
from test_ham10000 import make_fake


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp", default=".cache/fake_eval")
    root = os.path.abspath(ap.parse_args().tmp)
    shutil.rmtree(root, ignore_errors=True)
    make_fake(root)

    with open("configs/default.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg.update(data_root=root, img_size=64, cache_dir=os.path.join(root, "cache"),
               split_dir=os.path.join(root, "splits"))
    cfg["train"].update(batch_size=8, epochs=1, amp=False)
    config_path = os.path.join(root, "config.yaml")
    with open(config_path, "w") as f:
        yaml.safe_dump(cfg, f)
    out = os.path.join(root, "out")

    # corruptions: same noise for the same batch, always inside [0, 1], blur really smooths
    x = torch.rand(4, 3, 32, 32)
    assert torch.equal(corrupt(x, "clean", 0), x)
    assert torch.equal(corrupt(x, "noise", 3), corrupt(x, "noise", 3))
    assert not torch.equal(corrupt(x, "noise", 3), corrupt(x, "noise", 4))
    for c in CONDITIONS:
        y = corrupt(x, c, 0)
        assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1
    assert abs((corrupt(x, "noise", 0) - x).std().item() - NOISE_STD) < 0.02
    assert corrupt(x, "blur", 0).std() < x.std()
    print("[PASS] corruptions behave as designed")

    # train two tiny models (2 seeds of resnet50), then evaluate them
    for seed in (0, 1):
        train(SimpleNamespace(model="resnet50", seed=seed, config=config_path, data_root=None, out=out,
                              epochs=None, no_amp=True, max_batches=3, stop_after=None))
    args = SimpleNamespace(models=["resnet50"], seeds=[0, 1], config=config_path, data_root=None,
                           runs_from=out, run_suffix="_smoke", checkpoint="best", out=os.path.join(out, "eval"),
                           n_boot=20, batch_size=8)
    evaluate_runs(args)

    table = pd.read_csv(os.path.join(args.out, "clean_calibration.csv"))
    assert len(table) == 2 * len(CONDITIONS)                       # 2 seeds x 3 conditions
    assert set(table["condition"]) == set(CONDITIONS)
    for m in METRICS:
        assert {m, m + "_lo", m + "_hi"} <= set(table.columns), m
        assert (table[m + "_lo"] <= table[m + "_hi"]).all(), m
    assert table[METRICS].notna().all().all()
    assert ((table["acc"] >= 0) & (table["acc"] <= 1)).all() and (table["temperature"] > 0).all()
    print("[PASS] results table has every metric with a confidence interval")

    # the saved logits reproduce the table
    saved = np.load(os.path.join(args.out, "logits", "resnet50_seed0_clean.npz"))
    first = table[(table.seed == 0) & (table.condition == "clean")].iloc[0]
    assert abs((saved["logits"].argmax(1) == saved["labels"]).mean() - first["acc"]) < 1e-9
    print("[PASS] saved logits match the table")

    # evaluating twice gives identical numbers (deterministic)
    before = table.copy()
    evaluate_runs(args)
    after = pd.read_csv(os.path.join(args.out, "clean_calibration.csv"))
    assert np.allclose(before[METRICS].to_numpy(), after[METRICS].to_numpy())
    assert np.allclose(before[[m + "_lo" for m in METRICS]].to_numpy(), after[[m + "_lo" for m in METRICS]].to_numpy())
    print("[PASS] evaluation is deterministic, including the confidence intervals")

    # a missing model is reported clearly, before any work is done
    args.seeds = [0, 5]
    try:
        evaluate_runs(args)
        raise AssertionError("should have failed")
    except FileNotFoundError as e:
        assert "seed5" in str(e)
    print("[PASS] a missing trained model gives a clear error")

    print("ALL EVAL TESTS PASSED")


if __name__ == "__main__":
    main()
