"""Tests src/attacks.py and src/run_attacks.py.

The key test uses a LINEAR model, where the exact smallest attack is known by a formula, so we
can check that PGD succeeds just above that size and fails just below it.

Run from the repo root:  python tests/test_attacks.py [--tmp .cache/fake_attack]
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
import torch.nn as nn
import yaml

from src.attacks import check_perturbation, group_bootstrap_ci, pgd_attack, select_subset
from src.run_attacks import run_pgd
from src.train import train
from test_ham10000 import make_fake


class Linear(nn.Module):
    """logits = W x + b on flattened images. Its worst-case L-inf attack has a closed form."""
    def __init__(self, n_in, n_classes, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.fc = nn.Linear(n_in, n_classes)
        with torch.no_grad():
            self.fc.weight.copy_(torch.randn(n_classes, n_in, generator=g) * 0.05)
            self.fc.bias.zero_()

    def forward(self, x):
        return self.fc(x.flatten(1))


def test_pgd_on_linear_model():
    # Two classes, because then the loss gradient always points straight at the one rival class and
    # the exact smallest attack is  margin / ||w_y - w_other||_1.  (With more classes the cross-entropy
    # direction is a mixture of rivals, so PGD is not exactly minimal; that is why AutoAttack also
    # uses targeted attacks.)
    torch.manual_seed(0)
    model = Linear(3 * 8 * 8, 2).eval()
    x = torch.full((40, 3, 8, 8), 0.5) + (torch.rand(40, 3, 8, 8) - 0.5) * 0.2   # far from 0 and 1: no clipping
    logits = model(x)
    y = logits.argmax(1)                                                         # label = what the model says
    other = 1 - y
    rows = torch.arange(40)
    w = model.fc.weight
    smallest = (logits[rows, y] - logits[rows, other]) / (w[y] - w[other]).abs().sum(1)
    assert (smallest > 0).all()

    for factor, should_flip in [(1.05, True), (0.95, False)]:
        flipped = []
        for i in range(40):
            eps = (smallest[i] * factor).item()
            x_adv = pgd_attack(model, x[i:i + 1], y[i:i + 1], eps, steps=40)
            check_perturbation(x[i:i + 1], x_adv, eps)
            flipped.append(model(x_adv).argmax(1).item() != y[i].item())
        assert all(flipped) if should_flip else not any(flipped), (factor, flipped)
    print("[PASS] on a linear model PGD flips every image at 1.05x the exact smallest attack and none at 0.95x")


def test_pgd_properties():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv2d(3, 8, 3), nn.ReLU(), nn.Flatten(), nn.Linear(8 * 6 * 6, 4)).eval()
    x = torch.rand(32, 3, 8, 8)
    y = model(x).argmax(1)
    params_before = [p.clone() for p in model.parameters()]

    robust = []
    for eps in [0.0, 1 / 255, 4 / 255, 16 / 255, 64 / 255]:
        x_adv = pgd_attack(model, x, y, eps, steps=20, generator=torch.Generator().manual_seed(1))
        check_perturbation(x, x_adv, eps)
        robust.append((model(x_adv).argmax(1) == y).float().mean().item())
    assert robust[0] == 1.0 and robust[-1] == 0.0, robust
    assert all(a >= b for a, b in zip(robust, robust[1:])), robust    # a bigger budget never helps the defender
    assert all(torch.equal(a, b) for a, b in zip(params_before, model.parameters()))
    assert not model.training
    print(f"[PASS] robust accuracy {robust} falls as eps grows; model weights untouched")

    # deterministic with the same generator seed, and a real attack beats random noise of the same size
    a = pgd_attack(model, x, y, 8 / 255, 10, generator=torch.Generator().manual_seed(5))
    b = pgd_attack(model, x, y, 8 / 255, 10, generator=torch.Generator().manual_seed(5))
    assert torch.equal(a, b)
    noise = (x + (torch.randint(0, 2, x.shape) * 2 - 1) * 8 / 255).clamp(0, 1)
    assert (model(a).argmax(1) == y).float().mean() < (model(noise).argmax(1) == y).float().mean()
    print("[PASS] PGD is deterministic for a fixed seed and stronger than random +-eps noise")

    # more steps never hurt on average, and a model in train mode is refused
    few = (model(pgd_attack(model, x, y, 4 / 255, 1)).argmax(1) == y).float().mean()
    many = (model(pgd_attack(model, x, y, 4 / 255, 40)).argmax(1) == y).float().mean()
    assert many <= few
    try:
        pgd_attack(model.train(), x, y, 4 / 255)
        raise AssertionError("should refuse train mode")
    except AssertionError as e:
        assert "eval mode" in str(e)
    print("[PASS] more steps are at least as strong; train mode is refused")

    # check_perturbation really catches illegal images
    for bad in (x + 0.5, x - 2):
        try:
            check_perturbation(x, bad, 4 / 255)
            raise RuntimeError("should have failed")
        except AssertionError:
            pass
    print("[PASS] check_perturbation rejects illegal perturbations")


def test_subset_and_intervals():
    rng = np.random.default_rng(0)
    labels = rng.choice(7, size=2000, p=[.03, .05, .1, .02, .1, .67, .03])
    correct = rng.random((3, 2000)) < 0.9
    idx = select_subset(correct, labels, 300, seed=0)
    assert len(idx) == 300 and len(set(idx)) == 300 and correct[:, idx].all()
    counts = np.bincount(labels[idx], minlength=7)
    assert counts.max() - counts.min() > 0 and counts.min() >= 20          # rare classes are well represented
    assert (select_subset(correct, labels, 300, seed=0) == idx).all()      # deterministic
    assert not (select_subset(correct, labels, 300, seed=1) == idx).all()  # seed changes the random pick
    few = select_subset(correct, labels, 5000, seed=0)                      # more wanted than available
    assert len(few) == correct.all(axis=0).sum()
    equal = select_subset(np.ones((1, 700), bool), np.repeat(np.arange(7), 100), 70)
    assert (np.bincount(np.repeat(np.arange(7), 100)[equal]) == 10).all()
    print(f"[PASS] subset selection: right size, all correct, near-even classes {counts.tolist()}, deterministic")

    values = np.array([1.0] * 80 + [0.0] * 20)
    groups = np.arange(100)
    lo, hi = group_bootstrap_ci(values, groups, 500)
    assert lo < 0.8 < hi and hi - lo < 0.2
    paired = np.repeat(np.arange(50), 2)                                    # 2 images per lesion: wider interval
    lo2, hi2 = group_bootstrap_ci(np.repeat(np.array([1.0] * 40 + [0.0] * 10), 2), paired, 500)
    assert (hi2 - lo2) > (hi - lo) * 0.9
    print("[PASS] bootstrap interval brackets the mean and resamples whole lesions")


def test_pipeline(root):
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
    for seed in (0, 1):
        train(SimpleNamespace(model="resnet50", seed=seed, config=config_path, data_root=None, out=out,
                              epochs=None, no_amp=True, max_batches=3, stop_after=None))

    def args(**extra):
        base = dict(models=["resnet50"], seeds=[0, 1], config=config_path, data_root=None, runs_from=out,
                    run_suffix="_smoke", checkpoint="best", out=os.path.join(out, "attacks"),
                    eps=[1.0, 8.0], steps=3, subset_size=3, batch_size=4, n_boot=20)
        base.update(extra)
        return SimpleNamespace(**base)

    run_pgd(args())
    table = pd.read_csv(os.path.join(out, "attacks", "pgd_results.csv"))
    assert len(table) == 2 * 3                                          # 2 seeds x (eps 0, 1, 8)
    assert (table[table.eps_255 == 0]["robust_acc"] == table[table.eps_255 == 0]["clean_acc_on_subset"]).all()
    seed0 = table[table.seed == 0].sort_values("eps_255")
    assert seed0["clean_acc_on_subset"].iloc[0] == 1.0                  # the subset is correct for seed 0
    assert (np.diff(seed0["robust_acc"].to_numpy()) <= 1e-9).all()
    subset = pd.read_csv(os.path.join(out, "attacks", "attack_subset.csv"))
    assert len(subset) == 3 and list(subset.columns) == ["test_index", "label", "lesion_id"]
    print("[PASS] pipeline writes the subset and a results table; seed-0 subset accuracy is 100%")

    # a second run does nothing new (resumable) and keeps the same subset
    before = table.copy()
    run_pgd(args())
    after = pd.read_csv(os.path.join(out, "attacks", "pgd_results.csv"))
    assert before.equals(after)
    assert pd.read_csv(os.path.join(out, "attacks", "attack_subset.csv")).equals(subset)
    print("[PASS] finished work is skipped and the subset stays fixed")

    try:
        run_pgd(args(seeds=[0, 7]))
        raise AssertionError("should have failed")
    except FileNotFoundError as e:
        assert "seed7" in str(e)
    print("[PASS] a missing trained model gives a clear error")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp", default=".cache/fake_attack")
    root = os.path.abspath(ap.parse_args().tmp)
    test_pgd_on_linear_model()
    test_pgd_properties()
    test_subset_and_intervals()
    test_pipeline(root)
    print("ALL ATTACK TESTS PASSED")


if __name__ == "__main__":
    main()
