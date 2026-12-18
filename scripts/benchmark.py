"""How fast is each model? Needed to plan epochs, seeds and attack time.

Run from the repo root on a GPU:  python scripts/benchmark.py [--models resnet50 vit_small vmamba_t]

For each model it measures
  1. a training step (forward + backward + optimizer), with mixed precision and in fp32,
  2. an attack step (forward + backward with respect to the INPUT, fp32, eval mode),
     which is what PGD and AutoAttack repeat many times.
It uses random images, so no dataset is needed. Results: printed table + results/benchmark.json.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
import yaml

from src.models import build_model
from src.train import make_optimizer
from src.utils import log_environment, save_json

WARMUP_STEPS = 3     # the first steps are slow (GPU warm-up), so they are not timed
TIMED_STEPS = 10
BATCH_SIZES = [64, 32, 16]   # try the config's batch size first, then smaller if memory runs out
N_TRAIN_IMAGES = 7015        # HAM10000 train split
PGD_IMAGES, PGD_STEPS, PGD_EPS = 500, 40, 5   # attack-cost estimate: 500 images, 40 steps, 5 epsilons


def time_steps(step_fn):
    for _ in range(WARMUP_STEPS):
        step_fn()
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(TIMED_STEPS):
        step_fn()
    torch.cuda.synchronize()
    return (time.time() - start) / TIMED_STEPS


def train_step_speed(model, cfg, batch_size, amp):
    optimizer = make_optimizer(model, cfg["train"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    x = torch.rand(batch_size, 3, cfg["img_size"], cfg["img_size"], device="cuda")
    y = torch.randint(0, 7, (batch_size,), device="cuda")

    def step():
        model.train()
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            loss = F.cross_entropy(model(x), y)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    return batch_size / time_steps(step)  # images per second


def attack_step_speed(model, cfg, batch_size):
    model.eval()
    x = torch.rand(batch_size, 3, cfg["img_size"], cfg["img_size"], device="cuda", requires_grad=True)
    y = torch.randint(0, 7, (batch_size,), device="cuda")

    def step():
        x.grad = None
        F.cross_entropy(model(x), y).backward()

    return batch_size / time_steps(step)


def measure(model_name, cfg, n_classes):
    """Returns a dict of results for one model; tries smaller batch sizes if the GPU runs out of memory."""
    result = {}
    for batch_size in BATCH_SIZES:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            model = build_model(model_name, cfg["models"], n_classes, cfg["img_size"],
                                pretrained=False, cache_dir=cfg["cache_dir"]).cuda()
            result["batch_size"] = batch_size
            result["train_img_per_s_amp"] = train_step_speed(model, cfg, batch_size, amp=True)
            result["train_img_per_s_fp32"] = train_step_speed(model, cfg, batch_size, amp=False)
            result["attack_img_per_s_fp32"] = attack_step_speed(model, cfg, batch_size)
            result["peak_memory_gb"] = torch.cuda.max_memory_allocated() / 1e9
            break
        except torch.cuda.OutOfMemoryError:
            print(f"  {model_name}: out of memory at batch size {batch_size}, trying smaller")
            result = {}
            model = None
    if not result:
        return {"error": "out of memory at every batch size tried"}
    result["epoch_minutes_amp"] = N_TRAIN_IMAGES / result["train_img_per_s_amp"] / 60
    result["epoch_minutes_fp32"] = N_TRAIN_IMAGES / result["train_img_per_s_fp32"] / 60
    # the attack cost counts only forward+backward passes; AutoAttack's APGD-T needs more
    result["pgd_minutes_estimate"] = PGD_IMAGES * PGD_STEPS * PGD_EPS / result["attack_img_per_s_fp32"] / 60
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--models", nargs="+", default=["resnet50", "vit_small", "vmamba_t"])
    ap.add_argument("--out", default="results/benchmark.json")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    assert torch.cuda.is_available(), "the benchmark needs a GPU"

    results = {}
    for name in args.models:
        print(f"--- {name}")
        try:
            results[name] = measure(name, cfg, n_classes=7)
        except Exception as e:  # report and keep going, e.g. if VMamba's kernel is not built
            results[name] = {"error": repr(e)}
        for key, value in results[name].items():
            print(f"  {key}: {value:.2f}" if isinstance(value, float) else f"  {key}: {value}")

    save_json({"gpu": torch.cuda.get_device_name(0), "env": log_environment(), "results": results}, args.out)
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
