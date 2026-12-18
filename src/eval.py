"""Clean performance and calibration of the trained models (attacks come in a later stage).

    python -m src.eval --models resnet50 vit_small vmamba_t --seeds 0 1 2

For every trained run (model + seed) and every condition (clean test images, with added noise,
blurred) it computes accuracy, balanced accuracy, macro AUC, NLL and ECE (15 bins), plus NLL and
ECE after temperature scaling. Each number comes with a 95% bootstrap confidence interval.

Written to --out (default results/eval):
    clean_calibration.csv           one row per (model, seed, condition)
    logits/<run>_<condition>.npz    test logits + labels, so plots need no GPU
    logits/<run>_val.npz            validation logits (used to fit the temperature)
    env.json                        package versions and GPU
Everything runs in fp32 and eval mode, like the attacks will.
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
import yaml
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from .calibration import ece, fit_temperature, nll, softmax
from .data import dataset_info, get_group_ids, get_loader
from .models import build_model
from .utils import log_environment, save_json, seed_everything

CONDITIONS = ["clean", "noise", "blur"]
# Two mild corruptions as a simple distribution-shift proxy. The strengths were fixed before
# looking at any results and are the same for every model.
NOISE_STD = 0.05      # Gaussian noise added to pixels in [0, 1]
BLUR_SIGMA = 1.5      # Gaussian blur, in pixels (kernel size 9)
METRICS = ["acc", "bal_acc", "auc", "nll", "ece", "nll_ts", "ece_ts"]   # *_ts = after temperature scaling


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["resnet50", "vit_small", "vmamba_t"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--runs-from", default="results", help="folder that contains checkpoints/")
    ap.add_argument("--run-suffix", default="", help="e.g. _smoke, for the fast test runs")
    ap.add_argument("--checkpoint", default="best", choices=["best", "final"],
                    help="best = epoch with lowest validation loss (main result); final = last epoch")
    ap.add_argument("--out", default="results/eval")
    ap.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples")
    ap.add_argument("--batch-size", type=int, default=64)
    return ap.parse_args()


def corrupt(x, condition, batch_index):
    """Apply a condition to a batch of [0, 1] images (on the CPU)."""
    if condition == "clean":
        return x
    if condition == "noise":
        g = torch.Generator().manual_seed(1000 + batch_index)   # same noise for every model
        return (x + torch.randn(x.shape, generator=g) * NOISE_STD).clamp(0, 1)
    if condition == "blur":
        return TF.gaussian_blur(x, kernel_size=9, sigma=BLUR_SIGMA).clamp(0, 1)
    raise ValueError(condition)


@torch.no_grad()
def get_logits(model, loader, device, condition):
    outputs, labels = [], []
    for i, (x, y) in enumerate(loader):
        x = corrupt(x, condition, i)
        outputs.append(model(x.to(device)).float().cpu())
        labels.append(y)
    return torch.cat(outputs).numpy(), torch.cat(labels).numpy()


def run_path(args, model_name, seed):
    return os.path.join(args.runs_from, "checkpoints", f"{model_name}_seed{seed}{args.run_suffix}", f"{args.checkpoint}.pt")


def load_trained_model(args, cfg, model_name, seed, n_classes, device):
    model = build_model(model_name, cfg["models"], n_classes, cfg["img_size"],
                        pretrained=False, cache_dir=cfg["cache_dir"])  # weights come from the checkpoint
    model.load_state_dict(torch.load(run_path(args, model_name, seed), map_location="cpu"))
    return model.to(device).eval()


def compute_metrics(probs, probs_ts, labels):
    return {
        "acc": float((probs.argmax(axis=1) == labels).mean()),
        "bal_acc": float(balanced_accuracy_score(labels, probs.argmax(axis=1))),
        "auc": float(roc_auc_score(labels, probs, multi_class="ovr", average="macro")),
        "nll": nll(probs, labels), "ece": ece(probs, labels),
        "nll_ts": nll(probs_ts, labels), "ece_ts": ece(probs_ts, labels),
    }


def bootstrap_intervals(probs, probs_ts, labels, groups, n_boot):
    """95% confidence interval per metric, resampling whole groups (lesions) with replacement.

    The same random seed is used everywhere, so every model sees exactly the same resamples.
    """
    rng = np.random.default_rng(0)
    group_ids, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(group_ids))]  # image numbers per lesion
    draws = {m: [] for m in METRICS}
    for _ in range(n_boot):
        chosen = rng.integers(0, len(members), size=len(members))
        idx = np.concatenate([members[g] for g in chosen])
        try:
            values = compute_metrics(probs[idx], probs_ts[idx], labels[idx])
        except ValueError:      # a resample that is missing a whole class: AUC is undefined, skip it
            continue
        for m in METRICS:
            draws[m].append(values[m])
    return {m: tuple(np.percentile(draws[m], [2.5, 97.5])) for m in METRICS}


def evaluate_runs(args):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.data_root:
        cfg["data_root"] = args.data_root
    missing = [run_path(args, m, s) for m in args.models for s in args.seeds
               if not os.path.exists(run_path(args, m, s))]
    if missing:
        raise FileNotFoundError("these trained models do not exist:\n  " + "\n  ".join(missing))

    seed_everything(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_classes = dataset_info(cfg["dataset"])["n_classes"]
    os.makedirs(os.path.join(args.out, "logits"), exist_ok=True)
    val_loader = get_loader(cfg, "val", args.batch_size)
    test_loader = get_loader(cfg, "test", args.batch_size)
    groups = get_group_ids(cfg, "test")

    rows = []
    for model_name in args.models:
        for seed in args.seeds:
            run = f"{model_name}_seed{seed}"
            model = load_trained_model(args, cfg, model_name, seed, n_classes, device)

            # temperature: fitted on the CLEAN validation set only, then reused for every condition
            val_logits, val_labels = get_logits(model, val_loader, device, "clean")
            temperature = fit_temperature(val_logits, val_labels)
            np.savez_compressed(os.path.join(args.out, "logits", f"{run}_val.npz"),
                                logits=val_logits, labels=val_labels)

            for condition in CONDITIONS:
                logits, labels = get_logits(model, test_loader, device, condition)
                np.savez_compressed(os.path.join(args.out, "logits", f"{run}_{condition}.npz"),
                                    logits=logits, labels=labels, temperature=temperature)
                probs, probs_ts = softmax(logits), softmax(logits, temperature)
                values = compute_metrics(probs, probs_ts, labels)
                intervals = bootstrap_intervals(probs, probs_ts, labels, groups, args.n_boot)
                row = {"model": model_name, "seed": seed, "condition": condition,
                       "n_test": len(labels), "temperature": temperature}
                for m in METRICS:
                    row[m], row[m + "_lo"], row[m + "_hi"] = values[m], *intervals[m]
                rows.append(row)
                print(f"{run:16s} {condition:6s} acc={row['acc']:.3f} bal_acc={row['bal_acc']:.3f} "
                      f"auc={row['auc']:.3f} nll={row['nll']:.3f} ece={row['ece']:.3f} "
                      f"ece_ts={row['ece_ts']:.3f} T={temperature:.2f}")
            del model
            if device == "cuda":
                torch.cuda.empty_cache()

    pd.DataFrame(rows).to_csv(os.path.join(args.out, "clean_calibration.csv"), index=False)
    save_json({"env": log_environment(), "noise_std": NOISE_STD, "blur_sigma": BLUR_SIGMA,
               "n_boot": args.n_boot, "args": vars(args)}, os.path.join(args.out, "env.json"))
    print(f"saved {os.path.join(args.out, 'clean_calibration.csv')}")


if __name__ == "__main__":
    evaluate_runs(parse_args())
