"""Attack the trained models on a fixed set of test images and measure robust accuracy.

    python -m src.run_attacks --seeds 0            # PGD on seed 0 of every model
    python -m src.run_attacks --seeds 0 1 2

Step 1: the attack subset. About 500 test images that the seed-0 model of EVERY architecture
classifies correctly, spread evenly over the classes. It is chosen once, saved to
<out>/attack_subset.csv and reused ever after (delete the file to choose again).
Step 2: for every model, seed and eps, run PGD and record
    robust accuracy (still correct after the attack; an image the model already got wrong counts
    as broken), the model's confidence and ECE/NLL on the attacked images, with 95% intervals.

Written to --out (default results/attacks):
    attack_subset.csv         which test images are attacked
    pgd_results.csv           one row per (model, seed, eps); finished rows are skipped on re-run
    logits/<run>_pgd_eps<e>.npz   logits on the attacked images, for calibration-under-attack plots
    env.json
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Subset

from .attacks import check_perturbation, group_bootstrap_ci, pgd_attack, select_subset
from .calibration import ece, nll, softmax
from .data import dataset_info, get_group_ids, get_loader, get_split
from .eval import get_logits, load_trained_model, run_path
from .utils import log_environment, save_json, seed_everything


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["resnet50", "vit_small", "vmamba_t"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--runs-from", default="results", help="folder that contains checkpoints/")
    ap.add_argument("--run-suffix", default="")
    ap.add_argument("--checkpoint", default="best", choices=["best", "final"])
    ap.add_argument("--out", default="results/attacks")
    ap.add_argument("--eps", nargs="+", type=float, default=None, help="in units of 1/255 (default: config)")
    ap.add_argument("--steps", type=int, default=None, help="PGD steps (default: config)")
    ap.add_argument("--subset-size", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    return ap.parse_args()


def fill_defaults(args, cfg):
    a = cfg.get("attack", {})
    args.eps = args.eps if args.eps is not None else a.get("eps_255", [0.5, 1, 2, 4])
    args.steps = args.steps or a.get("pgd_steps", 40)
    args.subset_size = args.subset_size or a.get("subset_size", 500)
    args.batch_size = args.batch_size or a.get("batch_size", 32)
    return args


def load_or_make_subset(args, cfg, n_classes, device):
    """The fixed attack subset: a DataFrame with test_index, label, lesion_id."""
    path = os.path.join(args.out, "attack_subset.csv")
    if os.path.exists(path):
        subset = pd.read_csv(path)
        print(f"using the existing attack subset ({len(subset)} images) from {path}")
        return subset
    loader = get_loader(cfg, "test", args.batch_size)
    correct, labels = [], None
    for name in args.models:                      # seed 0 of every architecture
        model = load_trained_model(args, cfg, name, 0, n_classes, device)
        logits, labels = get_logits(model, loader, device, "clean")
        correct.append(logits.argmax(axis=1) == labels)
        print(f"  {name} seed0: clean test accuracy {correct[-1].mean():.3f}")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    index = select_subset(np.stack(correct), labels, args.subset_size)
    if len(index) < args.subset_size:
        print(f"WARNING: only {len(index)} images are correct for every model (wanted {args.subset_size})")
    groups = get_group_ids(cfg, "test")
    subset = pd.DataFrame({"test_index": index, "label": labels[index], "lesion_id": groups[index]})
    subset.to_csv(path, index=False)
    print(f"chose an attack subset of {len(subset)} images; per class:",
          subset["label"].value_counts().sort_index().to_dict())
    return subset


def attack_logits(model, loader, device, eps, steps):
    """Run PGD on every batch; return the model's logits on the attacked images."""
    out = []
    for i, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        g = torch.Generator(device=device).manual_seed(12345 + i)    # same random starts for every model
        x_adv = pgd_attack(model, x, y, eps, steps, generator=g)
        check_perturbation(x, x_adv, eps)
        with torch.no_grad():
            out.append(model(x_adv).float().cpu())
    return torch.cat(out).numpy()


def run_pgd(args):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.data_root:
        cfg["data_root"] = args.data_root
    args = fill_defaults(args, cfg)
    missing = [run_path(args, m, s) for m in args.models for s in sorted({0, *args.seeds})
               if not os.path.exists(run_path(args, m, s))]
    if missing:
        raise FileNotFoundError("these trained models do not exist:\n  " + "\n  ".join(missing))

    seed_everything(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_classes = dataset_info(cfg["dataset"])["n_classes"]
    os.makedirs(os.path.join(args.out, "logits"), exist_ok=True)
    subset = load_or_make_subset(args, cfg, n_classes, device)
    loader = DataLoader(Subset(get_split(cfg, "test"), subset["test_index"].tolist()),
                        batch_size=args.batch_size, shuffle=False, num_workers=0)
    labels = subset["label"].to_numpy()
    groups = subset["lesion_id"].to_numpy()

    table_path = os.path.join(args.out, "pgd_results.csv")
    rows = pd.read_csv(table_path).to_dict("records") if os.path.exists(table_path) else []
    done = {(r["model"], r["seed"], r["eps_255"]) for r in rows}

    for name in args.models:
        for seed in args.seeds:
            todo = [e for e in [0.0] + list(args.eps) if (name, seed, e) not in done]
            if not todo:
                continue
            run = f"{name}_seed{seed}"
            model = load_trained_model(args, cfg, name, seed, n_classes, device)
            clean_logits, _ = get_logits(model, loader, device, "clean")
            clean_acc = float((clean_logits.argmax(axis=1) == labels).mean())
            for e in todo:
                start = time.time()
                logits = clean_logits if e == 0 else attack_logits(model, loader, device, e / 255, args.steps)
                probs = softmax(logits)
                correct = (probs.argmax(axis=1) == labels).astype(float)
                lo, hi = group_bootstrap_ci(correct, groups, args.n_boot)
                rows.append({"model": name, "seed": seed, "attack": "none" if e == 0 else "pgd",
                             "eps_255": e, "steps": 0 if e == 0 else args.steps, "n": len(labels),
                             "clean_acc_on_subset": clean_acc,
                             "robust_acc": correct.mean(), "robust_acc_lo": lo, "robust_acc_hi": hi,
                             "mean_confidence": float(probs.max(axis=1).mean()),
                             "nll": nll(probs, labels), "ece": ece(probs, labels)})
                np.savez_compressed(os.path.join(args.out, "logits", f"{run}_pgd_eps{e:g}.npz"),
                                    logits=logits, labels=labels)
                pd.DataFrame(rows).to_csv(table_path, index=False)      # saved after every eps: safe to interrupt
                print(f"{run:16s} eps={e:g}/255  robust_acc={correct.mean():.3f} [{lo:.3f}, {hi:.3f}] "
                      f"confidence={rows[-1]['mean_confidence']:.3f} ece={rows[-1]['ece']:.3f} "
                      f"({time.time() - start:.0f}s)")
            del model
            if device == "cuda":
                torch.cuda.empty_cache()

    save_json({"env": log_environment(), "args": vars(args)}, os.path.join(args.out, "env.json"))
    print(f"saved {table_path}")


if __name__ == "__main__":
    run_pgd(parse_args())
