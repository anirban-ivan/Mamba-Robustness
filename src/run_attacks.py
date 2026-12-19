"""Attack the trained models on a fixed set of test images and measure robust accuracy.

    python -m src.run_attacks --attack pgd --seeds 0 1 2
    python -m src.run_attacks --attack autoattack --seeds 0

Step 1: the attack subset. About 500 test images that the seed-0 model of EVERY architecture
classifies correctly, spread evenly over the classes. It is chosen once, saved to
<out>/attack_subset.csv and reused ever after (delete the file to choose again).
Step 2: for every model, seed and eps, run the attack and record
    robust accuracy (still correct after the attack; an image the model already got wrong counts
    as broken), the model's confidence and ECE/NLL on the attacked images, with 95% intervals.

Written to --out (default results/attacks):
    attack_subset.csv                 which test images are attacked
    pgd_results.csv / autoattack_results.csv   one row per (model, seed, eps); finished rows are skipped on re-run
    logits/<run>_<attack>_eps<e>.npz  logits on the attacked images, for calibration-under-attack plots
    env_<attack>.json

"autoattack" = APGD-CE followed by APGD-T on the images APGD-CE did not break, the two attacks the
project brief asks for. Settings are those of AutoAttack's "standard" version (100 iterations, 1 restart
for APGD-CE), except that APGD-T uses 6 target classes instead of 9 (HAM10000 has only 7 classes),
and FAB-T and Square are not run.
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
    ap.add_argument("--attack", default="pgd", choices=["pgd", "autoattack"])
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
    ap.add_argument("--targets", type=int, default=None, help="APGD-T target classes (default: config)")
    ap.add_argument("--subset-size", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    return ap.parse_args()


def fill_defaults(args, cfg):
    a = cfg.get("attack", {})
    args.eps = args.eps if args.eps is not None else a.get("eps_255", [0.5, 1, 2, 4])
    args.steps = args.steps or a.get("pgd_steps", 40)
    args.targets = args.targets or a.get("aa_target_classes", 6)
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


@torch.no_grad()
def batched_logits(model, x, device, batch_size):
    """Logits (numpy) of the model on a tensor of images, in batches."""
    return torch.cat([model(x[i:i + batch_size].to(device)).float().cpu()
                      for i in range(0, len(x), batch_size)]).numpy()


def pgd_logits(model, x, y, device, eps, args):
    """PGD on every batch; returns (logits on the attacked images, extra columns for the table)."""
    out = []
    for i, start in enumerate(range(0, len(x), args.batch_size)):
        xb, yb = x[start:start + args.batch_size].to(device), y[start:start + args.batch_size].to(device)
        g = torch.Generator(device=device).manual_seed(12345 + i)    # same random starts for every model
        x_adv = pgd_attack(model, xb, yb, eps, args.steps, generator=g)
        check_perturbation(xb, x_adv, eps)
        with torch.no_grad():
            out.append(model(x_adv).float().cpu())
    return torch.cat(out).numpy(), {"steps": args.steps}


def autoattack_logits(model, x, y, device, eps, args):
    """APGD-CE, then APGD-T on the images it did not break. Returns (logits, extra columns)."""
    from autoattack import AutoAttack      # imported here so PGD runs do not need the package

    def make(attacks):
        adversary = AutoAttack(model, norm="Linf", eps=eps, version="custom", attacks_to_run=attacks,
                               seed=0, verbose=False, device=device)
        adversary.apgd.n_restarts = 1                         # as in AutoAttack's "standard" version
        adversary.apgd_targeted.n_target_classes = args.targets
        return adversary

    x_adv = make(["apgd-ce"]).run_standard_evaluation(x, y, bs=args.batch_size)
    after_ce = batched_logits(model, x_adv, device, args.batch_size).argmax(axis=1) == y.numpy()
    if after_ce.any():                                        # only unbroken images need the stronger attack
        keep = torch.from_numpy(after_ce)
        x_adv[keep] = make(["apgd-t"]).run_standard_evaluation(x[keep], y[keep], bs=args.batch_size).cpu()
    check_perturbation(x, x_adv, eps)
    return batched_logits(model, x_adv, device, args.batch_size), {"apgd_ce_robust_acc": float(after_ce.mean())}


ATTACKS = {"pgd": pgd_logits, "autoattack": autoattack_logits}


def run(args):
    """Attack every requested model, seed and eps with args.attack; results are saved after each one."""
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
    x = torch.cat([xb for xb, _ in loader])                    # the attacked images, kept on the CPU
    y = torch.from_numpy(subset["label"].to_numpy())
    labels, groups = y.numpy(), subset["lesion_id"].to_numpy()

    attack = args.attack
    table_path = os.path.join(args.out, f"{attack}_results.csv")
    rows = pd.read_csv(table_path).to_dict("records") if os.path.exists(table_path) else []
    done = {(r["model"], r["seed"], r["eps_255"]) for r in rows}

    for name in args.models:
        for seed in args.seeds:
            todo = [e for e in [0.0] + list(args.eps) if (name, seed, e) not in done]
            if not todo:
                continue
            run_name = f"{name}_seed{seed}"
            model = load_trained_model(args, cfg, name, seed, n_classes, device)
            clean_logits = batched_logits(model, x, device, args.batch_size)
            clean_acc = float((clean_logits.argmax(axis=1) == labels).mean())
            for e in todo:
                start = time.time()
                if e == 0:
                    logits, extra = clean_logits, {}
                else:
                    logits, extra = ATTACKS[attack](model, x, y, device, e / 255, args)
                probs = softmax(logits)
                correct = (probs.argmax(axis=1) == labels).astype(float)
                lo, hi = group_bootstrap_ci(correct, groups, args.n_boot)
                rows.append({"model": name, "seed": seed, "attack": "none" if e == 0 else attack,
                             "eps_255": e, "n": len(labels), "clean_acc_on_subset": clean_acc,
                             "robust_acc": correct.mean(), "robust_acc_lo": lo, "robust_acc_hi": hi,
                             "mean_confidence": float(probs.max(axis=1).mean()),
                             "nll": nll(probs, labels), "ece": ece(probs, labels), **extra})
                np.savez_compressed(os.path.join(args.out, "logits", f"{run_name}_{attack}_eps{e:g}.npz"),
                                    logits=logits, labels=labels)
                pd.DataFrame(rows).to_csv(table_path, index=False)      # saved after every eps: safe to interrupt
                print(f"{run_name:16s} eps={e:g}/255  robust_acc={correct.mean():.3f} [{lo:.3f}, {hi:.3f}] "
                      f"confidence={rows[-1]['mean_confidence']:.3f} ece={rows[-1]['ece']:.3f} "
                      f"({time.time() - start:.0f}s)")
            del model
            if device == "cuda":
                torch.cuda.empty_cache()

    save_json({"env": log_environment(), "args": vars(args)}, os.path.join(args.out, f"env_{attack}.json"))
    print(f"saved {table_path}")


def run_pgd(args):
    args.attack = "pgd"
    run(args)


def run_autoattack(args):
    args.attack = "autoattack"
    run(args)


if __name__ == "__main__":
    run(parse_args())
