"""Fine-tune ONE model with ONE seed. Every model uses the same recipe (configs/default.yaml).

    python -m src.train --model resnet50 --seed 0
    python -m src.train --model vit_small --seed 0
    python -m src.train --model vmamba_t --seed 0      (run scripts/setup_vmamba.sh first)

What you get, in results/:
    runs/<model>_seed<N>/config.json    the exact settings, package versions and git commit
    runs/<model>_seed<N>/log.csv        one row per epoch (train loss, val loss, val accuracy, ...)
    runs/<model>_seed<N>/metrics.json   written at the very end = "this run is finished"
    checkpoints/<model>_seed<N>/best.pt    weights of the epoch with the LOWEST validation loss
    checkpoints/<model>_seed<N>/final.pt   weights after the last epoch (both not tracked by git)

The run can be interrupted and restarted: it continues from the last finished epoch, and a
finished run is skipped. best.pt is the main model for all later evaluation, for every model
alike (the rule is fixed: lowest validation loss, ties keep the earlier epoch). final.pt is
kept as a secondary check. The test set is never used to pick an epoch.
"""
import argparse
import csv
import itertools
import os
import subprocess
import time

import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import balanced_accuracy_score

from .data import dataset_info, get_loader
from .models import build_model, head_parameters
from .utils import log_environment, save_json, seed_everything


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["resnet50", "vit_small", "vmamba_t"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--data-root", default=None, help="overrides data_root in the config")
    ap.add_argument("--out", default="results", help="folder for runs/ and checkpoints/")
    ap.add_argument("--epochs", type=int, default=None, help="overrides train.epochs")
    ap.add_argument("--no-amp", action="store_true", help="train in full fp32 instead of mixed precision")
    ap.add_argument("--max-batches", type=int, default=None, help="only for quick tests: batches per epoch")
    ap.add_argument("--stop-after", type=int, default=None, help="only for testing resume: stop after N epochs")
    return ap.parse_args()


def load_config(args):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.data_root:
        cfg["data_root"] = args.data_root
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    cfg["seed"] = args.seed  # controls training randomness; the data split has its own fixed seed
    return cfg


def make_optimizer(model, t):
    """AdamW with a small learning rate for the pretrained backbone and a larger one for the new head."""
    head = head_parameters(model)
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    return torch.optim.AdamW(
        [{"params": backbone, "lr": t["lr_backbone"]}, {"params": head, "lr": t["lr_head"]}],
        weight_decay=t["weight_decay"])


@torch.no_grad()
def predict_logits(model, loader, device, use_amp, max_batches=None):
    """Run the model over a loader. Returns (logits, labels) as CPU tensors."""
    model.eval()
    all_logits, all_labels = [], []
    for x, y in itertools.islice(loader, max_batches):
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(x.to(device))
        all_logits.append(logits.float().cpu())
        all_labels.append(y)
    return torch.cat(all_logits), torch.cat(all_labels)


def evaluate(model, loader, device, use_amp, max_batches=None):
    logits, labels = predict_logits(model, loader, device, use_amp, max_batches)
    preds = logits.argmax(dim=1)
    return {
        "val_loss": F.cross_entropy(logits, labels).item(),
        "val_acc": (preds == labels).float().mean().item(),
        "val_bal_acc": balanced_accuracy_score(labels.numpy(), preds.numpy()),
    }


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def train(args):
    cfg = load_config(args)
    t = cfg["train"]
    name = f"{args.model}_seed{args.seed}" + ("_smoke" if args.max_batches else "")
    run_dir = os.path.join(args.out, "runs", name)
    ckpt_dir = os.path.join(args.out, "checkpoints", name)
    final_path = os.path.join(ckpt_dir, "final.pt")
    best_path = os.path.join(ckpt_dir, "best.pt")
    last_path = os.path.join(ckpt_dir, "last.pt")
    if os.path.exists(os.path.join(run_dir, "metrics.json")) and os.path.exists(best_path):
        print(f"{name}: already finished, skipping")
        return
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = t["amp"] and not args.no_amp and device == "cuda"
    save_json({"config": cfg, "args": vars(args), "mixed_precision": use_amp,
               "git_commit": git_commit(), "env": log_environment()},
              os.path.join(run_dir, "config.json"))

    # --- data, model, optimizer -------------------------------------------------------------
    n_classes = dataset_info(cfg["dataset"])["n_classes"]
    train_loader = get_loader(cfg, "train", t["batch_size"], num_workers=t["num_workers"])
    val_loader = get_loader(cfg, "val", t["batch_size"], num_workers=t["num_workers"])
    model = build_model(args.model, cfg["models"], n_classes, cfg["img_size"],
                        pretrained=True, cache_dir=cfg["cache_dir"]).to(device)
    optimizer = make_optimizer(model, t)
    steps_per_epoch = min(len(train_loader), args.max_batches or len(train_loader))
    total_steps = steps_per_epoch * t["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)  # one step per batch
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # --- continue from the last finished epoch, if there is one --------------------------------
    start_epoch = 0
    best_val_loss, best_epoch = float("inf"), 0
    if os.path.exists(last_path):
        state = torch.load(last_path, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = state["epoch"]
        best_val_loss, best_epoch = state["best_val_loss"], state["best_epoch"]
        print(f"{name}: resuming after epoch {start_epoch}")

    # --- training loop -------------------------------------------------------------------------
    log_path = os.path.join(run_dir, "log.csv")
    start_time = time.time()
    row = None
    for epoch in range(start_epoch, t["epochs"]):
        epoch_start = time.time()
        model.train()
        losses = []
        for x, y in itertools.islice(train_loader, args.max_batches):
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = F.cross_entropy(model(x), y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss is {loss.item()} in epoch {epoch + 1}; "
                                   "if this is mixed precision, try --no-amp")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.item())

        row = {"epoch": epoch + 1, "train_loss": sum(losses) / len(losses),
               **evaluate(model, val_loader, device, use_amp, args.max_batches),
               "seconds": time.time() - epoch_start}
        write_header = not os.path.exists(log_path)
        with open(log_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))

        if row["val_loss"] < best_val_loss:   # new best epoch: keep these weights
            best_val_loss, best_epoch = row["val_loss"], epoch + 1
            torch.save(model.state_dict(), best_path)
            print(f"  new best (lowest val_loss so far): epoch {best_epoch}")

        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch + 1, "best_val_loss": best_val_loss, "best_epoch": best_epoch}, last_path)
        if args.stop_after and epoch + 1 >= args.stop_after:
            print(f"{name}: stopping early after epoch {epoch + 1} (--stop-after)")
            return

    # --- finish --------------------------------------------------------------------------------
    if row is None:  # every epoch was already done in an earlier session; reuse the last log line
        with open(log_path) as f:
            row = list(csv.DictReader(f))[-1]
    torch.save(model.state_dict(), final_path)
    os.remove(last_path)
    save_json({**row, "best_epoch": best_epoch, "best_val_loss": best_val_loss,
               "model": args.model, "seed": args.seed, "epochs": t["epochs"],
               "mixed_precision": use_amp, "train_seconds_this_session": time.time() - start_time},
              os.path.join(run_dir, "metrics.json"))
    print(f"{name}: done, best epoch {best_epoch} (val_loss {best_val_loss:.4f}), weights in {ckpt_dir}")


if __name__ == "__main__":
    train(parse_args())
