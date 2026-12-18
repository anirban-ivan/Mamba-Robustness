"""Stage 0/1 smoke test: environment, data, ResNet-50 and ViT-S end to end.

Run from the repo root:  python scripts/stage0_check.py [--size 64] [--config configs/default.yaml]
Prints PASS/FAIL per check and writes results/stage0_core.json.
VMamba is checked separately by scripts/stage0_vmamba.sh (needs a CUDA GPU).
"""
import argparse
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
import yaml

from src.data import dataset_info, get_loader, prepare_ham10000, split_report
from src.models import build_model
from src.utils import log_environment, save_json, seed_everything

results = {}


def check(name):
    def deco(fn):
        def run(*a, **k):
            try:
                out = fn(*a, **k)
                results[name] = {"status": "PASS", "detail": out}
                print(f"[PASS] {name}: {out}")
                return out
            except Exception as e:  # report and continue
                results[name] = {"status": "FAIL", "detail": repr(e)}
                print(f"[FAIL] {name}: {e!r}")
                traceback.print_exc()
                return None
        return run
    return deco


@check("data")
def check_data(cfg, size, nw):
    info = dataset_info(cfg["dataset"])
    loader = get_loader(cfg, "train", batch_size=8, size=size, num_workers=nw)
    x, y = next(iter(loader))
    assert x.shape == (8, 3, size, size), x.shape
    assert 0.0 <= x.min() and x.max() <= 1.0, (x.min().item(), x.max().item())
    assert y.dtype == torch.long and y.dim() == 1
    out = {"n_classes": info["n_classes"], "batch": list(x.shape),
           "range": [round(x.min().item(), 3), round(x.max().item(), 3)]}
    if cfg["dataset"] == "ham10000":
        meta, _ = prepare_ham10000(cfg["data_root"], size, cfg["cache_dir"],
                                   cfg["split_dir"], cfg["split_seed"])
        rep = split_report(meta)
        assert rep["lesions_in_more_than_one_split"] == 0, "lesion leakage across splits!"
        for s in ("train", "val", "test"):
            assert all(v > 0 for v in rep["class_counts"][s].values()), f"empty class in {s}"
        out["split"] = rep
    return out


@check("model")
def check_model(name, cfg, size, device, n_classes):
    model = build_model(name, cfg["models"], n_classes, size, pretrained=True).to(device)
    model.train()
    x = torch.rand(4, 3, size, size, device=device, requires_grad=True)  # [0,1] pixel space
    y = torch.randint(0, n_classes, (4,), device=device)
    out = model(x)
    assert out.shape == (4, n_classes), out.shape
    F.cross_entropy(out, y).backward()
    assert x.grad is not None and x.grad.abs().sum() > 0, "no gradient w.r.t. [0,1] input"
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    return {"logits": list(out.shape), "params_M": round(n_params, 1), "input_grad": "ok"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--size", type=int, default=None, help="override img_size (use 64 on CPU)")
    ap.add_argument("--out", default="results/stage0_core.json")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--data-root", default=None, help="override data_root from the config")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.data_root:
        cfg["data_root"] = args.data_root
    size = args.size or cfg["img_size"]
    seed_everything(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    env = log_environment()
    print("Environment:", env)

    data_out = check_data(cfg, size, args.num_workers)
    n_classes = data_out["n_classes"] if data_out else dataset_info(cfg["dataset"])["n_classes"]
    for name in ("resnet50", "vit_small"):
        print(f"--- {name} @ {size}px on {device}")
        check_model(name, cfg, size, device, n_classes)
        results[f"model:{name}"] = results.pop("model")

    save_json({"env": env, "size": size, "device": device, "checks": results}, args.out)
    failed = [k for k, v in results.items() if v and v["status"] != "PASS"]
    print("\nSUMMARY:", "all core checks passed" if not failed else f"FAILED: {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
