"""Can we build VMamba-T, load the official ImageNet weights, and run forward + backward on the GPU?

Run from the repo root, after the kernel is built:  python scripts/check_vmamba_model.py

Model definition: VMamba's own `vmamba_tiny_s1l8()` (depths 2-2-8-2, the "s1l8" Tiny model).
Weights: the official ImageNet-1k checkpoint from the VMamba GitHub release (82.6% top-1 per its README).
"""
import sys
import time
import traceback
import urllib.request

import torch
import torch.nn as nn

sys.path.insert(0, "VMamba/classification")

CKPT_URL = ("https://github.com/MzeroMiko/VMamba/releases/download/"
            "%23v2cls/vssm1_tiny_0230s_ckpt_epoch_264.pth")
CKPT_PATH = "/tmp/vssm1_tiny_0230s_ckpt_epoch_264.pth"  # /tmp, so it is not saved as notebook output
N_CLASSES = 7  # HAM10000


def fail(message):
    print(f"[FAIL] {message}")
    sys.exit(1)


def main():
    # 1. Build the model (random init, 1000 ImageNet classes) ------------------------------
    try:
        from models.vmamba import vmamba_tiny_s1l8
        model = vmamba_tiny_s1l8()
    except Exception:
        traceback.print_exc()
        fail("could not build vmamba_tiny_s1l8()")
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[PASS] built vmamba_tiny_s1l8: {n_params:.1f}M parameters (README says 30M)")

    # 2. Download the official checkpoint ---------------------------------------------------
    try:
        urllib.request.urlretrieve(CKPT_URL, CKPT_PATH)
    except Exception as e:
        fail(f"could not download the checkpoint from {CKPT_URL}: {e!r}")
    import os
    print(f"[PASS] downloaded checkpoint: {os.path.getsize(CKPT_PATH) / 1e6:.0f} MB")

    # 3. Load the weights and look at which keys did not match ------------------------------
    # weights_only=False because the file also stores a config object (needs the yacs package).
    # The file comes from the official VMamba release, the same source as the code we run.
    try:
        ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
        state = ckpt["model"]
    except Exception:
        traceback.print_exc()
        fail("could not read the checkpoint (expected a dict with a 'model' entry)")
    result = model.load_state_dict(state, strict=False)
    missing, unexpected = list(result.missing_keys), list(result.unexpected_keys)
    print(f"checkpoint tensors: {len(state)}   missing keys: {len(missing)}   unexpected keys: {len(unexpected)}")
    if missing or unexpected:
        print("  missing (first 10):   ", missing[:10])
        print("  unexpected (first 10):", unexpected[:10])
        fail("the checkpoint does not match the model, so the weights are NOT fully loaded")
    print("[PASS] all checkpoint weights loaded, no missing or unexpected keys")

    # 4. Replace the 1000-class head by a fresh 7-class head --------------------------------
    model.classifier.head = nn.Linear(model.classifier.head.in_features, N_CLASSES)

    # 5. Forward + backward on the GPU at 224px ---------------------------------------------
    try:
        import models.csms6s as csms6s
        print("compiled scan kernel importable by VMamba:", csms6s.WITH_SELECTIVESCAN_OFLEX)
        model = model.cuda().train()
        x = torch.rand(2, 3, 224, 224, device="cuda", requires_grad=True)
        torch.cuda.synchronize()
        start = time.time()
        logits = model(x)
        logits.sum().backward()
        torch.cuda.synchronize()
        seconds = time.time() - start
        assert logits.shape == (2, N_CLASSES), logits.shape
        assert torch.isfinite(logits).all(), "logits contain NaN or inf"
        assert x.grad is not None and x.grad.abs().sum() > 0, "no gradient reached the input"
        assert torch.isfinite(x.grad).all(), "input gradient contains NaN or inf"
    except Exception:
        traceback.print_exc()
        fail("forward/backward on the GPU")
    print(f"[PASS] forward + backward at 224px: logits {tuple(logits.shape)}, input gradient ok, {seconds:.2f} s")


if __name__ == "__main__":
    main()
