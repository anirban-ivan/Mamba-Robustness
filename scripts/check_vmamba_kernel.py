"""Does VMamba's compiled scan kernel agree with its own pure-PyTorch scan?

We had to patch the kernel source to compile it on CUDA 13, and the attacks need correct
gradients, so we check outputs AND gradients. Both versions come from the VMamba repo
(classification/models/csms6s.py): backend="oflex" is the compiled kernel, backend="torch"
is the slow, plain-PyTorch loop that serves as the reference.

Run from the repo root, after the kernel was built:  python scripts/check_vmamba_kernel.py
"""
import sys

import torch

sys.path.insert(0, "VMamba/classification/models")
import csms6s  # noqa: E402  (VMamba's own file; warns if the compiled kernel can't be imported)

# Allowed relative error (max abs difference / max abs value of the reference).
TOL_OUTPUT = 1e-3
TOL_GRAD = 1e-2


def make_inputs(batch, k, c, n, length, seed):
    """Random inputs shaped like VMamba's (K scan directions, C channels, N state size)."""
    g = torch.Generator(device="cuda").manual_seed(seed)

    def rand(*shape):
        return torch.rand(*shape, generator=g, device="cuda")

    def randn(*shape):
        return torch.randn(*shape, generator=g, device="cuda")

    kc = k * c
    return {
        "u": randn(batch, kc, length),
        "delta": 0.5 * rand(batch, kc, length),
        "A": -0.5 * rand(kc, n),          # negative, so the state decays
        "B": randn(batch, k, n, length),
        "C": randn(batch, k, n, length),
        "D": randn(kc),
        "delta_bias": 0.5 * rand(kc),
    }


def run(backend, inputs, weights):
    """Forward + backward with one backend. Returns the output and all input gradients."""
    x = {name: t.clone().requires_grad_() for name, t in inputs.items()}
    out = csms6s.selective_scan_fn(x["u"], x["delta"], x["A"], x["B"], x["C"], x["D"],
                                   x["delta_bias"], True, True, backend)
    (out * weights).sum().backward()
    return out.detach(), {name: t.grad for name, t in x.items()}


def rel_error(a, b):
    return ((a - b).abs().max() / (b.abs().max() + 1e-12)).item()


def check(batch, k, c, n, length):
    inputs = make_inputs(batch, k, c, n, length, seed=0)
    weights = torch.randn(batch, k * c, length, device="cuda")
    out_k, grads_k = run("oflex", inputs, weights)   # compiled kernel
    out_t, grads_t = run("torch", inputs, weights)   # pure PyTorch reference
    errors = {"out": rel_error(out_k, out_t)}
    errors.update({f"d{name}": rel_error(grads_k[name], grads_t[name]) for name in inputs})
    ok = errors["out"] < TOL_OUTPUT and all(v < TOL_GRAD for name, v in errors.items() if name != "out")
    shown = "  ".join(f"{name}={v:.1e}" for name, v in errors.items())
    print(f"[{'PASS' if ok else 'FAIL'}] B={batch} K={k} C={c} N={n} L={length}:  {shown}")
    return ok


def main():
    if not csms6s.WITH_SELECTIVESCAN_OFLEX:
        print("[FAIL] the compiled kernel (selective_scan_cuda_oflex) cannot be imported")
        sys.exit(1)
    # N=1 is VMamba-T's state size. L=3136 is the number of tokens at 224px (56 x 56).
    configs = [(2, 4, 16, 1, 64), (2, 4, 16, 1, 1024), (1, 4, 16, 1, 3136)]
    results = [check(*cfg) for cfg in configs]
    if all(results):
        print("[PASS] compiled kernel matches the PyTorch reference (outputs and gradients)")
    else:
        print("[FAIL] compiled kernel disagrees with the PyTorch reference. Do not use it.")
        sys.exit(1)


if __name__ == "__main__":
    main()
