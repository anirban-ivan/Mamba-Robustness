#!/usr/bin/env bash
# Stage 0: can VMamba-T be installed and run on this machine? (Needs an NVIDIA GPU + nvcc.)
# Reports PASS/FAIL per step. Does NOT fall back to another architecture on failure.
#
# NOTE: repo layout / names below are from memory of the official MzeroMiko/VMamba repo and are
# UNVERIFIED. If a step fails because a path or name differs, check the repo before concluding
# that VMamba is unusable.
set -u
mkdir -p results
LOG=results/stage0_vmamba.log
: > "$LOG"
step() { echo "== $1" | tee -a "$LOG"; }
ok()   { echo "[PASS] $1" | tee -a "$LOG"; }
bad()  { echo "[FAIL] $1" | tee -a "$LOG"; }

START=$(date +%s)

step "GPU / toolchain"
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv 2>&1 | tee -a "$LOG" || bad "no nvidia-smi"
nvcc --version 2>&1 | tail -2 | tee -a "$LOG" || bad "no nvcc"
python -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda)" 2>&1 | tee -a "$LOG"

step "clone"
if [ ! -d VMamba ]; then
  git clone --depth 1 https://github.com/MzeroMiko/VMamba.git VMamba >>"$LOG" 2>&1 && ok clone || { bad clone; exit 1; }
else
  ok "clone (already present)"
fi

step "build selective_scan kernel"
KERNEL_DIR=VMamba/kernels/selective_scan
if [ ! -d "$KERNEL_DIR" ]; then
  echo "folder $KERNEL_DIR does not exist. Repo contents:" | tee -a "$LOG"; ls VMamba | tee -a "$LOG"
  bad "kernel folder not found (path in this script may be wrong)"; exit 1
fi
pip install -q ninja packaging >>"$LOG" 2>&1
# Attempt 1: plain build. Attempt 2: without build isolation (setup.py usually needs torch).
if ( cd "$KERNEL_DIR" && pip install . ) >>"$LOG" 2>&1; then
  ok "kernel build (plain)"
elif ( cd "$KERNEL_DIR" && pip install --no-build-isolation . ) >>"$LOG" 2>&1; then
  ok "kernel build (--no-build-isolation)"
else
  bad "kernel build failed both ways. Last 40 lines of the log:"
  tail -n 40 "$LOG"
  exit 1
fi

step "import + forward/backward (random init)"
python - <<'EOF' 2>&1 | tee -a "$LOG"
import sys, torch
sys.path.insert(0, "VMamba/classification")
try:
    from models.vmamba import VSSM
    m = VSSM(num_classes=9).cuda()
    x = torch.rand(2, 3, 128, 128, device="cuda", requires_grad=True)
    out = m(x)
    out.sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0
    print("[PASS] VMamba forward/backward on GPU, logits", tuple(out.shape))
except Exception as e:
    import traceback; traceback.print_exc()
    print("[FAIL] VMamba forward/backward:", repr(e))
EOF

step "pretrained weights"
echo "TODO: confirm the official VMamba-T ImageNet checkpoint URL from the repo README, then" | tee -a "$LOG"
echo "      download it and load with strict=False, reporting missing/unexpected keys." | tee -a "$LOG"

echo "elapsed: $(( $(date +%s) - START ))s (target: install within ~30 min)" | tee -a "$LOG"
