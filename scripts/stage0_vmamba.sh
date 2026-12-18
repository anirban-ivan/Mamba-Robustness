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
pip install -q ninja packaging einops >>"$LOG" 2>&1
BUILD1=results/stage0_vmamba_build1.log
BUILD2=results/stage0_vmamba_build2.log
# Attempt 1: plain build. Attempt 2: without build isolation (setup.py imports torch), verbose,
# so the real compiler error is written to the log (pip hides it by default).
if ( cd "$KERNEL_DIR" && pip install . ) >"$BUILD1" 2>&1; then
  ok "kernel build (plain)"
elif ( cd "$KERNEL_DIR" && pip install -v --no-build-isolation . ) >"$BUILD2" 2>&1; then
  ok "kernel build (--no-build-isolation)"
else
  bad "kernel build failed both ways"
  echo "--- attempt 1: lines mentioning errors ($BUILD1)" | tee -a "$LOG"
  grep -n -iE "error|fatal|No module|not supported|unsupported" "$BUILD1" | tail -n 15 | tee -a "$LOG"
  echo "--- attempt 2 (verbose): lines mentioning errors ($BUILD2)" | tee -a "$LOG"
  grep -n -iE "error|fatal|No module|not supported|unsupported|undefined" "$BUILD2" | tail -n 40 | tee -a "$LOG"
  echo "--- attempt 2: last 25 lines" | tee -a "$LOG"
  tail -n 25 "$BUILD2" | tee -a "$LOG"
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
echo "TODO: load the official VMamba-T checkpoint (strict=False, report missing/unexpected keys)." | tee -a "$LOG"
echo "      README lists: https://github.com/MzeroMiko/VMamba/releases/download/%23v2cls/vssm1_tiny_0230s_ckpt_epoch_264.pth" | tee -a "$LOG"
echo "      (config classification/configs/vssm/vmambav2v_tiny_224.yaml). Check that the model config matches the ckpt." | tee -a "$LOG"

echo "elapsed: $(( $(date +%s) - START ))s (target: install within ~30 min)" | tee -a "$LOG"
