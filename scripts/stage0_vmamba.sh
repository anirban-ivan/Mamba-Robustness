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
pip install -q ninja packaging einops pytest >>"$LOG" 2>&1
BUILD1=results/stage0_vmamba_build1.log
BUILD2=results/stage0_vmamba_build2.log

# Build WITHOUT isolation: setup.py imports torch, and pip's isolated build env has no torch.
# (This was the failure of a plain `pip install .` on Kaggle.)
build() { ( cd "$KERNEL_DIR" && pip install -v --no-build-isolation . ) >"$1" 2>&1; }

if build "$BUILD1"; then
  ok "kernel build (unpatched source)"
else
  # On Kaggle (CUDA 13) the compiler said: cub::LaneId and cub::CTA_SYNC no longer exist.
  # Replace them with their plain CUDA equivalents, then try again.
  #   cub::CTA_SYNC()  ->  __syncthreads()     (same thing: wait for all threads in the block)
  #   cub::LaneId()    ->  threadIdx.x % 32    (thread's position inside its warp; the kernel
  #                                             uses 1-D thread blocks, so this is the same value)
  echo "first build failed, patching the two removed CUB helpers and retrying" | tee -a "$LOG"
  SCAN_FILE="$KERNEL_DIR/csrc/selective_scan/reverse_scan.cuh"
  sed -i 's/cub::CTA_SYNC()/__syncthreads()/g; s/cub::LaneId()/(threadIdx.x % 32)/g' "$SCAN_FILE"
  git -C VMamba diff > results/vmamba_kernel.patch   # keep a record of exactly what we changed
  if build "$BUILD2"; then
    ok "kernel build (after patching reverse_scan.cuh, see results/vmamba_kernel.patch)"
  else
    bad "kernel build still failing after the patch"
    echo "--- unpatched build: lines mentioning errors ($BUILD1)" | tee -a "$LOG"
    grep -n -iE "error|No module|not supported|unsupported" "$BUILD1" | tail -n 15 | tee -a "$LOG"
    echo "--- patched build: lines mentioning errors ($BUILD2)" | tee -a "$LOG"
    grep -n -iE "error|No module|not supported|unsupported|undefined" "$BUILD2" | tail -n 40 | tee -a "$LOG"
    tail -n 25 "$BUILD2" | tee -a "$LOG"
    exit 1
  fi
fi

step "does the compiled kernel match the reference? (the repo's own test, 15 min limit)"
# We patched compiler-level code, so this matters: attacks depend on correct gradients.
TEST_FILE=$(find "$KERNEL_DIR" -name "test_selective_scan.py" | head -n 1)
if [ -n "$TEST_FILE" ]; then
  TESTLOG=results/stage0_vmamba_kernel_test.log
  timeout 900 python -m pytest -x -q "$TEST_FILE" >"$TESTLOG" 2>&1 && ok "kernel test passed" || bad "kernel test failed or timed out"
  tail -n 15 "$TESTLOG" | tee -a "$LOG"
else
  echo "test_selective_scan.py not found in the kernel folder, so no numerical check was run" | tee -a "$LOG"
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
