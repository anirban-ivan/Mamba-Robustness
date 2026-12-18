#!/usr/bin/env bash
# Builds VMamba's compiled scan kernel. Needed once per Kaggle session (every saved version starts
# on a fresh machine). Safe to run twice. Same steps as scripts/stage0_vmamba.sh, without the checks.
#
# CUDA 13 removed two CUB helpers that the kernel source uses, so if the first build fails we
# replace them with plain CUDA equivalents (see the comments in stage0_vmamba.sh) and build again.
# The change is saved to results/vmamba_kernel.patch and must be mentioned in the write-up.
set -e
mkdir -p results

if python -c "import selective_scan_cuda_oflex" 2>/dev/null; then
  echo "VMamba kernel already installed"
  exit 0
fi

[ -d VMamba ] || git clone --depth 1 https://github.com/MzeroMiko/VMamba.git VMamba
pip install -q ninja packaging einops fvcore yacs

KERNEL_DIR=VMamba/kernels/selective_scan
LOG=results/setup_vmamba_build.log
build() { ( cd "$KERNEL_DIR" && pip install -v --no-build-isolation . ) >"$LOG" 2>&1; }

if ! build; then
  echo "first build failed, patching the two removed CUB helpers and retrying"
  sed -i 's/cub::CTA_SYNC()/__syncthreads()/g; s/cub::LaneId()/(threadIdx.x % 32)/g' \
      "$KERNEL_DIR/csrc/selective_scan/reverse_scan.cuh"
  git -C VMamba diff > results/vmamba_kernel.patch
  if ! build; then
    echo "kernel build failed again. Last lines of $LOG:"
    tail -n 40 "$LOG"
    exit 1
  fi
fi
echo "VMamba kernel ready"
