#!/usr/bin/env bash
# Train every model for every seed with the same recipe (configs/default.yaml).
# A finished run is skipped, so after an interruption you can simply run this again.
# Order: seed by seed, so an early stop still leaves complete sets of all three models.
#
#   bash scripts/train_all.sh                          # 3 models x seeds 0 1 2
#   SEEDS="0" MODELS="resnet50" bash scripts/train_all.sh
set -e
SEEDS=${SEEDS:-"0 1 2"}
MODELS=${MODELS:-"resnet50 vit_small vmamba_t"}

for seed in $SEEDS; do
  for model in $MODELS; do
    python -m src.train --model "$model" --seed "$seed"
  done
done
