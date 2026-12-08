#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$PROJECT_ROOT"

export PYTHONPATH="${PYTHONPATH:-$PROJECT_ROOT/src}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
TORCHRUN="${TORCHRUN:-torchrun}"
IFS=',' read -r -a GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
NPROC_PER_NODE="${NPROC_PER_NODE:-${#GPU_IDS[@]}}"

mkdir -p outputs/metis/logs

"$TORCHRUN" --standalone --nproc_per_node="$NPROC_PER_NODE" \
  scripts/pretrain_metis.py \
  --config configs/metis/pretrain.yaml \
  2>&1 | tee outputs/metis/logs/pretrain.log

"$TORCHRUN" --standalone --nproc_per_node="$NPROC_PER_NODE" \
  scripts/finetune_metis.py \
  --config configs/metis/finetune.yaml \
  2>&1 | tee outputs/metis/logs/finetune.log
