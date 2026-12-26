#!/usr/bin/env bash
# Full VLA-JEPA fine-tune on green_in_box_v3 (single RTX 5090, bf16, LoRA r=64).
# The V-JEPA2 latent world model trains jointly (world_model_loss_weight=0.1);
# it is dropped at inference, so deploy has zero extra cost vs smolvla.
#
# Usage:
#   ./02_train.sh                 # default: GPU 0, 20k steps
#   TRAIN_GPU=1 ./02_train.sh     # use GPU 1
#   STEPS=30000 ./02_train.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd /home/zhoulin/hu/lerobot

STEPS="${STEPS:-20000}"
OUT="$WORLD_MODEL_DIR/output_vla_jepa_$(date +%Y%m%d_%H%M%S)"
LOG="$WORLD_MODEL_DIR/logs/train_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$WORLD_MODEL_DIR/logs"

export CUDA_VISIBLE_DEVICES="${TRAIN_GPU:-0}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export MALLOC_TRIM_THRESHOLD_=0

echo "[$(date)] VLA-JEPA fine-tune: $STEPS steps -> $OUT" | tee "$LOG"
echo "Init: $INIT_POLICY" | tee -a "$LOG"

nice -n 19 "$PY" -m lerobot.scripts.lerobot_train \
  --policy.path="$INIT_POLICY" \
  --policy.repo_id=local/vla_jepa_green_v3 \
  --policy.push_to_hub=false \
  --policy.device=cuda \
  --policy.torch_dtype=bfloat16 \
  --policy.reinit_modules="$REINIT_MODULES" \
  --peft.method_type=lora \
  --peft.r=64 \
  --peft.target_modules="$LORA_TARGETS" \
  --peft.full_training_modules="$LORA_FULL_MODULES" \
  --dataset.repo_id="$DATASET_REPO" \
  --dataset.root="$DATASET_ROOT" \
  --rename_map="$RENAME_MAP" \
  --batch_size=1 \
  --steps="$STEPS" \
  --save_freq=2000 \
  --log_freq=50 \
  --num_workers=0 \
  --output_dir="$OUT" \
  --job_name=vla_jepa_green_v3 \
  --wandb.enable=false 2>&1 | tee -a "$LOG"

echo "[$(date)] training finished" | tee -a "$LOG"
echo "Checkpoints: $OUT/checkpoints" | tee -a "$LOG"
