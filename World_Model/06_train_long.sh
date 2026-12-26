#!/usr/bin/env bash
# VLA-JEPA fine-tune, v2 — fixes the undertraining that made the first run useless.
#
# What was wrong with run #1 (20k steps, batch 1):
#   * 20000 steps x batch 1 = 20000 samples over 27009 frames = 0.74 epochs.
#   * The vla_jepa recipe wants a 30k-step schedule (warmup 5000, decay 30000).
#     Because steps < decay_steps the scheduler AUTO-SCALED itself down to fit,
#     so the LR cosine bottomed out at decay_lr while the loss was still falling
#     (loss 0.14, grad_norm 0.4, lr pinned at 1e-5 at the last step).
#   * batch 1 => very noisy gradients.
# Result: the policy could not even reproduce ground-truth actions on TRAINING
# frames (05_check_fit.py: mean |err| 17 raw motor units; wrist_roll off by 2.9x
# its own motion std). It was not a camera or deploy problem.
#
# This run: batch 4 (~17.5GB, 2x the throughput of batch 1) and a cosine schedule
# that actually spans the whole run (decay_steps == steps, so no auto-shrink).
#
# Usage:
#   ./06_train_long.sh                 # GPU 1, 60k steps (~7h)
#   TRAIN_GPU=0 ./06_train_long.sh
#   STEPS=40000 ./06_train_long.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd /home/zhoulin/hu/lerobot

STEPS="${STEPS:-60000}"
BATCH="${BATCH:-4}"
WARMUP="${WARMUP:-2000}"
OUT="$WORLD_MODEL_DIR/output_vla_jepa_$(date +%Y%m%d_%H%M%S)"
LOG="$WORLD_MODEL_DIR/logs/train_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$WORLD_MODEL_DIR/logs"

export CUDA_VISIBLE_DEVICES="${TRAIN_GPU:-1}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

echo "[$(date)] VLA-JEPA v2 fine-tune: $STEPS steps x batch $BATCH -> $OUT" | tee "$LOG"
echo "epochs ~= $(python3 -c "print(round($STEPS*$BATCH/27009,2))")" | tee -a "$LOG"

nice -n 19 "$PY" -m lerobot.scripts.lerobot_train \
  --policy.path="$INIT_POLICY" \
  --policy.repo_id=local/vla_jepa_green_v3 \
  --policy.push_to_hub=false \
  --policy.device=cuda \
  --policy.torch_dtype=bfloat16 \
  --policy.reinit_modules="$REINIT_MODULES" \
  --policy.scheduler_warmup_steps="$WARMUP" \
  --policy.scheduler_decay_steps="$STEPS" \
  --policy.scheduler_decay_lr=1e-6 \
  --peft.method_type=lora \
  --peft.r=64 \
  --peft.target_modules="$LORA_TARGETS" \
  --peft.full_training_modules="$LORA_FULL_MODULES" \
  --dataset.repo_id="$DATASET_REPO" \
  --dataset.root="$DATASET_ROOT" \
  --rename_map="$RENAME_MAP" \
  --batch_size="$BATCH" \
  --steps="$STEPS" \
  --save_freq=2000 \
  --log_freq=100 \
  --num_workers=0 \
  --output_dir="$OUT" \
  --job_name=vla_jepa_green_v3 \
  --wandb.enable=false 2>&1 | tee -a "$LOG"

echo "[$(date)] training finished" | tee -a "$LOG"
echo "Checkpoints: $OUT/checkpoints" | tee -a "$LOG"
