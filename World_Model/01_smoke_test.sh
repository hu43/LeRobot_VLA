#!/usr/bin/env bash
# Smoke test: 2 training steps on green_in_box_v3 to validate the VLA-JEPA config
# (reinit + LoRA + world model) and measure peak VRAM before committing to a long run.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd /home/zhoulin/hu/lerobot

OUT="$WORLD_MODEL_DIR/smoke"
LOG="$WORLD_MODEL_DIR/logs/smoke_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$WORLD_MODEL_DIR/logs"

export CUDA_VISIBLE_DEVICES="${TRAIN_GPU:-0}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

echo "[$(date)] VLA-JEPA smoke test -> $OUT" | tee "$LOG"

set +e
"$PY" -m lerobot.scripts.lerobot_train \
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
  --steps=2 \
  --save_freq=2 \
  --log_freq=1 \
  --num_workers=0 \
  --output_dir="$OUT" \
  --job_name=vla_jepa_smoke \
  --wandb.enable=false 2>&1 | tee -a "$LOG"
RC=${PIPESTATUS[0]}
set -e

echo "[$(date)] exit code = $RC" | tee -a "$LOG"
exit $RC
