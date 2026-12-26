#!/usr/bin/env bash
# pi0.5 LoRA training on single RTX 5090 (24GB) with native bf16.
# Quality-first: bf16 precision, LoRA r=64, batch=1, 120k steps.
# Anti-freeze: single process (peak RAM ~21GB < 30GB), nice 19, OMP=4.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${ROOT_DIR}/output_pi05_1x5090_${TIMESTAMP}"
LOG_FILE="${ROOT_DIR}/logs/pi05_1x5090_${TIMESTAMP}.log"
cd "$ROOT_DIR"

export PATH="/home/zhoulin/miniconda3/envs/hupy3.12/bin:$PATH"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export MALLOC_TRIM_THRESHOLD_=0

mkdir -p "$ROOT_DIR/logs"

echo "[$(date)] Starting pi0.5 training on 1x RTX 5090 (bf16, LoRA r=64, batch=1)" | tee "$LOG_FILE"
echo "Output: $OUT_DIR" | tee -a "$LOG_FILE"

exec nice -n 19 /home/zhoulin/miniconda3/envs/hupy3.12/bin/lerobot-train \
  --dataset.repo_id=hu43/green_in_box_v3_20260921_100555 \
  --dataset.root=/home/zhoulin/.cache/huggingface/lerobot/hu43/green_in_box_v3_20260921_100555 \
  --policy.path=/home/zhoulin/.cache/huggingface/hub/models--lerobot--pi05_base/snapshots/b211f3d44c36b6acfcf7ae94a64e8e96f75a64ba \
  --policy.dtype=bfloat16 \
  --policy.gradient_checkpointing=true \
  --peft.method_type=lora \
  --peft.r=64 \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --dataset.image_transforms.enable=true \
  --rename_map='{"observation.images.left_wrist": "observation.images.left_wrist_0_rgb"}' \
  --batch_size=1 \
  --steps=120000 \
  --policy.scheduler_warmup_steps=2000 \
  --policy.scheduler_decay_steps=120000 \
  --save_freq=5000 \
  --num_workers=0 \
  --log_freq=50 \
  --output_dir="$OUT_DIR" \
  --job_name=pi05_1x5090 \
  --wandb.enable=false
