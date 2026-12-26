#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${ROOT_DIR}/output_pi05_green_in_box_local_$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${ROOT_DIR}/logs/pi05_green_in_box_local_$(date +%Y%m%d_%H%M%S).log"
cd "$ROOT_DIR"

export PATH="/home/zhoulin/miniconda3/envs/hupy3.12/bin:$PATH"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0,1
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

mkdir -p "$ROOT_DIR/logs"

exec nice -n 10 accelerate launch \
  --multi_gpu \
  --num_processes=2 \
  /home/zhoulin/miniconda3/envs/hupy3.12/bin/lerobot-train \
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
  --batch_size=2 \
  --steps=120000 \
  --policy.scheduler_warmup_steps=2000 \
  --policy.scheduler_decay_steps=120000 \
  --save_freq=5000 \
  --num_workers=0 \
  --log_freq=50 \
  --output_dir="$OUT_DIR" \
  --job_name=pi05_green_in_box_local \
  --wandb.enable=false
