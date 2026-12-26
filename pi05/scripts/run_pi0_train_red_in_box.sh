#!/usr/bin/env bash
# Train pi0 (full finetune from pi0_base_bf16) on the red_in_box dataset.
# Same recipe as the successful pi05_red_in_box run: batch 4, 30K steps, GPU 1.
# Anti-freeze: low CPU priority (nice), background via nohup, num_workers capped.
set -euo pipefail

export PATH="/home/zhoulin/miniconda3/envs/hupy3.12/bin:$PATH"
cd /home/zhoulin/hu/lerobot

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=${TRAIN_GPU:-1}

exec nice -n 10 lerobot-train \
  --dataset.repo_id=hu43/red_in_box \
  --dataset.root=/home/zhoulin/.cache/huggingface/lerobot/hu43/red_in_box_20260915_151814 \
  --policy.path=/home/zhoulin/hu/lerobot/pi05/pi0_base_bf16 \
  --policy.dtype=bfloat16 \
  --policy.gradient_checkpointing=true \
  --peft.method_type=lora \
  --peft.r=16 \
  --policy.input_features='{"observation.state": {"type": "STATE", "shape": [6]}, "observation.images.left_wrist": {"type": "VISUAL", "shape": [3, 480, 640]}}' \
  --policy.output_features='{"action": {"type": "ACTION", "shape": [6]}}' \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --batch_size=2 \
  --steps=30000 \
  --policy.scheduler_decay_steps=30000 \
  --policy.scheduler_warmup_steps=1000 \
  --save_freq=5000 \
  --num_workers=0 \
  --log_freq=200 \
  --output_dir=pi05/output_pi0_red_in_box \
  --job_name=pi0_red_in_box \
  --wandb.enable=false
