#!/usr/bin/env bash
# Train pi0 (enhanced LoRA r=64) on the MERGED green_in_box dataset.
# 3 sessions merged: 20 + 33 + 20 = 73 eps / 26415 frames.
# Full finetune is impossible on 24G (AdamW states ~40G, no bitsandbytes here),
# so LoRA r=64 is the strongest fit within VRAM. Dual 5090 D (batch 4 per GPU).
# Anti-freeze: low CPU priority (nice), nohup background, num_workers=0.
set -euo pipefail

export PATH="/home/zhoulin/miniconda3/envs/hupy3.12/bin:$PATH"
cd /home/zhoulin/hu/lerobot

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=${TRAIN_GPU:-0,1}

exec nice -n 10 accelerate launch \
  --multi_gpu \
  --num_processes=2 \
  $(which lerobot-train) \
  --dataset.repo_id=hu43/green_in_box_merged \
  --dataset.root=/home/zhoulin/.cache/huggingface/lerobot/hu43/green_in_box_merged \
  --policy.path=/home/zhoulin/hu/lerobot/pi05/pi0_base_bf16 \
  --policy.dtype=bfloat16 \
  --policy.gradient_checkpointing=true \
  --peft.method_type=lora \
  --peft.r=64 \
  --policy.input_features='{"observation.state": {"type": "STATE", "shape": [6]}, "observation.images.left_wrist": {"type": "VISUAL", "shape": [3, 480, 640]}}' \
  --policy.output_features='{"action": {"type": "ACTION", "shape": [6]}}' \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --dataset.image_transforms.enable=true \
  --batch_size=4 \
  --steps=60000 \
  --policy.scheduler_warmup_steps=1000 \
  --policy.scheduler_decay_steps=60000 \
  --save_freq=5000 \
  --num_workers=0 \
  --log_freq=200 \
  --output_dir=pi05/output_pi0_green_in_box \
  --job_name=pi0_green_in_box \
  --wandb.enable=false
