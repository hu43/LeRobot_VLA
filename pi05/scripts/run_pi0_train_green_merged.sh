#!/usr/bin/env bash
# Train pi0 on the MERGED green_in_box dataset (73 eps / 26415 frames).
# Same recipe as run_pi0_train_merged.sh; only dataset/output differ.
# Anti-freeze: low CPU priority (nice), background via nohup, num_workers capped.
set -euo pipefail

export PATH="/home/zhoulin/miniconda3/envs/hupy3.12/bin:$PATH"
cd /home/zhoulin/hu/lerobot

# 单卡 GPU 1: GPU 0 跑计算会挂(nvidia-modeset "Error while waiting for GPU progress", 两次实测), 不要再用 GPU 0
# 质量: LoRA r=64 (r=16 部署效果不如 ACT, 提高可训参数)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=${TRAIN_GPU:-1}

exec nice -n 10 lerobot-train \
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
  --batch_size=4 \
  --steps=30000 \
  --policy.scheduler_decay_steps=30000 \
  --policy.scheduler_warmup_steps=1000 \
  --save_freq=5000 \
  --num_workers=0 \
  --log_freq=200 \
  --output_dir=pi05/output_pi0_green_in_box_merged \
  --job_name=pi0_green_in_box_merged \
  --wandb.enable=false
