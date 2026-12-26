#!/usr/bin/env bash
# Train ACT on hu43/green_in_box_merged (73 eps / 26415 frames, 单左臂+左腕相机).
# GPU 0: pi0 已退出 GPU 0; 注意该卡今天在计算负载下挂过两次, 如再挂机需重启并放弃此卡
set -euo pipefail

export PATH="/home/zhoulin/miniconda3/envs/hupy3.12/bin:$PATH"
cd /home/zhoulin/hu/lerobot

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=${TRAIN_GPU:-0}

exec nice -n 10 lerobot-train \
  --dataset.repo_id=hu43/green_in_box_merged \
  --dataset.root=/home/zhoulin/.cache/huggingface/lerobot/hu43/green_in_box_merged \
  --policy.type=act \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --batch_size=8 \
  --steps=100000 \
  --save_freq=10000 \
  --num_workers=4 \
  --log_freq=200 \
  --output_dir=pi05/output_act_green_in_box_merged \
  --job_name=act_green_in_box_merged \
  --wandb.enable=false
