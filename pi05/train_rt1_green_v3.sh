#!/usr/bin/env bash
# Train the RT-1 policy on the green_in_box_v3 dataset.
#
# The dataset is the one used by the SmolVLA green_in_box_v3 deployment bundle
# (see good/run_smolvla_green_v3.sh). It lives under a "good/" prefix on disk even
# though older configs recorded the repo_id without it, so BOTH repo_id and root
# must use the good/ path.
#
# Usage:
#   ./train_rt1_green_v3.sh                  # default 30k steps on GPU 0
#   STEPS=60000 ./train_rt1_green_v3.sh      # longer run
#   TRAIN_GPU=1 ./train_rt1_green_v3.sh      # use another GPU
#   BATCH_SIZE=32 ./train_rt1_green_v3.sh    # larger batch (plenty of VRAM spare)
set -euo pipefail

PY=/home/zhoulin/miniconda3/envs/hupy3.12/bin/python
REPO=/home/zhoulin/hu/lerobot

DATASET_REPO_ID=hu43/good/green_in_box_v3_20260921_100555
DATASET_ROOT=/home/zhoulin/.cache/huggingface/lerobot/hu43/good/green_in_box_v3_20260921_100555

STEPS=${STEPS:-30000}
BATCH_SIZE=${BATCH_SIZE:-16}
SAVE_FREQ=${SAVE_FREQ:-5000}
NUM_WORKERS=${NUM_WORKERS:-4}
TRAIN_GPU=${TRAIN_GPU:-0}
OUTPUT_DIR=${OUTPUT_DIR:-$REPO/pi05/output_rt1_green_v3}

if [ ! -d "$DATASET_ROOT" ]; then
  echo "ERROR: dataset not found at $DATASET_ROOT" >&2
  exit 1
fi

cd "$REPO"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== RT-1 Training (green_in_box_v3) ==="
echo "Dataset:  $DATASET_ROOT"
echo "GPU:      $TRAIN_GPU"
echo "Steps:    $STEPS  (batch $BATCH_SIZE, save every $SAVE_FREQ)"
echo "Output:   $OUTPUT_DIR"
echo "Task:     把绿色方块放进盒子里"
echo "======================================"

CUDA_VISIBLE_DEVICES="$TRAIN_GPU" \
  "$PY" -m lerobot.scripts.lerobot_train \
    --dataset.repo_id="$DATASET_REPO_ID" \
    --dataset.root="$DATASET_ROOT" \
    --policy.type=rt1 \
    --policy.device=cuda \
    --policy.push_to_hub=false \
    --batch_size="$BATCH_SIZE" \
    --steps="$STEPS" \
    --save_freq="$SAVE_FREQ" \
    --num_workers="$NUM_WORKERS" \
    --log_freq=50 \
    --output_dir="$OUTPUT_DIR" \
    --job_name=rt1_green_v3 \
    --wandb.enable=false
