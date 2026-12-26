#!/usr/bin/env bash
# Deploy the locally trained pi0.5 (LoRA) "Clear the table." policy on the XLeRobot.
# Robot: xlerobot (dual SO101 + head/base motors), cameras head/left_wrist/right_wrist
# via udev symlinks (99-xlerobot.rules). The saved policy_preprocessor renames the
# camera keys to pi05's base_0_rgb / left_wrist_0_rgb / right_wrist_0_rgb automatically.
# Env: hupy3.12 (same env as training). GPU 1 — GPU 0 runs the CosyVoice TTS service.
set -euo pipefail

PY=/home/zhoulin/miniconda3/envs/hupy3.12/bin/python
export PATH="/home/zhoulin/miniconda3/envs/hupy3.12/bin:$PATH"
cd /home/zhoulin/hu/lerobot

CKPT=/home/zhoulin/hu/lerobot/pi05/output_clear_table/checkpoints/last/pretrained_model
if [ ! -d "$CKPT" ]; then
  echo "ERROR: checkpoint not found at $CKPT" >&2
  exit 1
fi

# DURATION_SEC / EPISODES overridable:  DURATION_SEC=120 ./run_pi05_clear_table.sh
DURATION_SEC=${DURATION_SEC:-60}

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_VISIBLE_DEVICES=${POLICY_GPU:-1} \
  "$PY" -m lerobot.scripts.lerobot_rollout \
  --strategy.type=base \
  --policy.path="$CKPT" \
  --policy.device=cuda \
  --robot.type=xlerobot \
  --robot.id=xlerobot \
  --robot.use_head=false \
  --robot.use_base=false \
  --task="Clear the table." \
  --rename_map='{"observation.images.head": "observation.images.base_0_rgb", "observation.images.left_wrist": "observation.images.left_wrist_0_rgb", "observation.images.right_wrist": "observation.images.right_wrist_0_rgb"}' \
  --duration="$DURATION_SEC" \
  --display_data=false
