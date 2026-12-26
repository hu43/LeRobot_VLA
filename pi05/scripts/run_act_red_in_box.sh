#!/usr/bin/env bash
# Deploy the ACT policy trained on hu43/red_in_box (single left arm + left wrist camera).
# Robot config must match record_single_arm.sh (so101_follower, /dev/follower_arm, left_wrist cam).
# GPU 1 — GPU 0 runs the TTS service.
set -euo pipefail

PY=/home/zhoulin/miniconda3/envs/hupy3.12/bin/python
export PATH="/home/zhoulin/miniconda3/envs/hupy3.12/bin:$PATH"
cd /home/zhoulin/hu/lerobot

CKPT=/home/zhoulin/hu/lerobot/pi05/output_act_red_in_box/checkpoints/last/pretrained_model
if [ ! -f "$CKPT/config.json" ]; then
  echo "ERROR: checkpoint not found at $CKPT" >&2
  exit 1
fi

# DURATION_SEC overridable:  DURATION_SEC=120 ./run_act_red_in_box.sh
DURATION_SEC=${DURATION_SEC:-90}

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
CUDA_VISIBLE_DEVICES=${POLICY_GPU:-0} \
  "$PY" -m lerobot.scripts.lerobot_rollout \
  --strategy.type=base \
  --policy.path="$CKPT" \
  --policy.device=cuda \
  --robot.type=so101_follower \
  --robot.port=/dev/follower_arm \
  --robot.id=xlerobot_left_arm \
  --robot.cameras='{ left_wrist: {type: opencv, index_or_path: /dev/left_wrist_cam, width: 640, height: 480, fps: 30, color_mode: RGB, rotation: 0, backend: V4L2, fourcc: MJPG}}' \
  --task="把红色方块放进盒子里" \
  --duration="$DURATION_SEC" \
  --display_data=false
