#!/usr/bin/env bash
# Deploy the locally trained pi0 (LoRA) "把红色方块放进盒子里" policy.
# Trained on hu43/red_in_box: single LEFT arm (so101_follower) + left wrist camera.
# Robot config must match record_single_arm.sh. GPU 1 — GPU 0 runs the TTS service.
set -euo pipefail

PY=/home/zhoulin/miniconda3/envs/hupy3.12/bin/python
export PATH="/home/zhoulin/miniconda3/envs/hupy3.12/bin:$PATH"
cd /home/zhoulin/hu/lerobot

CKPT=/home/zhoulin/hu/lerobot/pi05/output_pi0_red_in_box_merged/checkpoints/020000/pretrained_model
if [ ! -d "$CKPT" ]; then
  echo "ERROR: checkpoint not found at $CKPT" >&2
  exit 1
fi

# DURATION_SEC overridable:  DURATION_SEC=120 ./run_pi0_red_in_box.sh
DURATION_SEC=${DURATION_SEC:-90}

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_VISIBLE_DEVICES=${POLICY_GPU:-1} \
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
