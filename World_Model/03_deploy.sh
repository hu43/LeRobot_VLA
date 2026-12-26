#!/usr/bin/env bash
# Deploy the fine-tuned VLA-JEPA policy on the so101 arm + wrist camera.
#
# !!! FIXED 2026-09-28: this script used to point at /dev/video2, which is the
# HEAD / wide-angle camera, not the wrist camera. The policy is trained on the
# wrist view, so it was being fed a viewpoint it had never seen and responded by
# sitting still with a small jitter. Verified by capturing a frame from each
# device: /dev/video0 == /dev/left_wrist_cam is the gripper/wrist view and matches
# the training frames; /dev/video2 == /dev/head_cam is the wide desk view.
#
# The dataset (green_in_box_v3) was recorded by pi05/scripts/record_green_in_box.sh
# with: --robot.port=/dev/follower_arm --robot.id=xlerobot_left_arm and camera
# left_wrist at /dev/left_wrist_cam. The CAMERA is mirrored exactly (that is the
# verified bug fix). The ARM is not: /dev/follower_arm is not plugged in, so we use
# the connected /dev/ttyACM0 (previously deployed as xlerobot_right_arm). The user
# confirmed the arm swap is acceptable. Override ROBOT_PORT/ROBOT_ID to change it.
#
# Usage:
#   ./03_deploy.sh                  # default 120s, auto-picked GPU, latest checkpoint
#   CKPT_DIR=/path/to/pretrained_model ./03_deploy.sh
#   DURATION_SEC=60 POLICY_GPU=0 ./03_deploy.sh
#   ROBOT_PORT=/dev/follower_arm ROBOT_ID=xlerobot_left_arm ./03_deploy.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd /home/zhoulin/hu/lerobot

CKPT_STEP="${CKPT_STEP:-last}"
if [ -z "${CKPT_DIR:-}" ]; then
  LATEST_OUT="$(ls -dt "$WORLD_MODEL_DIR"/output_vla_jepa_* 2>/dev/null | head -1 || true)"
  if [ -z "$LATEST_OUT" ]; then
    echo "ERROR: no World_Model/output_vla_jepa_* found. Train first (./02_train.sh)." >&2
    exit 1
  fi
  CKPT_DIR="$LATEST_OUT/checkpoints/${CKPT_STEP}/pretrained_model"
fi

if [ ! -d "$CKPT_DIR" ]; then
  echo "ERROR: checkpoint not found: $CKPT_DIR" >&2
  exit 1
fi

DURATION_SEC="${DURATION_SEC:-120}"

# Pick the GPU with the most free memory unless POLICY_GPU is set. A hard-coded
# default is a trap here: the training run holds ~19 GB on one of the two cards.
if [ -z "${POLICY_GPU:-}" ]; then
  POLICY_GPU="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
    | awk -F', *' 'BEGIN{m=-1} {if ($2+0 > m) {m=$2+0; g=$1}} END{print g}')"
fi
FREE_MIB="$(nvidia-smi -i "$POLICY_GPU" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null || echo 0)"

# Arm: the recording arm (/dev/follower_arm, xlerobot_left_arm) is not plugged in;
# the arm that IS connected is /dev/ttyACM0, previously deployed as xlerobot_right_arm
# (same as the smolvla reference script). User confirmed the swap is acceptable.
ROBOT_PORT="${ROBOT_PORT:-/dev/ttyACM0}"
ROBOT_ID="${ROBOT_ID:-xlerobot_right_arm}"
# Use the stable udev symlink, NOT /dev/videoN: the N renumbers on every
# replug and the two identical Sonix cams swap between ports (bit us twice).
# Verified 2026-10-06: left_wrist_cam = port5-2 (gripper close-up), head_cam = port5-1 (wide).
CAM_DEV="${CAM_DEV:-/dev/left_wrist_cam}"
CAM_KEY="${CAM_KEY:-left_wrist}"              # dataset feature is observation.images.left_wrist

echo "=== VLA-JEPA Deployment ==="
echo "Checkpoint: $CKPT_DIR"
echo "GPU:        $POLICY_GPU  (${FREE_MIB} MiB free)"
echo "Duration:   ${DURATION_SEC}s"
echo "Task:       $TASK"
echo "Robot:      $ROBOT_PORT  id=$ROBOT_ID"
echo "Camera:     $CAM_DEV  (as '$CAM_KEY')"
echo "==========================="

if [ ! -e "$ROBOT_PORT" ]; then
  echo "ERROR: $ROBOT_PORT does not exist." >&2
  echo "       Current arms:" >&2
  ls -l /dev/*_arm /dev/ttyACM* 2>/dev/null >&2 || true
  exit 1
fi
if [ ! -e "$CAM_DEV" ]; then
  echo "ERROR: camera $CAM_DEV does not exist." >&2
  ls -l /dev/*_cam /dev/video* 2>/dev/null >&2 || true
  echo "       If the symlinks are gone (replug glitch), restore them with:" >&2
  echo "         sudo udevadm control --reload-rules && sudo udevadm trigger --subsystem-match=video4linux --subsystem-match=tty" >&2
  echo "       Physical ports: /dev/v4l/by-path/*usb-0:1* = head cam, *usb-0:2* = wrist cam" >&2
  exit 1
fi

if [ "${FREE_MIB:-0}" -lt 10000 ]; then
  echo "WARNING: GPU $POLICY_GPU has only ${FREE_MIB} MiB free; loading may OOM." >&2
  echo "         Pick another with POLICY_GPU=<n> ./03_deploy.sh" >&2
fi

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_VISIBLE_DEVICES="${POLICY_GPU}" \
  "$PY" -m lerobot.scripts.lerobot_rollout \
  --strategy.type=base \
  --policy.path="$CKPT_DIR" \
  --policy.device=cuda \
  --rename_map="{\"observation.images.${CAM_KEY}\": \"observation.images.image\"}" \
  --robot.type=so101_follower \
  --robot.port="$ROBOT_PORT" \
  --robot.id="$ROBOT_ID" \
  --robot.calibration_dir=/home/zhoulin/.cache/huggingface/lerobot/calibration/robots/so101_follower \
  --robot.cameras="{ ${CAM_KEY}: {type: opencv, index_or_path: ${CAM_DEV}, width: 640, height: 480, fps: 30, color_mode: RGB, rotation: 0, backend: V4L2, fourcc: MJPG}}" \
  --task="$TASK" \
  --duration="$DURATION_SEC" \
  --display_data=false
