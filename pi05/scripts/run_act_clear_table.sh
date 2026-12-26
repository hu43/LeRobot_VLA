#!/usr/bin/env bash
# Deploy the locally trained ACT "Clear the table." policy (wrist cameras only).
# ACT input features use dataset key names (observation.images.left_wrist/right_wrist),
# which match the rollout robot observation names directly — no rename_map needed.
# Head camera stays free for external observation. GPU 1 — GPU 0 runs the TTS service.
set -euo pipefail

PY=/home/zhoulin/miniconda3/envs/hupy3.12/bin/python
export PATH="/home/zhoulin/miniconda3/envs/hupy3.12/bin:$PATH"
cd /home/zhoulin/hu/lerobot

CKPT=/home/zhoulin/hu/lerobot/pi05/output_act_clear_table/checkpoints/last/pretrained_model
if [ ! -f "$CKPT/config.json" ]; then
  echo "ERROR: checkpoint not found at $CKPT" >&2
  exit 1
fi

# DURATION_SEC / EPISODES overridable:  DURATION_SEC=120 ./run_act_clear_table.sh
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
  --duration="$DURATION_SEC" \
  --display_data=false
