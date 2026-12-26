#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$ROOT_DIR/.." && pwd)"
LOG_DIR="$ROOT_DIR/logs"
mkdir -p "$LOG_DIR"

# Use existing envs without creating or modifying them.
# Local uses the system env; remote must use the isolated clone created under /home/asano/hu/lerobot/pi05.
LOCAL_HUPY_ENV=${LOCAL_HUPY_ENV:-hupy3.12}
REMOTE_HUPY_ENV=${REMOTE_HUPY_ENV:-/home/asano/hu/lerobot/pi05/hupy3.12-clone}

SKIP_SYNC=${SKIP_SYNC:-0}
LOCAL_HOST="$(hostname -I 2>/dev/null | awk '{print $1}')"
REMOTE_USER="asano"
REMOTE_HOST="192.168.110.4"
REMOTE_USER_HOST="${REMOTE_USER}@${REMOTE_HOST}"
REMOTE_REPO="/src/hu/lerobot"
REMOTE_PI05="${REMOTE_REPO}/pi05"
REMOTE_CACHE="/home/${REMOTE_USER}/.cache/huggingface"
MASTER_PORT="29500"

LOCAL_DATASET="$HOME/.cache/huggingface/lerobot/hu43/green_in_box_v3_20260921_100555"
LOCAL_MODEL="$HOME/.cache/huggingface/hub/models--lerobot--pi05_base/snapshots/b211f3d44c36b6acfcf7ae94a64e8e96f75a64ba"
REMOTE_DATASET="${REMOTE_CACHE}/lerobot/hu43/green_in_box_v3_20260921_100555"
REMOTE_MODEL="${REMOTE_CACHE}/hub/models--lerobot--pi05_base/snapshots/b211f3d44c36b6acfcf7ae94a64e8e96f75a64ba"

log(){
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_DIR/pi05_multinode.log"
}

check_cmd(){
  command -v "$1" >/dev/null 2>&1 || { echo "missing required command: $1" >&2; exit 1; }
}

check_cmd rsync
check_cmd sshpass

log "LOCAL_HOST=$LOCAL_HOST"
log "REMOTE_HOST=$REMOTE_HOST"
log "REPO_DIR=$REPO_DIR"
log "LOCAL_DATASET=$LOCAL_DATASET"
log "LOCAL_MODEL=$LOCAL_MODEL"


sshpass -p 'asano' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/tmp/known_hosts "${REMOTE_USER_HOST}" 'bash -lc "mkdir -p /src/hu/lerobot/pi05 /home/asano/.cache/huggingface/lerobot/hu43 /home/asano/.cache/huggingface/hub"' 

if [ "$SKIP_SYNC" -ne 1 ]; then
  log "Syncing repo to remote host (minimal: src, pi05, scripts, packaging files)"
  # Default: do NOT sync dataset or model (large). Set SYNC_DATASET=1 or SYNC_MODEL=1 to enable.
  SYNC_DATASET=${SYNC_DATASET:-0}
  SYNC_MODEL=${SYNC_MODEL:-0}

  rsync -a --prune-empty-dirs --info=progress2 \
    --include='src/' --include='src/***' \
    --include='pi05/' --include='pi05/***' \
    --include='scripts/lerobot_train.py' \
    --include='pyproject.toml' --include='setup.py' --include='setup.cfg' --include='requirements.txt' \
    --exclude='*' \
    "$REPO_DIR/" "${REMOTE_USER_HOST}:${REMOTE_REPO}/"

  if [ "$SYNC_DATASET" -eq 1 ]; then
    log "Syncing dataset to remote host (SYNC_DATASET=1)"
    rsync -a --info=progress2 "$LOCAL_DATASET/" "${REMOTE_USER_HOST}:${REMOTE_DATASET}/"
  else
    log "Skipping dataset sync (set SYNC_DATASET=1 to enable)"
  fi

  if [ "$SYNC_MODEL" -eq 1 ]; then
    log "Syncing official pi05 base weights to remote host (SYNC_MODEL=1)"
    rsync -a --info=progress2 "$LOCAL_MODEL/" "${REMOTE_USER_HOST}:${REMOTE_MODEL}/"
  else
    log "Skipping model sync (set SYNC_MODEL=1 to enable)"
  fi
else
  log "SKIP_SYNC=1: skipping repo/dataset/model sync to remote host"
fi

log "Ensuring remote conda env exists (will NOT create or modify env)"
sshpass -p 'asano' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/tmp/known_hosts "${REMOTE_USER_HOST}" "bash -lc 'source /home/asano/miniconda3/etc/profile.d/conda.sh; if [ -x \"${REMOTE_HUPY_ENV}/bin/python\" ]; then conda activate \"${REMOTE_HUPY_ENV}\"; else echo \"Remote env ${REMOTE_HUPY_ENV} not found — aborting to avoid modifying remote environments\" >&2; exit 1; fi; python -V; cd /src/hu/lerobot'"

log "Preparing launch script on remote host"
cat > "$LOG_DIR/remote_pi05_train.sh" <<REMOTE_SH
#!/usr/bin/env bash
set -euo pipefail
source /home/asano/miniconda3/etc/profile.d/conda.sh
conda activate ${REMOTE_HUPY_ENV}
cd /src/hu/lerobot
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_SOCKET_IFNAME=eth0
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1
export CUDA_VISIBLE_DEVICES=3,4,5
nice -n 10 accelerate launch \
  --multi_gpu \
  --num_processes=3 \
  --num_machines=2 \
  --machine_rank=1 \
  --main_process_ip=${LOCAL_HOST} \
  --main_process_port=${MASTER_PORT} \
  \$(which lerobot-train) \
  --dataset.repo_id=hu43/green_in_box_v3_20260921_100555 \
  --dataset.root=/home/asano/.cache/huggingface/lerobot/hu43/green_in_box_v3_20260921_100555 \
  --policy.path=/home/asano/.cache/huggingface/hub/models--lerobot--pi05_base/snapshots/b211f3d44c36b6acfcf7ae94a64e8e96f75a64ba \
  --policy.dtype=bfloat16 \
  --policy.gradient_checkpointing=true \
  --peft.method_type=lora \
  --peft.r=64 \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --dataset.image_transforms.enable=true \
  --batch_size=1 \
  --steps=120000 \
  --policy.scheduler_warmup_steps=2000 \
  --policy.scheduler_decay_steps=120000 \
  --save_freq=5000 \
  --num_workers=0 \
  --log_freq=50 \
  --output_dir=/src/hu/lerobot/pi05/output_pi05_green_in_box_multinode \
  --job_name=pi05_green_in_box_multinode \
  --wandb.enable=false
REMOTE_SH
chmod +x "$LOG_DIR/remote_pi05_train.sh"

sshpass -p 'asano' scp -o StrictHostKeyChecking=no -o UserKnownHostsFile=/tmp/known_hosts "$LOG_DIR/remote_pi05_train.sh" "${REMOTE_USER_HOST}:${REMOTE_PI05}/remote_pi05_train.sh"

log "Starting remote 3xV100 worker"
sshpass -p 'asano' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/tmp/known_hosts "${REMOTE_USER_HOST}" 'bash -lc "mkdir -p /src/hu/lerobot/pi05/logs && cd /src/hu/lerobot/pi05 && nohup bash ./remote_pi05_train.sh > /src/hu/lerobot/pi05/logs/remote_pi05_train.log 2>&1 & echo \$! > /src/hu/lerobot/pi05/logs/remote_pi05_train.pid"' 

log "Starting local 2x5090 worker"
nohup bash -lc "
  source /home/zhoulin/miniconda3/etc/profile.d/conda.sh
  conda activate ${LOCAL_HUPY_ENV}
  cd /home/zhoulin/hu/lerobot
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  export NCCL_SOCKET_IFNAME=eth0
  export NCCL_IB_DISABLE=1
  export NCCL_P2P_DISABLE=1
  export CUDA_VISIBLE_DEVICES=0,1
  nice -n 19 accelerate launch \
    --multi_gpu \
    --num_processes=2 \
    --num_machines=2 \
    --machine_rank=0 \
    --main_process_ip=${LOCAL_HOST} \
    --main_process_port=${MASTER_PORT} \
    $(which lerobot-train) \
    --dataset.repo_id=hu43/green_in_box_v3_20260921_100555 \
    --dataset.root=/home/zhoulin/.cache/huggingface/lerobot/hu43/green_in_box_v3_20260921_100555 \
    --policy.path=/home/zhoulin/.cache/huggingface/hub/models--lerobot--pi05_base/snapshots/b211f3d44c36b6acfcf7ae94a64e8e96f75a64ba \
    --policy.dtype=bfloat16 \
    --policy.gradient_checkpointing=true \
    --peft.method_type=lora \
    --peft.r=64 \
    --policy.device=cuda \
    --policy.push_to_hub=false \
    --dataset.image_transforms.enable=true \
    --batch_size=1 \
    --steps=120000 \
    --policy.scheduler_warmup_steps=2000 \
    --policy.scheduler_decay_steps=120000 \
    --save_freq=5000 \
    --num_workers=0 \
    --log_freq=50 \
    --output_dir=/home/zhoulin/hu/lerobot/pi05/output_pi05_green_in_box_multinode \
    --job_name=pi05_green_in_box_multinode \
    --wandb.enable=false
  " > "$LOG_DIR/local_pi05_train.log" 2>&1 &

log "Training launched. Logs:"
log "  local: $LOG_DIR/local_pi05_train.log"
log "  remote: /src/hu/lerobot/pi05/logs/remote_pi05_train.log"
log "  main process IP: $LOCAL_HOST, MASTER_PORT: $MASTER_PORT"
log "  NOTE: if local system becomes unstable, kill the local background process and continue on remote-only training."
