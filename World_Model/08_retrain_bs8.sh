#!/usr/bin/env bash
# Controlled VLA-JEPA retrain: batch_size=8, world model fully OFF.
#
# Why: the 60k-step bs=1 run plateaued (step-0 |err|≈3.9, chunk≈4.3 raw motor units,
# flat from step 2k to 60k — logs/fit_trend_output_vla_jepa_20260928_160247.txt).
# Two changes target that plateau:
#   1. batch_size 1 -> 8            (bs=1 at lr 1e-4 = extreme gradient noise)
#   2. enable_world_model=false     (skips the video-predictor forward entirely; its
#      loss no longer competes for the LoRA'd Qwen trunk, and dropping it from
#      full_training_modules saves its optimizer states)
# lr cosine decay is matched to STEPS so the schedule finishes with the run.
#
# Machine-safety (don't freeze the desktop):
#   - GPU auto-picked by most free VRAM (aborts unless >= 18 GiB free)
#   - nice -n 19 + ionice -c3, OMP/MKL threads capped at 4
#   - num_workers=0 (no dataloader RAM clones)
#   - RAM watchdog: SIGTERM training if MemAvailable < WATCHDOG_MB on 2 checks in a row
#   - CUDA OOM at bs=8 -> one automatic retry at bs=4
#
# When training ends (or is watchdog-killed) the latest checkpoint is scored with
# 05_check_fit.py so the step-0/chunk error is directly comparable with the old run.
#
# Usage:
#   ./08_retrain_bs8.sh                      # 20k steps @ bs 8
#   STEPS=30000 ./08_retrain_bs8.sh
#   TRAIN_GPU=1 BS=4 ./08_retrain_bs8.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd /home/zhoulin/hu/lerobot

STEPS="${STEPS:-20000}"
BS="${BS:-8}"
WATCHDOG_MB="${WATCHDOG_MB:-1200}"

if [ -z "${TRAIN_GPU:-}" ]; then
  TRAIN_GPU="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
    | awk -F', *' 'BEGIN{m=-1} {if ($2+0 > m) {m=$2+0; g=$1}} END{print g}')"
fi
FREE_MIB="$(nvidia-smi -i "$TRAIN_GPU" --query-gpu=memory.free --format=csv,noheader,nounits || echo 0)"
if [ "${FREE_MIB:-0}" -lt 18000 ]; then
  echo "ERROR: GPU $TRAIN_GPU has only ${FREE_MIB} MiB free (< 18000). Try TRAIN_GPU=<n>." >&2
  exit 1
fi
export CUDA_VISIBLE_DEVICES="$TRAIN_GPU"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MALLOC_TRIM_THRESHOLD_=0

# video_predictor never runs while enable_world_model=false -> keep it out of the optimizer
export LORA_FULL_MODULES='["action_model"]'

TS="$(date +%Y%m%d_%H%M%S)"
OUT="$WORLD_MODEL_DIR/output_vla_jepa_bs8_${TS}"
LOG="$WORLD_MODEL_DIR/logs/train_bs8_${TS}.log"
mkdir -p "$WORLD_MODEL_DIR/logs"

# train_attempt <bs> <out_dir> <log>  -> runs training in bg under the RAM watchdog,
# returns training's exit code. Must be called inside `if train_attempt ...`.
train_attempt() {
  local bs="$1" out="$2" log="$3"
  echo "[$(date)] attempt bs=$bs steps=$STEPS gpu=$TRAIN_GPU wm=OFF -> $out" | tee -a "$log"

  nice -n 19 ionice -c3 "$PY" -m lerobot.scripts.lerobot_train \
    --policy.path="$INIT_POLICY" \
    --policy.repo_id=local/vla_jepa_green_v3_bs8wm0 \
    --policy.push_to_hub=false \
    --policy.device=cuda \
    --policy.torch_dtype=bfloat16 \
    --policy.reinit_modules="$REINIT_MODULES" \
    --policy.enable_world_model=false \
    --policy.scheduler_decay_steps="$STEPS" \
    --peft.method_type=lora \
    --peft.r=64 \
    --peft.target_modules="$LORA_TARGETS" \
    --peft.full_training_modules="$LORA_FULL_MODULES" \
    --dataset.repo_id="$DATASET_REPO" \
    --dataset.root="$DATASET_ROOT" \
    --rename_map="$RENAME_MAP" \
    --batch_size="$bs" \
    --steps="$STEPS" \
    --save_freq=2000 \
    --log_freq=50 \
    --num_workers=0 \
    --output_dir="$out" \
    --job_name=vla_jepa_green_v3_bs8wm0 >> "$log" 2>&1 &
  local tpid=$!

  local strikes=0 avail
  while kill -0 "$tpid" 2>/dev/null; do
    avail="$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)"
    if [ -n "${avail:-}" ] && [ "$avail" -lt "$WATCHDOG_MB" ]; then
      strikes=$((strikes + 1))
      echo "[watchdog] MemAvailable=${avail}MB < ${WATCHDOG_MB}MB (strike ${strikes}/2)" | tee -a "$log"
      if [ "$strikes" -ge 2 ]; then
        echo "[watchdog] SIGTERM to training pid $tpid to protect the machine" | tee -a "$log"
        kill -TERM "$tpid" 2>/dev/null || true
        break
      fi
    else
      strikes=0
    fi
    sleep 20
  done

  wait "$tpid"
  return $?
}

TRAIN_RC=0
if train_attempt "$BS" "$OUT" "$LOG"; then
  :
else
  TRAIN_RC=$?
  if [ "$BS" -gt 4 ] && grep -qE "CUDA out of memory|OutOfMemoryError|CUDA error: out of memory" "$LOG"; then
    echo "[$(date)] bs=$BS hit CUDA OOM -> retrying once with bs=4" | tee -a "$LOG"
    BS=4
    OUT="${OUT}-b4"
    if train_attempt "$BS" "$OUT" "$LOG"; then
      TRAIN_RC=0
    else
      TRAIN_RC=$?
    fi
  fi
fi
echo "[$(date)] training finished rc=$TRAIN_RC (bs=$BS out=$OUT)" | tee -a "$LOG"

# --- score the latest checkpoint with 05_check_fit (comparable to the old run) ----
CKPT_LAST="$OUT/checkpoints/last/pretrained_model"
if [ ! -d "$CKPT_LAST" ]; then
  LATEST_NUM="$(ls -d "$OUT"/checkpoints/[0-9]*[0-9] 2>/dev/null | sort | tail -1 || true)"
  if [ -n "${LATEST_NUM:-}" ]; then
    CKPT_LAST="$LATEST_NUM/pretrained_model"
  fi
fi
if [ -d "$CKPT_LAST" ]; then
  FIT_LOG="$WORLD_MODEL_DIR/logs/fit_final_bs8_${TS}.log"
  echo "[$(date)] scoring $CKPT_LAST with 05_check_fit.py" | tee -a "$LOG"
  if CKPT="$CKPT_LAST" VERIFY_DEVICE=cuda "$PY" "$WORLD_MODEL_DIR/05_check_fit.py" > "$FIT_LOG" 2>&1; then
    echo "[fit] summary -> $FIT_LOG (old run reference: step0≈3.9 chunk≈4.3)" | tee -a "$LOG"
  else
    echo "[fit] 05_check_fit FAILED, see $FIT_LOG" | tee -a "$LOG"
  fi
else
  echo "[fit] no checkpoint found under $OUT — skipped" | tee -a "$LOG"
fi
echo "[$(date)] 08_retrain_bs8.sh done" | tee -a "$LOG"
