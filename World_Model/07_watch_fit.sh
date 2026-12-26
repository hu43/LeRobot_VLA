#!/usr/bin/env bash
# Watch a training run and score every new checkpoint with 05_check_fit.py.
#
# The fit score (mean |pred - gt| in raw motor units, on TRAINING frames) is the
# metric that actually predicts deploy success. Run #1 scored ~17.1 and did not
# work. Watch this number fall; deploy the first checkpoint that is clearly good.
#
# Usage:
#   RUN_DIR=output_vla_jepa_20260928_160247 ./07_watch_fit.sh
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

RUN_DIR="${RUN_DIR:?set RUN_DIR to the output_vla_jepa_* dir}"
CKPT_ROOT="$WORLD_MODEL_DIR/$RUN_DIR/checkpoints"
TREND="$WORLD_MODEL_DIR/logs/fit_trend_${RUN_DIR##*/}.txt"
mkdir -p "$WORLD_MODEL_DIR/logs"

# Score on GPU 0 (training holds GPU 1) so we never OOM the trainer.
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

echo "# fit trend for $RUN_DIR   (lower is better)" | tee -a "$TREND"

seen=""
while true; do
  for d in $(ls -d "$CKPT_ROOT"/*/ 2>/dev/null | grep -vE "/last/" | sort -t/ -k1); do
    step=$(basename "$d")
    [[ "$seen" == *" $step "* ]] && continue
    # only score a checkpoint once its weights are fully written
    [[ -f "$d/pretrained_model/adapter_model.safetensors" ]] || continue
    out=$(CKPT="$d/pretrained_model" N_SAMPLES=8 "$PY" "$WORLD_MODEL_DIR/05_check_fit.py" 2>&1 \
          | grep -E "STEP-0 mean|chunk mean")
    s0=$(echo "$out" | grep -oE "STEP-0 mean \|err\| = [0-9.]+" | grep -oE "[0-9.]+")
    ck=$(echo "$out" | grep -oE "chunk mean \|err\| = [0-9.]+" | grep -oE "[0-9.]+")
    printf "step %-8s step0|err|=%-7s chunk|err|=%s\n" "$step" "${s0:-?}" "${ck:-?}" | tee -a "$TREND"
    seen="$seen $step "
  done
  # stop once training is gone and we have scored the final checkpoint
  if ! pgrep -f "lerobot_train.*$RUN_DIR" >/dev/null 2>&1; then
    echo "training process for $RUN_DIR is gone; final pass done" | tee -a "$TREND"
    break
  fi
  sleep 300
done
