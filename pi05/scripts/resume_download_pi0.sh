#!/usr/bin/env bash
# Resumable loop: keep calling snapshot_download until pi0_base fully cached.
# Same recipe as resume_download.sh (pi05): direct HF, retries resume the .incomplete blob.
source ~/miniconda3/etc/profile.d/conda.sh
conda activate hupy3.12
unset HF_ENDPOINT
export HF_HUB_DISABLE_TELEMETRY=1
BLOB="/home/zhoulin/.cache/huggingface/hub/models--lerobot--pi0_base/blobs"
for attempt in $(seq 1 500); do
  SZ=$(ls -la "$BLOB"/*.incomplete 2>/dev/null | awk '{print $5}' | head -1)
  [ -z "$SZ" ] && SZ=0
  echo "[$(date +%H:%M:%S)] attempt $attempt  downloaded=$SZ"
  if python - <<'PY' 2>&1; then
    from huggingface_hub import snapshot_download
    p = snapshot_download("lerobot/pi0_base", allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.model", "tokens*"])
    print("COMPLETE:", p)
    import os
    os._exit(0)
PY
  else
    echo "[$(date +%H:%M:%S)] failed, retrying in 10s"
    sleep 10
  fi
  if ls "$BLOB"/*.incomplete >/dev/null 2>&1; then :; else
    echo "no incomplete blobs left — download finished"
    break
  fi
done
