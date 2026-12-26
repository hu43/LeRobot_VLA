#!/usr/bin/env bash
# Download the VLA-JEPA pretrained weights + its two backbones into World_Model/hf_cache.
# Uses hf-mirror.com (huggingface.co is blocked). Nothing is written outside World_Model/.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

# Offline flags must be OFF for downloading.
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE 2>/dev/null || true

# The mirror redirects large files to cas-bridge.xethub.hf.co (Xet), which stalled
# mid-file. Force the classic HTTP downloader so partial files resume via Range.
export HF_HUB_DISABLE_XET=1

echo "HF_HOME     = $HF_HOME"
echo "HF_ENDPOINT = $HF_ENDPOINT"
mkdir -p "$HF_HOME"

"$PY" - <<'PY'
import os
from huggingface_hub import snapshot_download

repos = [
    "lerobot/VLA-JEPA-SimplerEnv",           # the VLA-JEPA policy weights (single-camera)
    "Qwen/Qwen3-VL-2B-Instruct",             # VLM backbone
    "facebook/vjepa2-vitl-fpc64-256",        # V-JEPA2 world-model encoder
]
for r in repos:
    print(f"==> downloading {r}", flush=True)
    p = snapshot_download(repo_id=r, endpoint=os.environ["HF_ENDPOINT"])
    print(f"    -> {p}", flush=True)
print("ALL DOWNLOADS DONE")
PY

echo "Cache size:"
du -sh "$HF_HOME" 2>/dev/null || true
