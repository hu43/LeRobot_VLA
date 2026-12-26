#!/usr/bin/env python
"""Resumable loop to download lerobot/pi0_base until fully cached (direct HF, no mirror)."""
import os
import time

if not os.environ.get("HF_ENDPOINT"):
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

BLOB = "/home/zhoulin/.cache/huggingface/hub/models--lerobot--pi0_base/blobs"

from huggingface_hub import snapshot_download

for attempt in range(1, 500):
    incomplete = [f for f in os.listdir(BLOB) if f.endswith(".incomplete")] if os.path.isdir(BLOB) else []
    sz = sum(os.path.getsize(os.path.join(BLOB, f)) for f in incomplete)
    print(f"[{time.strftime('%H:%M:%S')}] attempt {attempt}  downloading={sz}", flush=True)
    try:
        p = snapshot_download(
            "lerobot/pi0_base",
            allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.model", "tokens*"],
        )
        print("COMPLETE:", p, flush=True)
        break
    except KeyboardInterrupt:
        raise
    except Exception as e:
        print(f"failed: {type(e).__name__}: {e}", flush=True)
        time.sleep(10)
