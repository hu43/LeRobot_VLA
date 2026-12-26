#!/usr/bin/env python
"""Convert pi0_base model.safetensors f32 -> bf16, one tensor at a time (low peak RAM)."""
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SRC = Path("/home/zhoulin/.cache/huggingface/hub/models--lerobot--pi0_base/snapshots/25c379b52ba2ff8788cab921758a3cc3fe3f77f2")
DST = Path("/home/zhoulin/hu/lerobot/pi05/pi0_base_bf16")
DST.mkdir(parents=True, exist_ok=True)

tensors = {}
with safe_open(SRC / "model.safetensors", framework="pt") as f:
    meta = f.metadata()
    for i, k in enumerate(f.keys()):
        t = f.get_tensor(k).to(torch.bfloat16)
        tensors[k] = t.contiguous()
        if i % 50 == 0:
            print(f"{i} tensors converted", flush=True)

save_file(tensors, str(DST / "model.safetensors"), metadata=meta)
for name in ("config.json", "policy_preprocessor.json", "policy_postprocessor.json"):
    p = SRC / name
    if p.exists():
        shutil.copy(p, DST / name)
print("DONE", DST)
