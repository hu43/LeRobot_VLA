#!/usr/bin/env python
"""Stage-by-stage RSS probe of pi0 policy loading (no training)."""
import gc
import os
import resource
import time

import psutil

PROC = psutil.Process(os.getpid())


def rss_mb():
    return PROC.memory_info().rss / 1024 / 1024


def mark(stage):
    gc.collect()
    print(f"[{time.strftime('%H:%M:%S')}] {stage}: RSS={rss_mb():.0f}MB peak={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f}MB", flush=True)


mark("start")
import torch

from lerobot.policies.pi0.configuration_pi0 import PI0Config
from lerobot.policies.pi0.modeling_pi0 import PI0Policy

mark("imports")

cfg = PI0Config(
    dtype="bfloat16",
    input_features={
        "observation.images.left_wrist_0_rgb": {"type": "VISUAL", "shape": [3, 224, 224]},
        "observation.images.right_wrist_0_rgb": {"type": "VISUAL", "shape": [3, 224, 224]},
        "observation.state": {"type": "STATE", "shape": [32]},
    },
    output_features={"action": {"type": "ACTION", "shape": [12]}},
)
mark("config")

policy = PI0Policy(cfg)
mark("model constructed")

policy = PI0Policy.from_pretrained(
    "/home/zhoulin/hu/lerobot/pi05/pi0_base_bf16", config=cfg
)
mark("weights loaded")

policy.to("cuda")
mark("on cuda")
