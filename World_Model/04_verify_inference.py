#!/usr/bin/env python
"""Offline verification of the fine-tuned VLA-JEPA checkpoint (no robot needed).

Mirrors the exact loading path used by lerobot-rollout (rollout/context.py):
  base model from PeftConfig.base_model_name_or_path  ->  PeftModel.from_pretrained(ckpt)
then runs one inference on a real frame from the training dataset.

Usage:
  CKPT=<path to .../checkpoints/last/pretrained_model> python 04_verify_inference.py
"""

import os
import torch

CKPT = os.environ["CKPT"]
DEVICE = os.environ.get("VERIFY_DEVICE", "cuda")
TASK = os.environ.get("TASK", "把绿色方块放进盒子里")
DATASET_REPO = os.environ["DATASET_REPO"]
DATASET_ROOT = os.environ["DATASET_ROOT"]
RENAME_MAP = {"observation.images.left_wrist": "observation.images.image"}

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies import get_policy_class, make_pre_post_processors
from lerobot.processor import rename_stats
from peft import PeftConfig, PeftModel

print(f"checkpoint = {CKPT}", flush=True)

# --- 1. policy config + class -------------------------------------------------
policy_config = PreTrainedConfig.from_pretrained(CKPT)
policy_config.device = DEVICE
policy_class = get_policy_class(policy_config.type)
print(f"type={policy_config.type}  use_peft={policy_config.use_peft}  "
      f"action_dim={policy_config.action_dim} state_dim={policy_config.state_dim}", flush=True)

# --- 2. load base + PEFT adapter (same as rollout/context.py) -----------------
peft_config = PeftConfig.from_pretrained(CKPT)
print(f"base_model = {peft_config.base_model_name_or_path}", flush=True)
policy = policy_class.from_pretrained(peft_config.base_model_name_or_path, config=policy_config)
policy = PeftModel.from_pretrained(policy, CKPT, config=peft_config)
policy = policy.to(DEVICE).eval()
print("POLICY LOADED OK", flush=True)

# --- 3. processors (need dataset stats) --------------------------------------
dataset = LeRobotDataset(repo_id=DATASET_REPO, root=DATASET_ROOT)
dataset_stats = rename_stats(dataset.meta.stats, RENAME_MAP)
pre, post = make_pre_post_processors(
    policy_cfg=policy_config,
    pretrained_path=CKPT,
    dataset_stats=dataset_stats,
    preprocessor_overrides={
        "device_processor": {"device": DEVICE},
        "rename_observations_processor": {"rename_map": RENAME_MAP},
    },
)
print("PROCESSORS LOADED OK", flush=True)

# --- 4. one real frame from the training data --------------------------------
frame = dataset[0]
print("dataset frame keys:", [k for k in frame], flush=True)

obs = {
    "observation.images.left_wrist": frame["observation.images.left_wrist"],
    "observation.state": frame["observation.state"],
    "task": TASK,
}
transition = pre(obs)
action = policy.select_action(transition)
action = post(action)
a = action.detach().cpu().float()
print(f"\nACTION OK: shape={tuple(a.shape)} dtype={a.dtype}", flush=True)
print(f"action values = {[round(x, 3) for x in a.flatten().tolist()]}", flush=True)
print(f"action range  = [{a.min():.3f}, {a.max():.3f}]", flush=True)
print("\nVERIFY PASSED", flush=True)
