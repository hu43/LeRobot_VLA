#!/usr/bin/env python
"""Generic variant of 05_check_fit.py: score ANY lerobot policy checkpoint against
ground-truth dataset actions on TRAINING frames.

Differences from 05_check_fit.py (which is VLA-JEPA+PEFT specific):
  - RENAME_MAP comes from env (default: identity) and the preprocessor's own saved
    rename step is only overridden when a non-empty RENAME_MAP is given, so policies
    with internal key renames (e.g. smolvla left_wrist->camera1) keep theirs.
  - PEFT/adapter loading is skipped when the checkpoint has no adapter_config.json.

Usage:
  CKPT=<checkpoint>/pretrained_model python 05b_check_fit_generic.py
"""

import json
import os

import torch

CKPT = os.environ["CKPT"]
DEVICE = os.environ.get("VERIFY_DEVICE", "cuda")
TASK = os.environ.get("TASK", "把绿色方块放进盒子里")
DATASET_REPO = os.environ["DATASET_REPO"]
DATASET_ROOT = os.environ["DATASET_ROOT"]
N_SAMPLES = int(os.environ.get("N_SAMPLES", "20"))
RENAME_MAP = json.loads(os.environ.get("RENAME_MAP", "{}"))

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies import get_policy_class, make_pre_post_processors
from lerobot.processor import rename_stats

policy_config = PreTrainedConfig.from_pretrained(CKPT)
policy_config.device = DEVICE
policy_class = get_policy_class(policy_config.type)

if os.path.exists(os.path.join(CKPT, "adapter_config.json")):
    from peft import PeftConfig, PeftModel

    peft_config = PeftConfig.from_pretrained(CKPT)
    policy = policy_class.from_pretrained(peft_config.base_model_name_or_path, config=policy_config)
    policy = PeftModel.from_pretrained(policy, CKPT, config=peft_config)
else:
    policy = policy_class.from_pretrained(CKPT, config=policy_config)
policy = policy.to(DEVICE).eval()
print(f"LOADED type={policy_config.type}  chunk_size={policy_config.chunk_size}  "
      f"n_action_steps={policy_config.n_action_steps}", flush=True)

dataset = LeRobotDataset(repo_id=DATASET_REPO, root=DATASET_ROOT)
dataset_stats = rename_stats(dataset.meta.stats, RENAME_MAP)
overrides = {"device_processor": {"device": DEVICE}}
if RENAME_MAP:
    overrides["rename_observations_processor"] = {"rename_map": RENAME_MAP}
pre, post = make_pre_post_processors(
    policy_cfg=policy_config,
    pretrained_path=CKPT,
    dataset_stats=dataset_stats,
    preprocessor_overrides=overrides,
)

# --- action statistics of the dataset (raw motor units) -----------------------
all_a = torch.stack([dataset[i]["action"].float() for i in range(0, len(dataset), 137)])
print("\nDATASET action stats (raw motor units):")
print(f"  std  = {[round(x,1) for x in all_a.std(0).tolist()]}", flush=True)

names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
chunk = policy_config.chunk_size
IMG_KEY = "observation.images.left_wrist"

# --- sample frames that are at least `chunk` from an episode end ---------------
ep_idx = dataset.hf_dataset["episode_index"]
n = len(dataset)
starts, ends = [], []
cur = int(ep_idx[0])
s = 0
for i in range(1, n):
    e = int(ep_idx[i])
    if e != cur:
        starts.append(s); ends.append(i - 1); cur = e; s = i
starts.append(s); ends.append(n - 1)

step = max(1, len(starts) // N_SAMPLES)
picks = []
for k in range(0, len(starts), step):
    s, e = starts[k], ends[k]
    if e - s >= chunk:
        picks.append((s + (e - s) // 2, e))
picks = picks[:N_SAMPLES]

errs = []
print(f"\n{'frame':>7} {'k0|err|':>8} {'chunk|err|':>11} {'max|err|':>9}", flush=True)
for f, f_end in picks:
    frame = dataset[f]
    obs = {
        IMG_KEY: frame[IMG_KEY],
        "observation.state": frame["observation.state"],
        "task": TASK,
    }
    with torch.no_grad():
        policy.reset()
        pred = post(policy.predict_action_chunk(pre(obs))).detach().cpu().float()
    if pred.dim() == 3:
        pred = pred[0]
    nsteps = min(pred.shape[0], f_end - f + 1)
    pred, gt = pred[:nsteps], torch.stack(
        [dataset[f + j]["action"].float() for j in range(nsteps)]
    )
    err = (pred - gt).abs()
    errs.append(err)
    print(f"{f:>7} {err[0].mean():>8.2f} {err.mean():>11.2f} {err.max():>9.1f}", flush=True)

E = torch.stack(errs)
per_joint = E.mean(dim=(0, 1))
print("\n==== SUMMARY (all sampled frames) ====")
print(f"chunk mean |err| = {E.mean():.2f}  (raw motor units)")
print(f"chunk max  |err| = {E.max():.1f}")
print(f"STEP-0 mean |err| = {E[:, 0, :].mean():.2f}   <-- the number that predicts deploy")
for i, nm in enumerate(names):
    rel = per_joint[i] / (all_a[:, i].std() + 1e-6)
    print(f"  {nm:>14}: chunk mean|err|={per_joint[i]:6.2f}   ({rel:5.2f}x std)")
per_step = E.mean(dim=(0, 2))
print("\nPer chunk-step mean|err|:")
print("  " + "  ".join(f"k={k}:{v:5.2f}" for k, v in enumerate(per_step.tolist())))
