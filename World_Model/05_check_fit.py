#!/usr/bin/env python
"""Diagnostic: does the fine-tuned policy reproduce GROUND-TRUTH actions on TRAINING frames?

If the predicted chunk is close to the dataset action -> the policy fit the data and the
problem is deployment (timing / normalization / control loop).
If it is far -> the policy is undertrained / broken.

Runs entirely offline; nothing outside World_Model/ is touched.

Usage:
  CKPT=<.../checkpoints/last/pretrained_model> python 05_check_fit.py
"""

import os

import torch

CKPT = os.environ["CKPT"]
DEVICE = os.environ.get("VERIFY_DEVICE", "cuda")
TASK = os.environ.get("TASK", "把绿色方块放进盒子里")
DATASET_REPO = os.environ["DATASET_REPO"]
DATASET_ROOT = os.environ["DATASET_ROOT"]
N_SAMPLES = int(os.environ.get("N_SAMPLES", "20"))
RENAME_MAP = {"observation.images.left_wrist": "observation.images.image"}

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies import get_policy_class, make_pre_post_processors
from lerobot.processor import rename_stats
from peft import PeftConfig, PeftModel

policy_config = PreTrainedConfig.from_pretrained(CKPT)
policy_config.device = DEVICE
policy_class = get_policy_class(policy_config.type)

peft_config = PeftConfig.from_pretrained(CKPT)
policy = policy_class.from_pretrained(peft_config.base_model_name_or_path, config=policy_config)
policy = PeftModel.from_pretrained(policy, CKPT, config=peft_config)
policy = policy.to(DEVICE).eval()
print(f"LOADED  chunk_size={policy_config.chunk_size}  n_action_steps={policy_config.n_action_steps}",
      flush=True)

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

# --- action statistics of the dataset (raw motor units) -----------------------
all_a = torch.stack([dataset[i]["action"].float() for i in range(0, len(dataset), 137)])
print("\nDATASET action stats (raw motor units):")
print(f"  min  = {[round(x,1) for x in all_a.min(0).values.tolist()]}")
print(f"  max  = {[round(x,1) for x in all_a.max(0).values.tolist()]}")
print(f"  std  = {[round(x,1) for x in all_a.std(0).tolist()]}", flush=True)

names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
chunk = policy_config.chunk_size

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
        picks.append((s + (e - s) // 2, e))   # (middle of episode, episode end)
picks = picks[:N_SAMPLES]

errs = []
print(f"\n{'frame':>7} {'k0|err|':>8} {'chunk|err|':>11} {'max|err|':>9}   per-joint k0 |err|",
      flush=True)
for f, f_end in picks:
    frame = dataset[f]
    obs = {
        "observation.images.left_wrist": frame["observation.images.left_wrist"],
        "observation.state": frame["observation.state"],
        "task": TASK,
    }
    # NOTE: do NOT use select_action here. It caches an n_action_steps-long chunk in
    # _queues[ACTION] and pops one entry per call, so calling it once per (unrelated)
    # frame returns a stale action predicted from a *different* frame for 6 of every 7
    # calls. predict_action_chunk always recomputes.
    with torch.no_grad():
        policy.reset()
        pred = post(policy.predict_action_chunk(pre(obs))).detach().cpu().float()
    if pred.dim() == 3:            # [batch, chunk, dim] -> [chunk, dim]
        pred = pred[0]
    nsteps = min(pred.shape[0], f_end - f + 1)   # stay inside the episode
    pred, gt = pred[:nsteps], torch.stack(
        [dataset[f + j]["action"].float() for j in range(nsteps)]
    )
    err = (pred - gt).abs()
    errs.append(err)
    print(f"{f:>7} {err[0].mean():>8.2f} {err.mean():>11.2f} {err.max():>9.1f}   "
          f"{[round(x,1) for x in err[0].tolist()]}", flush=True)

E = torch.stack(errs)          # [N, nsteps, 6]
per_joint = E.mean(dim=(0, 1))
print("\n==== SUMMARY (all sampled frames) ====")
print(f"chunk mean |err| = {E.mean():.2f}  (raw motor units)")
print(f"chunk max  |err| = {E.max():.1f}")
print(f"STEP-0 mean |err| = {E[:, 0, :].mean():.2f}   <-- the number that predicts deploy")
for i, nm in enumerate(names):
    rel = per_joint[i] / (all_a[:, i].std() + 1e-6)
    print(f"  {nm:>14}: chunk mean|err|={per_joint[i]:6.2f}   ({rel:5.2f}x std)")
print("\nPer chunk-step mean|err| (step 0 = current action; higher k = open-loop drift):")
per_step = E.mean(dim=(0, 2))
print("  " + "  ".join(f"k={k}:{v:5.2f}" for k, v in enumerate(per_step.tolist())))
print("\nGT-vs-PRED sample (first pick):")
print("  gt  =", [round(x,1) for x in gt[0].tolist()])
print("  pred=", [round(x,1) for x in pred[0].tolist()])
