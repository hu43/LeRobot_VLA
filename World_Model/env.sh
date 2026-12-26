#!/usr/bin/env bash
# Shared environment for the World_Model workspace.
# Everything (weights, outputs, logs) stays inside World_Model/ — nothing outside is touched.
#
# Usage:  source env.sh

export WORLD_MODEL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PY=/home/zhoulin/miniconda3/envs/hupy3.12/bin/python
export PATH="/home/zhoulin/miniconda3/envs/hupy3.12/bin:$PATH"

# VLA-JEPA's DiT action head needs `diffusers`, which is NOT in the hupy3.12 env.
# Installed with `pip install --no-deps --target World_Model/deps diffusers` so that
# nothing outside World_Model/ is modified.
export PYTHONPATH="$WORLD_MODEL_DIR/deps${PYTHONPATH:+:$PYTHONPATH}"

# Route ALL HuggingFace downloads/cache into World_Model/hf_cache.
export HF_HOME="$WORLD_MODEL_DIR/hf_cache"
# hf-mirror.com is reachable from this machine (huggingface.co is blocked).
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

# --- Dataset (read-only, lives in the default HF cache) ---
export DATASET_REPO=hu43/green_in_box_v3_20260921_100555
export DATASET_ROOT=/home/zhoulin/.cache/huggingface/lerobot/hu43/green_in_box_v3_20260921_100555
export TASK="把绿色方块放进盒子里"

# --- VLA-JEPA fine-tune config ---
# SimplerEnv is the only single-camera VLA-JEPA checkpoint (key: observation.images.image),
# which matches our 1-camera dataset. Pretrain/LIBERO are 2-camera and would KeyError.
export INIT_POLICY="${INIT_POLICY:-lerobot/VLA-JEPA-SimplerEnv}"
# Dataset camera -> policy camera key.
export RENAME_MAP='{"observation.images.left_wrist": "observation.images.image"}'
# action_dim 7->6 and state_dim 8->6 (cross-embodiment transfer): these layers are re-initialised.
export REINIT_MODULES='["model.action_model.action_encoder","model.action_model.action_decoder","model.action_model.state_encoder"]'
# LoRA on Qwen attention. We CANNOT use freeze_qwen=true: the config disables the world
# model entirely when qwen is frozen (no gradient reaches the action tokens).
# full_training_modules keeps the action head + world-model predictor fully trainable.
export LORA_TARGETS='["q_proj","k_proj","v_proj","o_proj"]'
export LORA_FULL_MODULES='["action_model","video_predictor"]'
