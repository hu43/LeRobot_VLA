#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from dataclasses import dataclass, field

from lerobot.configs import NormalizationMode, PreTrainedConfig
from lerobot.optim import AdamWConfig


@PreTrainedConfig.register_subclass("rt1")
@dataclass
class RT1Config(PreTrainedConfig):
    """Configuration class for the Robotics Transformer 1 (RT-1) policy.

    This is a LeRobot-native reimplementation of the architecture from
    "RT-1: Robotics Transformer for Real-World Control at Scale"
    (https://huggingface.co/papers/2212.06817).

    Differences from the paper, chosen to fit small single-task datasets:
        - The action head is a continuous L1 regression over the action vector instead of
          per-dimension discretized tokens. This keeps the existing LeRobot normalization
          pipeline usable and converges far more reliably on a few tens of thousands of frames.
        - The language/instruction branch is omitted (no instruction conditioning). This
          policy is trained as an unconditional single-task policy.
        - The vision backbone defaults to ResNet18 so the ImageNet weights can be loaded
          fully offline; EfficientNet-B3 (the paper's backbone) is supported but requires
          downloading weights.

    Notes on the inputs and outputs:
        - ``n_obs_steps`` frames of history are fed to the model, stacked along a new
          time axis by the dataset layer:
            ``observation.images.<cam>`` -> (B, n_obs_steps, C, H, W)
            ``observation.state``       -> (B, n_obs_steps, state_dim)
        - ``action_delta_indices`` is ``None``, so the action is a single step: (B, action_dim).
          This means the batch contains no ``action_is_pad`` key, and ``forward`` must not
          reference one.

    Args:
        n_obs_steps: Number of observation frames (including the current one) to condition on.
        normalization_mapping: Maps a FeatureType name to a NormalizationMode.
        image_size: Square resolution each camera frame is resized to before the backbone.
        token_learner_tokens: Number of learned tokens (K) produced per frame by TokenLearner.
        dim_model: The transformer's main hidden dimension.
        n_heads: Number of attention heads in the transformer encoder.
        n_encoder_layers: Number of transformer encoder layers.
        dim_feedforward: Hidden size of the transformer feed-forward blocks.
        dropout: Dropout probability.
        vision_backbone: Name of the torchvision backbone used for image encoding.
        pretrained_backbone_weights: torchvision weights enum name, or None for no pretrained weights.
        optimizer_lr: Learning rate for the transformer and heads.
        optimizer_weight_decay: Weight decay for the transformer and heads.
        optimizer_lr_backbone: Learning rate for the vision backbone.
    """

    # Input / output structure.
    # RT-1 conditions on a short history of frames rather than a single frame.
    n_obs_steps: int = 6

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.MEAN_STD,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )

    # Architecture.
    vision_backbone: str = "resnet18"
    pretrained_backbone_weights: str | None = "ResNet18_Weights.IMAGENET1K_V1"
    image_size: int = 224
    token_learner_tokens: int = 8
    dim_model: int = 512
    n_heads: int = 8
    n_encoder_layers: int = 4
    dim_feedforward: int = 2048
    dropout: float = 0.1

    # Training presets.
    optimizer_lr: float = 1e-4
    optimizer_weight_decay: float = 1e-4
    optimizer_lr_backbone: float = 1e-5

    # Populated by the policy factory from the dataset's action feature names so that the
    # deploy path can map policy output indices back onto the robot's joints in the right order.
    action_feature_names: list[str] | None = None

    def __post_init__(self):
        super().__post_init__()

        if self.vision_backbone not in ("resnet18", "resnet34", "efficientnet_b3"):
            raise ValueError(
                f"`vision_backbone` must be one of 'resnet18', 'resnet34', 'efficientnet_b3'. "
                f"Got {self.vision_backbone}."
            )
        if self.n_obs_steps < 1:
            raise ValueError(f"`n_obs_steps` must be >= 1. Got {self.n_obs_steps}.")
        if self.token_learner_tokens < 1:
            raise ValueError(f"`token_learner_tokens` must be >= 1. Got {self.token_learner_tokens}.")
        if self.dim_model % self.n_heads != 0:
            raise ValueError(
                f"`dim_model` ({self.dim_model}) must be divisible by `n_heads` ({self.n_heads})."
            )

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            weight_decay=self.optimizer_weight_decay,
        )

    def get_scheduler_preset(self) -> None:
        return None

    def validate_features(self) -> None:
        if not self.image_features:
            raise ValueError("RT-1 requires at least one visual feature among the inputs.")
        if not self.robot_state_feature:
            raise ValueError("RT-1 requires an 'observation.state' feature among the inputs.")
        if not self.action_feature:
            raise ValueError("RT-1 requires an 'action' feature among the outputs.")

    @property
    def observation_delta_indices(self) -> list:
        # Stack the last `n_obs_steps` frames, ending with the current one.
        return list(range(-(self.n_obs_steps - 1), 1))

    @property
    def action_delta_indices(self) -> None:
        # Single-step action: no action chunking, hence no `action_is_pad` in the batch.
        return None

    @property
    def reward_delta_indices(self) -> None:
        return None
