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
"""Robotics Transformer 1 (RT-1) policy.

Architecture follows "RT-1: Robotics Transformer for Real-World Control at Scale"
(https://huggingface.co/papers/2212.06817): a convolutional image backbone, a
TokenLearner that turns each frame's feature map into a handful of tokens, and a
transformer that consumes the token sequence before an action head.

Two deliberate deviations, documented in `RT1Config`:
    - the action head regresses continuous actions with an L1 loss rather than
      predicting discretized tokens;
    - there is no instruction/language branch (single-task, unconditional policy).
"""

from collections import deque

import torch
import torch.nn.functional as F  # noqa: N812
import torchvision
from torch import Tensor, nn
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.ops.misc import FrozenBatchNorm2d

from lerobot.utils.constants import ACTION, OBS_STATE

from ..pretrained import PreTrainedPolicy
from .configuration_rt1 import RT1Config


class RT1Policy(PreTrainedPolicy):
    """Robotics Transformer 1 policy.

    Conditions on ``n_obs_steps`` stacked observation frames and predicts a single
    continuous action per forward call.
    """

    config_class = RT1Config
    name = "rt1"

    def __init__(self, config: RT1Config, **kwargs):
        super().__init__(config)
        config.validate_features()
        self.config = config

        self.model = RT1(config)
        self.reset()

    def get_optim_params(self) -> dict:
        backbone_params = [p for n, p in self.named_parameters() if n.startswith("model.backbone")]
        backbone_ids = {id(p) for p in backbone_params}
        other_params = [p for _, p in self.named_parameters() if id(p) not in backbone_ids and p.requires_grad]
        return [
            {"params": other_params},
            {
                "params": [p for p in backbone_params if p.requires_grad],
                "lr": self.config.optimizer_lr_backbone,
            },
        ]

    def reset(self):
        """Clears the observation history used by `select_action` during deployment."""
        self._obs_queues: dict[str, deque] | None = {
            key: deque(maxlen=self.config.n_obs_steps) for key in self.config.input_features
        }

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        """Returns the single predicted action wrapped in a length-1 chunk.

        RT-1 predicts one step at a time, but the ``PreTrainedPolicy`` interface
        exposes an action-chunk method, so the action is returned as (B, 1, action_dim).
        """
        self.eval()
        batch = self._stack_history(batch, use_queues=False)
        return self.model(batch).unsqueeze(1)

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        """Selects the next action, maintaining an internal history of observations.

        During deployment the caller supplies one frame at a time, so the previous
        ``n_obs_steps - 1`` frames are replayed from a per-key queue. Until the queue
        fills, the earliest frame is repeated (matching how the dataset layer clamps
        observations at episode boundaries).
        """
        self.eval()
        batch = dict(batch)  # shallow copy so popping the action doesn't mutate the caller's dict
        batch.pop(ACTION, None)
        batch = self._stack_history(batch, use_queues=True)
        return self.model(batch)

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        """Computes the L1 imitation loss against `batch["action"]` (shape (B, action_dim))."""
        batch = self._stack_history(batch, use_queues=False)
        pred = self.model(batch)
        loss = F.l1_loss(pred, batch[ACTION])
        return loss, {"l1_loss": loss.item()}

    # -- history handling -------------------------------------------------

    def _stack_history(self, batch: dict[str, Tensor], *, use_queues: bool) -> dict[str, Tensor]:
        """Normalizes observation keys to the (B, n_obs_steps, ...) layout.

        Training batches already carry the time axis thanks to
        ``observation_delta_indices``. At deployment ``use_queues`` replays recent
        frames so a single-frame observation still yields a full history.
        """
        n = self.config.n_obs_steps
        out = dict(batch)

        # Determine whether the caller handed us a single frame or an existing history.
        first_img = next((out[k] for k in self.config.image_features if k in out), None)
        single_frame = first_img is not None and first_img.ndim == 4

        if use_queues and single_frame and self._obs_queues is not None:
            for key in self.config.input_features:
                if key not in out:
                    continue
                queue = self._obs_queues[key]
                if not queue:
                    # Seed the history with the first frame so the model always sees `n`.
                    for _ in range(n):
                        queue.append(out[key])
                else:
                    queue.append(out[key])
                out[key] = torch.stack(list(queue), dim=1)

        for key in self.config.image_features:
            if key not in out:
                continue
            value = out[key]
            if value.dtype == torch.uint8:
                value = value.to(torch.float32) / 255.0
            if value.ndim == 4:  # (B, C, H, W) -> single-frame history
                value = value.unsqueeze(1)
            if value.shape[1] != n:
                # Repeat the earliest frame to pad a short history.
                pad = value[:, :1].repeat(1, n - value.shape[1], *([1] * (value.ndim - 2)))
                value = torch.cat([pad, value], dim=1)
            out[key] = value

        if OBS_STATE in out:
            state = out[OBS_STATE]
            if state.ndim == 2:  # (B, state_dim) -> (B, 1, state_dim)
                state = state.unsqueeze(1)
            out[OBS_STATE] = state

        return out


class TokenLearner(nn.Module):
    """TokenLearner from "TokenLearner: Adaptive Space-Time Tokenization".

    Learns a small set of spatial attention maps over the backbone feature map and
    returns the corresponding weighted sums as tokens.
    """

    def __init__(self, in_channels: int, num_tokens: int):
        super().__init__()
        self.num_tokens = num_tokens
        self.attention = nn.Conv2d(in_channels, num_tokens, kernel_size=1)

    def forward(self, feature_map: Tensor) -> Tensor:
        """(N, C, H, W) -> (N, num_tokens, C)."""
        attn = self.attention(feature_map)  # (N, K, H, W)
        b, k, h, w = attn.shape
        attn = attn.reshape(b, k, h * w).softmax(dim=-1)  # attention over spatial positions
        feats = feature_map.reshape(b, feature_map.shape[1], h * w)
        return torch.einsum("bkp,bcp->bkc", attn, feats)


class RT1(nn.Module):
    """The RT-1 network: backbone + TokenLearner + transformer encoder + action head."""

    def __init__(self, config: RT1Config):
        super().__init__()
        self.config = config
        self.num_cams = len(config.image_features)

        self.backbone, backbone_out_channels, self._backbone_returns_dict = _build_backbone(config)
        self.token_learner = TokenLearner(backbone_out_channels, config.token_learner_tokens)
        # Project backbone channels onto the transformer width (identity when equal).
        self.token_proj = nn.Identity() if backbone_out_channels == config.dim_model else nn.Linear(
            backbone_out_channels, config.dim_model
        )

        # Token bookkeeping: one set of K tokens per (frame, camera), plus a CLS token
        # and a proprioceptive state token.
        self.frame_embed = nn.Embedding(config.n_obs_steps, config.dim_model)
        self.cam_embed = nn.Embedding(self.num_cams, config.dim_model)
        self.token_pos_embed = nn.Embedding(config.token_learner_tokens, config.dim_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.dim_model))

        self.state_proj = nn.Linear(config.robot_state_feature.shape[0], config.dim_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.dim_model,
            nhead=config.n_heads,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.n_encoder_layers)
        self.norm = nn.LayerNorm(config.dim_model)
        self.action_head = nn.Linear(config.dim_model, config.action_feature.shape[0])

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.cls_token, std=0.02)
        for module in (self.frame_embed, self.cam_embed, self.token_pos_embed):
            nn.init.normal_(module.weight, std=0.02)

    def _encode_images(self, images: Tensor) -> Tensor:
        """(B, n, num_cams, C, H, W) -> (B, n, num_cams, K, dim_model)."""
        b, n, num_cams, c, h, w = images.shape
        flat = images.reshape(b * n * num_cams, c, h, w)
        if self.config.image_size and (h != self.config.image_size or w != self.config.image_size):
            flat = F.interpolate(
                flat,
                size=(self.config.image_size, self.config.image_size),
                mode="bilinear",
                align_corners=False,
            )

        feature_map = self.backbone(flat)
        if self._backbone_returns_dict:
            feature_map = feature_map["feature_map"]
        tokens = self.token_learner(feature_map)  # (B*n*cam, K, backbone_dim)
        tokens = self.token_proj(tokens)
        return tokens.reshape(b, n, num_cams, self.config.token_learner_tokens, self.config.dim_model)

    def forward(self, batch: dict[str, Tensor]) -> Tensor:
        """Returns (B, action_dim) predicted actions from stacked-history observations."""
        image_keys = list(self.config.image_features)
        images = torch.stack([batch[key] for key in image_keys], dim=2)  # (B, n, cam, C, H, W)
        b, n = images.shape[0], images.shape[1]

        token_seq = self._encode_images(images)  # (B, n, cam, K, D)

        # Broadcast the frame / camera / token-index embeddings over the token grid.
        d = self.config.dim_model
        pos = torch.zeros(n, self.num_cams, self.config.token_learner_tokens, d, device=images.device)
        pos = pos + self.frame_embed.weight[:n].view(n, 1, 1, d)
        pos = pos + self.cam_embed.weight[: self.num_cams].view(1, self.num_cams, 1, d)
        pos = pos + self.token_pos_embed.weight.view(1, 1, self.config.token_learner_tokens, d)
        token_seq = token_seq + pos.unsqueeze(0).to(token_seq.dtype)

        tokens = token_seq.reshape(b, n * self.num_cams * self.config.token_learner_tokens, d)

        state = batch[OBS_STATE]
        if state.ndim == 3:
            state = state[:, -1]  # use the most recent proprioceptive reading
        state_token = self.state_proj(state).unsqueeze(1)

        cls = self.cls_token.expand(b, -1, -1).to(tokens.dtype)
        seq = torch.cat([cls, tokens, state_token], dim=1)

        encoded = self.encoder(seq)
        pooled = self.norm(encoded[:, 0])
        return self.action_head(pooled)


def _build_backbone(config: RT1Config) -> tuple[nn.Module, int, bool]:
    """Creates the vision backbone.

    Returns:
        (backbone, out_channels, returns_dict) where `returns_dict` is True when the
        backbone emits ``{"feature_map": tensor}`` (the ResNet path via
        `IntermediateLayerGetter`) rather than a bare tensor.
    """
    name = config.vision_backbone
    weights = config.pretrained_backbone_weights

    if name.startswith("resnet"):
        model = getattr(torchvision.models, name)(
            weights=weights,
            norm_layer=FrozenBatchNorm2d,
        )
        out_channels = model.fc.in_features
        # `layer4` is the final feature map for ResNet backbones.
        backbone = IntermediateLayerGetter(model, return_layers={"layer4": "feature_map"})
        return backbone, out_channels, True

    if name == "efficientnet_b3":
        model = torchvision.models.efficientnet_b3(weights=weights)
        out_channels = 1536  # channels of the final `features` block for B3
        return model.features, out_channels, False

    raise ValueError(f"Unsupported vision_backbone: {name}")
