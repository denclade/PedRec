"""
SimCC-2D and SimCC-3D pose heads (RTMPose / RTMW3D style) with Gated Attention Units (GAU) and optional CLIFF
camera perspective conditioning (``bbox_info``).

Each joint is encoded into a compact token from the stride-8 neck feature map, refined via cross-joint GAU attention,
and decoded into independent 1D coordinate classifiers along each axis (x, y for 2D; x, y, z for root-relative 3D).
Differentiable fp32 1D soft-argmax yields continuous coordinates in [0, 1] (UDP aligned) for inference and for the
convention adapter / geometric losses.
"""
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from pedrec.models.constants.skeleton_pedrec import SKELETON_PEDREC_JOINT as J


class SoftArgmax1d(nn.Module):
    """Differentiable 1D soft-argmax in fp32 over a uniform [0, 1] grid (UDP exact)."""

    def __init__(self, num_bins: int):
        super().__init__()
        self.num_bins = num_bins
        self.register_buffer("_grid", torch.linspace(0.0, 1.0, num_bins, dtype=torch.float32), persistent=False)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        prob = F.softmax(logits.float(), dim=-1)
        return torch.sum(prob * self._grid, dim=-1)


class GatedAttentionUnit(nn.Module):
    """
    Gated Attention Unit (Hua et al., ICML 2022; used in RTMPose / RTMW3D) for cross-joint context over J joint tokens.
    """

    def __init__(self, dim: int, expansion_factor: int = 2, attn_dim: int = 128):
        super().__init__()
        hidden = dim * expansion_factor
        self.hidden = hidden
        self.attn_dim = attn_dim
        self.norm = nn.LayerNorm(dim)
        self.uv_proj = nn.Linear(dim, 2 * hidden + attn_dim, bias=False)
        self.q_scale = nn.Parameter(torch.ones(attn_dim))
        self.q_bias = nn.Parameter(torch.zeros(attn_dim))
        self.k_scale = nn.Parameter(torch.ones(attn_dim))
        self.k_bias = nn.Parameter(torch.zeros(attn_dim))
        self.out_proj = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        u, v, base = torch.split(F.silu(self.uv_proj(h)), [self.hidden, self.hidden, self.attn_dim], dim=-1)
        q = base * self.q_scale + self.q_bias
        k = base * self.k_scale + self.k_bias
        attn = F.relu(torch.matmul(q, k.transpose(-2, -1)) / self.attn_dim) ** 2
        return x + self.out_proj(u * torch.matmul(attn, v))

    def init_weights(self):
        nn.init.xavier_uniform_(self.uv_proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.ones_(self.q_scale)
        nn.init.zeros_(self.q_bias)
        nn.init.ones_(self.k_scale)
        nn.init.zeros_(self.k_bias)


class SimCCJointEncoder(nn.Module):
    """
    Converts a stride-8 feature map (B x C x H x W) into J contextualized joint tokens (B x J x D), with optional
    CLIFF ``bbox_info`` FiLM conditioning (initialized as identity so neutral/missing bbox_info is a no-op).
    """

    def __init__(self, in_channels: int, num_joints: int, feat_hw: Tuple[int, int], token_dim: int = 256,
                 num_gau_layers: int = 1, use_bbox_film: bool = False):
        super().__init__()
        self.feat_hw = feat_hw
        self.use_bbox_film = use_bbox_film
        self.joint_conv = nn.Conv2d(in_channels, num_joints, kernel_size=1)
        self.token_proj = nn.Sequential(
            nn.Linear(feat_hw[0] * feat_hw[1], token_dim),
            nn.LayerNorm(token_dim),
        )
        self.joint_embedding = nn.Embedding(num_joints, token_dim)
        if use_bbox_film:
            self.bbox_film = nn.Sequential(
                nn.Linear(3, 64),
                nn.ReLU(inplace=True),
                nn.Linear(64, token_dim * 2),
            )
        else:
            self.bbox_film = None
        self.gau_layers = nn.ModuleList([GatedAttentionUnit(token_dim) for _ in range(num_gau_layers)])

    def forward(self, x: torch.Tensor, bbox_info: Optional[torch.Tensor] = None) -> torch.Tensor:
        if x.shape[-2:] != self.feat_hw:
            x = F.interpolate(x, size=self.feat_hw, mode="bilinear", align_corners=False)
        tokens = self.joint_conv(x).flatten(2)  # B x J x (H*W)
        tokens = self.token_proj(tokens) + self.joint_embedding.weight.unsqueeze(0)
        if self.bbox_film is not None and bbox_info is not None:
            film = self.bbox_film(bbox_info.to(dtype=tokens.dtype, device=tokens.device))
            gamma, beta = film.chunk(2, dim=-1)
            tokens = tokens * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        for gau in self.gau_layers:
            tokens = gau(tokens)
        return tokens

    def init_weights(self):
        nn.init.normal_(self.joint_conv.weight, std=0.01)
        nn.init.zeros_(self.joint_conv.bias)
        nn.init.xavier_uniform_(self.token_proj[0].weight)
        nn.init.zeros_(self.token_proj[0].bias)
        nn.init.ones_(self.token_proj[1].weight)
        nn.init.zeros_(self.token_proj[1].bias)
        nn.init.normal_(self.joint_embedding.weight, std=0.02)
        if self.bbox_film is not None:
            nn.init.kaiming_normal_(self.bbox_film[0].weight, nonlinearity="relu")
            nn.init.zeros_(self.bbox_film[0].bias)
            # Zero-init final projection -> FiLM starts as identity (1 + 0) * tokens + 0
            nn.init.zeros_(self.bbox_film[2].weight)
            nn.init.zeros_(self.bbox_film[2].bias)
        for gau in self.gau_layers:
            gau.init_weights()


def _init_classifier(linear: nn.Linear):
    nn.init.normal_(linear.weight, std=0.01)
    nn.init.zeros_(linear.bias)


class PedRecPose2DHead(nn.Module):
    """
    SimCC-2D head: predicts 1D coordinate distributions along x (W * split_ratio bins) and y (H * split_ratio bins),
    decoded via fp32 soft-argmax to UDP-normalized coordinates in [0, 1].
    """

    def __init__(self, in_channels: int, num_joints: int, feat_hw: Tuple[int, int],
                 x_bins: int = 384, y_bins: int = 512, token_dim: int = 256, num_gau_layers: int = 1):
        super().__init__()
        self.encoder = SimCCJointEncoder(in_channels, num_joints, feat_hw, token_dim, num_gau_layers,
                                         use_bbox_film=False)
        self.fc_x = nn.Linear(token_dim, x_bins)
        self.fc_y = nn.Linear(token_dim, y_bins)
        self.soft_argmax_x = SoftArgmax1d(x_bins)
        self.soft_argmax_y = SoftArgmax1d(y_bins)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        tokens = self.encoder(x)
        x_logits = self.fc_x(tokens)
        y_logits = self.fc_y(tokens)
        coords = torch.stack((self.soft_argmax_x(x_logits), self.soft_argmax_y(y_logits)), dim=-1)
        return coords, (x_logits, y_logits)

    def init_weights(self):
        self.encoder.init_weights()
        _init_classifier(self.fc_x)
        _init_classifier(self.fc_y)


class PedRecPose3DHead(nn.Module):
    """
    SimCC-3D head: predicts independent 1D coordinate distributions for root-relative 3D (x, y, z) normalized to
    [0, 1] over the 3000 mm cube around the hip, conditioned on CLIFF ``bbox_info`` via FiLM before 2x GAU attention.

    Structurally enforces canonical hip-centering (hip_center = midpoint(left_hip, right_hip) = 0.5).
    """

    def __init__(self, in_channels: int, num_joints: int, feat_hw: Tuple[int, int],
                 num_bins: int = 256, token_dim: int = 256, num_gau_layers: int = 2):
        super().__init__()
        self.encoder = SimCCJointEncoder(in_channels, num_joints, feat_hw, token_dim, num_gau_layers,
                                         use_bbox_film=True)
        self.fc_x = nn.Linear(token_dim, num_bins)
        self.fc_y = nn.Linear(token_dim, num_bins)
        self.fc_z = nn.Linear(token_dim, num_bins)
        self.soft_argmax = SoftArgmax1d(num_bins)
        self._left_hip = J.left_hip.value
        self._right_hip = J.right_hip.value
        self._hip_center = J.hip_center.value
        self._has_pelvis = num_joints > max(self._left_hip, self._right_hip, self._hip_center)
        hip_center_mask = torch.zeros(1, num_joints, 1, dtype=torch.bool)
        if self._has_pelvis:
            hip_center_mask[0, self._hip_center, 0] = True
        self.register_buffer("_hip_center_mask", hip_center_mask, persistent=False)

    def forward(self, x: torch.Tensor,
                bbox_info: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        tokens = self.encoder(x, bbox_info=bbox_info)
        x_logits = self.fc_x(tokens)
        y_logits = self.fc_y(tokens)
        z_logits = self.fc_z(tokens)
        pose_coords = torch.stack((
            self.soft_argmax(x_logits),
            self.soft_argmax(y_logits),
            self.soft_argmax(z_logits),
        ), dim=-1)
        if self._has_pelvis:
            hip_mid = 0.5 * (pose_coords[:, self._left_hip:self._left_hip + 1] +
                             pose_coords[:, self._right_hip:self._right_hip + 1])
            centered = pose_coords - hip_mid + 0.5
            pose_coords = torch.where(self._hip_center_mask, torch.full_like(centered, 0.5), centered)
        return pose_coords, (x_logits, y_logits, z_logits)

    def init_weights(self):
        self.encoder.init_weights()
        _init_classifier(self.fc_x)
        _init_classifier(self.fc_y)
        _init_classifier(self.fc_z)
