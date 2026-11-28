import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from pedrec.configs.pedrec_net_config import PedRecNetConfig

HEATMAP_STATS_DIM = 7


def heatmap_statistics(heatmap_logits: torch.Tensor) -> torch.Tensor:
    """
    Per joint statistics of the heatmap logits and their softmax distribution:
    (peak, normalized entropy, spatial spread, mean_x, mean_y, scaled max logit, scaled logit std).
    B x J x H x W -> B x J x 7
    """
    batch, joints, height, width = heatmap_logits.shape
    logits_flat = heatmap_logits.float().reshape(batch, joints, -1)
    prob = F.softmax(logits_flat, dim=-1)
    peak = prob.max(dim=-1).values
    entropy = -(prob * torch.log(prob.clamp_min(1e-12))).sum(dim=-1) / math.log(height * width)
    ys = torch.linspace(0, 1, height, device=prob.device).repeat_interleave(width)
    xs = torch.linspace(0, 1, width, device=prob.device).repeat(height)
    mean_x = (prob * xs).sum(-1)
    mean_y = (prob * ys).sum(-1)
    spread = torch.sqrt((prob * ((xs - mean_x.unsqueeze(-1)) ** 2 + (ys - mean_y.unsqueeze(-1)) ** 2)).sum(-1) + 1e-12)
    max_logit = torch.tanh(logits_flat.max(dim=-1).values / 10.0)
    logit_std = torch.tanh(logits_flat.std(dim=-1, unbiased=False) / 10.0)
    return torch.stack((peak, entropy, spread, mean_x, mean_y, max_logit, logit_std), dim=-1)


class PedRecPoseConfHeadHeatmap(nn.Module):
    """
    Joint confidence ("is this joint visible / correctly localized") from 2D & 3D heatmap statistics (peak, entropy,
    spread, predicted position, pre-softmax logit contrast), local detached neck features sampled at the 2D joint
    position, a learned joint embedding, and cross-joint context pooling across all joints.

    Still lightweight (~30k vs ~5.5M parameters in v1) and resolution-independent. Returns probabilities and logits
    (the loss uses the logits, BCEWithLogitsLoss).
    """

    def __init__(self, cfg: PedRecNetConfig, embedding_size: int = 16, hidden: int = 64, feat_dim: int = 32):
        super().__init__()
        self.feat_dim = feat_dim
        self.joint_embedding = nn.Embedding(cfg.model.num_joints, embedding_size)
        self.feat_proj = nn.Sequential(
            nn.Linear(cfg.model.head_channels, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.ReLU(inplace=True),
        )
        in_dim = 2 * HEATMAP_STATS_DIM + feat_dim + embedding_size
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
        )
        self.context_head = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
        )

    def _sample_neck_features(self, neck_features: Optional[torch.Tensor], stats_2d: torch.Tensor) -> torch.Tensor:
        batch, joints, _ = stats_2d.shape
        if neck_features is None:
            return torch.zeros(batch, joints, self.feat_dim, device=stats_2d.device, dtype=stats_2d.dtype)
        # mean_x, mean_y are in [0, 1] -> map to [-1, 1] for grid_sample (align_corners=True matches linspace(0, 1))
        grid = torch.stack((stats_2d[..., 3] * 2.0 - 1.0, stats_2d[..., 4] * 2.0 - 1.0), dim=-1).unsqueeze(2)
        sampled = F.grid_sample(neck_features.detach().float(), grid, mode="bilinear", padding_mode="border",
                                align_corners=True)
        return self.feat_proj(sampled.squeeze(-1).transpose(1, 2))

    def forward(self, pose_map_2d: torch.Tensor, pose_map_3d: torch.Tensor,
                neck_features: Optional[torch.Tensor] = None):
        stats_2d = heatmap_statistics(pose_map_2d.detach())
        stats_3d = heatmap_statistics(pose_map_3d.detach())
        local_feat = self._sample_neck_features(neck_features, stats_2d)
        batch = stats_2d.shape[0]
        embedding = self.joint_embedding.weight.unsqueeze(0).expand(batch, -1, -1)
        per_joint = self.mlp(torch.cat((stats_2d, stats_3d, local_feat, embedding), dim=-1))
        ctx_mean = per_joint.mean(dim=1, keepdim=True).expand_as(per_joint)
        ctx_max = per_joint.max(dim=1, keepdim=True).values.expand_as(per_joint)
        logits = self.context_head(torch.cat((per_joint, ctx_mean, ctx_max), dim=-1)).squeeze(-1)
        return torch.sigmoid(logits), logits

    def init_weights(self):
        for module in (self.feat_proj, self.mlp, self.context_head):
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                    nn.init.zeros_(m.bias)
                elif isinstance(m, nn.LayerNorm):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)
        nn.init.normal_(self.joint_embedding.weight, std=0.1)
