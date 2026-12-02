import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from pedrec.configs.pedrec_net_config import PedRecNetConfig

SIMCC_AXIS_STATS_DIM = 6


def simcc_1d_statistics(logits: torch.Tensor) -> torch.Tensor:
    """
    Per joint statistics of a 1D SimCC logit vector and its softmax distribution:
    (peak, normalized entropy, spatial spread, mean_coord, scaled max logit, scaled logit std).
    B x J x N -> B x J x 6
    """
    logits_f = logits.float()
    num_bins = logits_f.shape[-1]
    prob = F.softmax(logits_f, dim=-1)
    peak = prob.max(dim=-1).values
    entropy = -(prob * torch.log(prob.clamp_min(1e-12))).sum(dim=-1) / math.log(max(num_bins, 2))
    grid = torch.linspace(0.0, 1.0, num_bins, device=prob.device, dtype=torch.float32)
    mean = (prob * grid).sum(dim=-1)
    spread = torch.sqrt((prob * ((grid - mean.unsqueeze(-1)) ** 2)).sum(dim=-1) + 1e-12)
    max_logit = torch.tanh(logits_f.max(dim=-1).values / 10.0)
    logit_std = torch.tanh(logits_f.std(dim=-1, unbiased=False) / 10.0)
    return torch.stack((peak, entropy, spread, mean, max_logit, logit_std), dim=-1)


class PedRecPoseConfHeadHeatmap(nn.Module):
    """
    Joint confidence ("is this joint visible / correctly localized") from 1D SimCC logit statistics across all 5 axes
    (2D x/y + 3D x/y/z: peak, entropy, spread, mean, logit contrast), local detached neck features sampled at the
    predicted 2D joint position, a learned joint embedding, and cross-joint context pooling across all joints.

    Lightweight (~38k parameters) and resolution-independent. Returns probabilities and logits (the loss uses
    BCEWithLogitsLoss).
    """

    def __init__(self, cfg: PedRecNetConfig, embedding_size: int = 16, hidden: int = 64, feat_dim: int = 32):
        super().__init__()
        self.feat_dim = feat_dim
        self.joint_embedding = nn.Embedding(cfg.model.num_joints, embedding_size)
        self.feat_proj = nn.Sequential(
            nn.Linear(cfg.model.neck_channels, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.ReLU(inplace=True),
        )
        in_dim = 5 * SIMCC_AXIS_STATS_DIM + feat_dim + embedding_size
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

    def _sample_neck_features(self, neck_features: Optional[torch.Tensor], mean_x: torch.Tensor,
                              mean_y: torch.Tensor) -> torch.Tensor:
        batch, joints = mean_x.shape
        if neck_features is None:
            return torch.zeros(batch, joints, self.feat_dim, device=mean_x.device, dtype=mean_x.dtype)
        grid = torch.stack((mean_x * 2.0 - 1.0, mean_y * 2.0 - 1.0), dim=-1).unsqueeze(2)
        sampled = F.grid_sample(neck_features.detach().float(), grid, mode="bilinear", padding_mode="border",
                                align_corners=True)
        return self.feat_proj(sampled.squeeze(-1).transpose(1, 2))

    def forward(self, simcc_2d: Tuple[torch.Tensor, torch.Tensor],
                simcc_3d: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                neck_features: Optional[torch.Tensor] = None):
        stats_2d_x = simcc_1d_statistics(simcc_2d[0].detach())
        stats_2d_y = simcc_1d_statistics(simcc_2d[1].detach())
        stats_3d_x = simcc_1d_statistics(simcc_3d[0].detach())
        stats_3d_y = simcc_1d_statistics(simcc_3d[1].detach())
        stats_3d_z = simcc_1d_statistics(simcc_3d[2].detach())
        local_feat = self._sample_neck_features(neck_features, stats_2d_x[..., 3], stats_2d_y[..., 3])
        batch = stats_2d_x.shape[0]
        embedding = self.joint_embedding.weight.unsqueeze(0).expand(batch, -1, -1)
        per_joint = self.mlp(torch.cat((stats_2d_x, stats_2d_y, stats_3d_x, stats_3d_y, stats_3d_z,
                                        local_feat, embedding), dim=-1))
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
