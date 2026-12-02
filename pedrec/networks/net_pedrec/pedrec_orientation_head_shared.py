import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from pedrec.configs.pedrec_net_config import PedRecNetConfig
from pedrec.models.constants.skeleton_pedrec import SKELETON_PEDREC_JOINT as J

HEAD_ROI_JOINTS = (
    J.nose.value,
    J.left_ear.value,
    J.right_ear.value,
    J.head_lower.value,
    J.head_upper.value,
)


class PedRecOrientationsHead(nn.Module):
    """
    Body and head orientation from pooled stride-32 backbone features, the (detached) 3D pose, CLIFF ``bbox_info``
    camera perspective features, and (for head orientation) high-resolution stride-4 RoI features sampled around the
    predicted 2D head joints.

    Each orientation is regressed as (cos, sin) of theta and phi (biternion, continuous at 0 / 360 degrees). Returns
    B x 2 (body, head) x 2 (theta / pi, phi / 2pi) and the raw theta / phi vectors (B x 2 x 2) for the loss.
    """

    def __init__(self, cfg: PedRecNetConfig, in_channels: int, head_roi_in_channels: int = 0,
                 pose_size: int = 256, head_roi_dim: int = 128):
        super(PedRecOrientationsHead, self).__init__()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.pose_mlp = nn.Sequential(nn.Linear(cfg.model.num_joints * 3, pose_size), nn.ReLU(inplace=True),
                                      nn.Linear(pose_size, pose_size), nn.ReLU(inplace=True))
        self.head_roi_dim = head_roi_dim if head_roi_in_channels > 0 else 0
        if self.head_roi_dim > 0:
            self.head_roi_proj = nn.Sequential(
                nn.Linear(head_roi_in_channels, self.head_roi_dim),
                nn.LayerNorm(self.head_roi_dim),
                nn.ReLU(inplace=True),
            )
        else:
            self.head_roi_proj = None
        self.register_buffer("_head_joint_indices", torch.tensor(HEAD_ROI_JOINTS, dtype=torch.long), persistent=False)
        self.register_buffer("_default_bbox_info", torch.tensor([[0.0, 0.0, 0.5]], dtype=torch.float32),
                             persistent=False)
        body_dim = in_channels + pose_size + 3
        self.body_orientation = BiternionOrientationHead(body_dim)
        self.head_orientation = BiternionOrientationHead(body_dim + self.head_roi_dim)

    def _sample_head_roi(self, stride4_features: Optional[torch.Tensor],
                         pose_2d: Optional[torch.Tensor], batch: int, device: torch.device,
                         dtype: torch.dtype) -> torch.Tensor:
        if self.head_roi_proj is None:
            return torch.empty(batch, 0, device=device, dtype=dtype)
        if stride4_features is None or pose_2d is None:
            return torch.zeros(batch, self.head_roi_dim, device=device, dtype=dtype)
        head_xy = pose_2d.detach()[:, self._head_joint_indices, :2].float()  # B x K x 2 in [0, 1]
        grid = (head_xy * 2.0 - 1.0).unsqueeze(2)  # B x K x 1 x 2
        sampled = F.grid_sample(stride4_features.float(), grid, mode="bilinear", padding_mode="border",
                                align_corners=True)  # B x C4 x K x 1
        pooled = sampled.squeeze(-1).mean(dim=-1)  # B x C4
        return self.head_roi_proj(pooled).to(dtype=dtype)

    def forward(self, x: torch.Tensor, x_pose: torch.Tensor,
                bbox_info: Optional[torch.Tensor] = None,
                stride4_features: Optional[torch.Tensor] = None,
                pose_2d: Optional[torch.Tensor] = None):
        x_global = torch.flatten(self.avgpool(x), 1)
        pose_features = self.pose_mlp(torch.flatten(x_pose.detach()[:, :, :3], 1))
        if bbox_info is None:
            bbox_feat = self._default_bbox_info.to(device=x_global.device, dtype=x_global.dtype).expand(
                x_global.shape[0], -1)
        else:
            bbox_feat = bbox_info.to(device=x_global.device, dtype=x_global.dtype)
        shared = torch.cat([x_global, pose_features, bbox_feat], dim=1)
        body, body_theta, body_phi = self.body_orientation(shared)
        if self.head_roi_proj is not None:
            head_roi = self._sample_head_roi(stride4_features, pose_2d, x_global.shape[0],
                                             x_global.device, x_global.dtype)
            head_in = torch.cat([shared, head_roi], dim=1)
        else:
            head_in = shared
        head, head_theta, head_phi = self.head_orientation(head_in)
        orientation = torch.stack((body, head), dim=1)
        theta_vectors = torch.stack((body_theta, head_theta), dim=1)
        phi_vectors = torch.stack((body_phi, head_phi), dim=1)
        return orientation, theta_vectors, phi_vectors

    def init_weights(self):
        for m in self.pose_mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)
        if self.head_roi_proj is not None:
            for m in self.head_roi_proj.modules():
                if isinstance(m, nn.Linear):
                    nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                    nn.init.zeros_(m.bias)
                elif isinstance(m, nn.LayerNorm):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)
        self.body_orientation.init_weights()
        self.head_orientation.init_weights()


class BiternionOrientationHead(nn.Module):
    """
    Regresses (cos, sin) of theta and phi (Beyer et al., "Biternion Nets", GCPR 2015). Unlike the expected value over
    angle bins this has no discontinuity at 0 / 360 degrees.
    """

    def __init__(self, in_features: int):
        super(BiternionOrientationHead, self).__init__()
        self.vectors = nn.Linear(in_features, 4)  # theta (cos, sin), phi (cos, sin)

    def forward(self, x):
        vectors = self.vectors(x.float())
        theta_vec, phi_vec = vectors[:, 0:2], vectors[:, 2:4]
        theta = torch.atan2(theta_vec[:, 1], theta_vec[:, 0]).clamp(0, math.pi) / math.pi
        phi = torch.remainder(torch.atan2(phi_vec[:, 1], phi_vec[:, 0]), 2 * math.pi) / (2 * math.pi)
        orientation = torch.stack((theta, phi), dim=1)
        return orientation, theta_vec, phi_vec

    def init_weights(self):
        nn.init.xavier_normal_(self.vectors.weight.data, gain=0.1)
        # start with theta = 90 degrees (upright) and phi = 0
        with torch.no_grad():
            self.vectors.bias.copy_(torch.tensor([0.0, 1.0, 1.0, 0.0]))
