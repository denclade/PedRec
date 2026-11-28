import torch
import torch.nn as nn

from pedrec.models.constants.skeleton_pedrec import SKELETON_PEDREC_JOINT as J
from pedrec.networks.net_pedrec.pedrec_backbone import conv_bn_relu, init_conv_bn
from pedrec.utils.torch_utils.torch_modules import SoftArgmax2d, DepthRegression


def _init_heatmap_conv(conv: nn.Conv2d):
    nn.init.normal_(conv.weight, std=0.001)
    nn.init.zeros_(conv.bias)


class PedRecPose2DHead(nn.Module):
    """2D heatmaps (B x J x 64 x 48 logits) and their soft-argmax (x, y normalized to [0, 1], UDP)."""

    def __init__(self, channels: int, num_joints: int):
        super().__init__()
        self.refine = nn.Sequential(
            conv_bn_relu(channels, channels, 3),
            conv_bn_relu(channels, channels, 3),
        )
        self.heatmap = nn.Conv2d(channels, num_joints, kernel_size=1)
        self.soft_argmax = SoftArgmax2d()

    def forward(self, x):
        pose_map = self.heatmap(self.refine(x))
        _, pose_coords = self.soft_argmax(pose_map)
        return pose_coords, pose_map

    def init_weights(self):
        init_conv_bn(self.refine)
        _init_heatmap_conv(self.heatmap)


class PedRecPose3DHead(nn.Module):
    """
    3D pose from an x / y heatmap (soft-argmax) and a per joint depth map weighted with the heatmap, normalized to the
    3D range around the hip (x, y, z in [0, 1]).

    Uses a dedicated multi-layer branch with a dilated residual block for wider body context and structurally enforces
    canonical hip-centering (hip_center = midpoint(left_hip, right_hip) = 0.5).
    """

    def __init__(self, in_channels: int, num_joints: int, hidden_channels: int = 256):
        super().__init__()
        self.stem = conv_bn_relu(in_channels, hidden_channels, 3)
        self.context = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
        )
        self.context_relu = nn.ReLU(inplace=True)
        self.refine = conv_bn_relu(hidden_channels, hidden_channels, 3)
        self.heatmap = nn.Conv2d(hidden_channels, num_joints, kernel_size=1)
        self.depth_map = nn.Conv2d(hidden_channels, num_joints, kernel_size=1)
        self.soft_argmax = SoftArgmax2d()
        self.depth = DepthRegression()
        self._left_hip = J.left_hip.value
        self._right_hip = J.right_hip.value
        self._hip_center = J.hip_center.value
        self._has_pelvis = num_joints > max(self._left_hip, self._right_hip, self._hip_center)
        hip_center_mask = torch.zeros(1, num_joints, 1, dtype=torch.bool)
        if self._has_pelvis:
            hip_center_mask[0, self._hip_center, 0] = True
        self.register_buffer("_hip_center_mask", hip_center_mask, persistent=False)

    def forward(self, x):
        x = self.stem(x)
        x = self.context_relu(x + self.context(x))
        x = self.refine(x)
        pose_map = self.heatmap(x)
        pose_map_softmax, pose_coords = self.soft_argmax(pose_map)
        depth = self.depth(self.depth_map(x), pose_map_softmax)
        pose_coords = torch.cat([pose_coords[..., :1], 1.0 - pose_coords[..., 1:2], depth], dim=2)
        if self._has_pelvis:
            hip_mid = 0.5 * (pose_coords[:, self._left_hip:self._left_hip + 1] +
                             pose_coords[:, self._right_hip:self._right_hip + 1])
            centered = pose_coords - hip_mid + 0.5
            pose_coords = torch.where(self._hip_center_mask, torch.full_like(centered, 0.5), centered)
        return pose_coords, pose_map

    def init_weights(self):
        init_conv_bn(self.stem)
        init_conv_bn(self.context)
        init_conv_bn(self.refine)
        _init_heatmap_conv(self.heatmap)
        _init_heatmap_conv(self.depth_map)
