from typing import Optional

import torch
import torch.nn as nn

from pedrec.configs.pedrec_net_config import PedRecNetConfig
from pedrec.networks.net_pedrec.pedrec_backbone import PedRecBackbone, PedRecNeck
from pedrec.networks.net_pedrec.pedrec_convention_adapter import ConventionAdapter
from pedrec.networks.net_pedrec.pedrec_orientation_head_shared import PedRecOrientationsHead
from pedrec.networks.net_pedrec.pedrec_pose_conf_head_heatmap import PedRecPoseConfHeadHeatmap
from pedrec.networks.net_pedrec.pedrec_pose_heads import PedRecPose2DHead, PedRecPose3DHead
from pedrec.utils.torch_utils.loss_functions import (
    Pose2DSimCCLoss,
    Pose3DSimCCLoss,
    BiternionLoss,
    JointConfLogitsLoss,
)


class PedRecNet(nn.Module):
    """
    PedRecNet v2 (SimCC-3D): HGNetV2-B3 backbone, FPN-style neck to stride 8 (32 x 24) and lightweight heads for
    SimCC-2D pose (sub-pixel 1D classifiers + GAU), SimCC-3D pose (1D x/y/z classifiers + 2x GAU + CLIFF bbox_info
    FiLM + structural hip-centering), joint confidence (1D logit statistics + local neck features + cross-joint
    context) and body / head orientation (biternion + CLIFF bbox_info + stride-4 head RoI).

    Outputs (in this order):
      0 pose_coords_2d  B x J x 3 (x, y normalized to the input (UDP: by size - 1), joint confidence)
      1 pose_coords_3d  B x J x 4 (x, y, z normalized to the 3D range, joint confidence)
      2 orientations    B x 2 x 2 (body / head; theta / pi, phi / 2pi)
      3 simcc_2d        tuple (x_logits: B x J x W_bins, y_logits: B x J x H_bins)
      4 simcc_3d        tuple (x_logits, y_logits, z_logits: each B x J x D_bins)
      5 theta vectors, 6 phi vectors (B x 2 x 2, (cos, sin) for body / head)
      7 joint confidence logits (B x J)
    """

    def __init__(self, cfg: PedRecNetConfig, pretrained_backbone: bool = False):
        super(PedRecNet, self).__init__()
        self.cfg = cfg
        model = cfg.model
        feat_hw = (model.input_size.height // 8, model.input_size.width // 8)
        x_bins = int(round(model.input_size.width * model.simcc_split_ratio))
        y_bins = int(round(model.input_size.height * model.simcc_split_ratio))

        self.backbone = PedRecBackbone(cfg, pretrained=pretrained_backbone)
        self.neck = PedRecNeck(self.backbone.channels, model.neck_channels)
        self.head_pose_2d = PedRecPose2DHead(
            model.neck_channels, model.num_joints, feat_hw,
            x_bins=x_bins, y_bins=y_bins, token_dim=model.simcc_token_dim,
            num_gau_layers=model.simcc_gau_layers_2d,
        )
        self.head_pose_3d = PedRecPose3DHead(
            model.neck_channels, model.num_joints, feat_hw,
            num_bins=model.simcc_3d_bins, token_dim=model.simcc_token_dim,
            num_gau_layers=model.simcc_gau_layers_3d,
        )
        self.head_orientation = PedRecOrientationsHead(
            cfg, in_channels=self.backbone.channels[-1], head_roi_in_channels=self.backbone.channels[0]
        )
        self.head_conf = PedRecPoseConfHeadHeatmap(cfg)

    def forward(self, x: torch.Tensor, bbox_info: Optional[torch.Tensor] = None):
        features = self.backbone(x)
        x_neck = self.neck(features)
        pose_coords_2d, simcc_2d = self.head_pose_2d(x_neck)
        pose_coords_3d, simcc_3d = self.head_pose_3d(x_neck, bbox_info=bbox_info)
        pose_conf, conf_logits = self.head_conf(simcc_2d, simcc_3d, x_neck)
        pose_conf = torch.unsqueeze(pose_conf, dim=2)
        pose_coords_2d = torch.cat([pose_coords_2d, pose_conf.to(pose_coords_2d.dtype)], dim=2)
        pose_coords_3d = torch.cat([pose_coords_3d, pose_conf.to(pose_coords_3d.dtype)], dim=2)
        orientations, theta_vectors, phi_vectors = self.head_orientation(
            features[-1], pose_coords_3d, bbox_info=bbox_info,
            stride4_features=features[0], pose_2d=pose_coords_2d,
        )
        return (pose_coords_2d, pose_coords_3d, orientations, simcc_2d, simcc_3d, theta_vectors, phi_vectors,
                conf_logits)

    def init_weights(self):
        """Initializes everything except the (ImageNet pretrained) backbone."""
        self.neck.init_weights()
        self.head_pose_2d.init_weights()
        self.head_pose_3d.init_weights()
        self.head_orientation.init_weights()
        self.head_conf.init_weights()


class PedRecNetLossHead(nn.Module):
    """
    Multi task loss with the uncertainty weighting of Kendall, Gal, Cipolla (CVPR 2018):

        sum_i c_i exp(-s_i) L_i + s_i / 2,   s_i = log sigma_i^2 (clamped to [LOG_VAR_MIN, LOG_VAR_MAX])

    with c = 1/2 for the regression tasks (2D pose, 3D pose, orientation) and 1 for the joint confidence
    (classification). Tasks without labels in the batch (loss NaN) are skipped; disabled tasks are not computed.

    With ``use_convention_adapter`` the 2D / 3D poses are mapped to the joint convention of each sample's dataset
    (targets["convention"], see pedrec_convention_adapter) before the pose losses; its regularization is added
    unweighted.
    """
    LOG_VAR_MIN = -8.0
    LOG_VAR_MAX = 4.0

    def __init__(self, device, use_p3d_loss: bool = True, use_orientation_loss: bool = True,
                 use_conf_loss: bool = True, use_convention_adapter: bool = False, num_joints: int = 26,
                 convention_adapter_reg: float = 1e-4, simcc_sigma: float = 6.0):
        super(PedRecNetLossHead, self).__init__()
        self.pose_loss_2d = Pose2DSimCCLoss(sigma=simcc_sigma)
        self.pose_loss_3d = Pose3DSimCCLoss(sigma=simcc_sigma)
        self.orientation_loss = BiternionLoss()
        self.conf_loss = JointConfLogitsLoss()
        self.log_vars = nn.Parameter(torch.zeros(4))
        self.device = device
        self.use_p3d_loss = use_p3d_loss
        self.use_orientation_loss = use_orientation_loss
        self.use_conf_loss = use_conf_loss
        self.convention_adapter = ConventionAdapter(num_joints, reg_weight=convention_adapter_reg) \
            if use_convention_adapter else None

    def adapt_outputs(self, outputs, targets):
        """Outputs with the 2D / 3D poses in the joint conventions of the samples (unchanged without adapter)."""
        if self.convention_adapter is None or "convention" not in targets:
            return outputs
        pose_2d, pose_3d = self.convention_adapter(outputs[0], outputs[1], targets["convention"])
        return (pose_2d, pose_3d) + tuple(outputs[2:])

    def reset_log_vars(self):
        """
        All tasks start with the same weight. Called at the start of a stage: the log variances of the predecessor stage
        are adapted to its tasks (e.g. 2D pose at the lower bound while a new 3D head would start 50x lower weighted).
        """
        with torch.no_grad():
            self.log_vars.zero_()

    def task_losses(self, outputs, targets, canonical_outputs=None):
        simcc_2d = outputs[3] if isinstance(outputs[3], tuple) else None
        simcc_3d = outputs[4] if isinstance(outputs[4], tuple) else None
        canon_2d = canonical_outputs[0] if canonical_outputs is not None else None
        canon_3d = canonical_outputs[1] if canonical_outputs is not None else None
        losses = [self.pose_loss_2d(outputs[0], targets["skeleton"], simcc_logits=simcc_2d,
                                    canonical_output=canon_2d), None, None, None]
        if self.use_p3d_loss:
            losses[1] = self.pose_loss_3d(outputs[1], targets["skeleton_3d"], simcc_logits=simcc_3d,
                                          canonical_output=canon_3d)
        if self.use_orientation_loss:
            losses[2] = self.orientation_loss(outputs[5], outputs[6], targets["orientation"])
        if self.use_conf_loss:
            losses[3] = self.conf_loss(outputs[7], targets["skeleton"])
        return losses

    def forward(self, outputs, targets):
        log_vars = self.log_vars.clamp(self.LOG_VAR_MIN, self.LOG_VAR_MAX)
        canonical_outputs = outputs
        outputs = self.adapt_outputs(outputs, targets)
        loss = 0 if self.convention_adapter is None else self.convention_adapter.regularization()
        for i, task_loss in enumerate(self.task_losses(outputs, targets, canonical_outputs=canonical_outputs)):
            if task_loss is None or torch.isnan(task_loss):
                continue
            factor = 1.0 if i == 3 else 0.5
            loss = loss + factor * torch.exp(-log_vars[i]) * task_loss + 0.5 * log_vars[i]
        return loss
