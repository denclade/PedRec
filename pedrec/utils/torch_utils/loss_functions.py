import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from pedrec.models.constants.skeleton_pedrec import SKELETON_PEDREC, SKELETON_PEDREC_JOINT as J

# Symmetric left/right bone pairs (joint indices) for anatomical 3D length-symmetry regularization
SYMMETRIC_BONE_PAIRS = (
    ((J.hip_center.value, J.left_hip.value), (J.hip_center.value, J.right_hip.value)),
    ((J.left_hip.value, J.left_knee.value), (J.right_hip.value, J.right_knee.value)),
    ((J.left_knee.value, J.left_ankle.value), (J.right_knee.value, J.right_ankle.value)),
    ((J.left_ankle.value, J.left_foot_end.value), (J.right_ankle.value, J.right_foot_end.value)),
    ((J.neck.value, J.left_shoulder.value), (J.neck.value, J.right_shoulder.value)),
    ((J.left_shoulder.value, J.left_elbow.value), (J.right_shoulder.value, J.right_elbow.value)),
    ((J.left_elbow.value, J.left_wrist.value), (J.right_elbow.value, J.right_wrist.value)),
    ((J.left_wrist.value, J.left_hand_end.value), (J.right_wrist.value, J.right_hand_end.value)),
)


def simcc_1d_kl_loss(logits: torch.Tensor, target_coord: torch.Tensor, mask: torch.Tensor,
                     sigma: float = 6.0) -> torch.Tensor:
    """
    1D KL divergence between predicted SimCC logits (B x J x N) and a normalized 1D Gaussian target centered at
    ``target_coord * (N - 1)`` for masked joints (mask: B x J bool). Computed in fp32.
    """
    if not mask.any():
        return torch.tensor(0.0, device=logits.device, dtype=torch.float32)
    sel_logits = logits[mask].float()  # M x N
    sel_coord = target_coord[mask].float().clamp(0.0, 1.0)  # M
    num_bins = sel_logits.shape[-1]
    bins = torch.arange(num_bins, device=sel_logits.device, dtype=torch.float32).unsqueeze(0)  # 1 x N
    mu = sel_coord.unsqueeze(1) * (num_bins - 1)  # M x 1
    target_dist = torch.exp(-0.5 * ((bins - mu) / sigma) ** 2)
    target_dist = target_dist / target_dist.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    log_pred = F.log_softmax(sel_logits, dim=-1)
    kl = F.kl_div(log_pred, target_dist, reduction="none").sum(dim=-1)
    return kl.mean()


class Pose2DL1Loss(nn.Module):
    def __init__(self):
        super(Pose2DL1Loss, self).__init__()
        self.l1 = nn.L1Loss()

    def forward(self, output, target):
        mask = target[:, :, 3] == 1
        a = output[mask]
        b = target[mask]
        return self.l1(a[:, 0:2], b[:, 0:2])


class Pose3DL1Loss(nn.Module):
    def __init__(self):
        super(Pose3DL1Loss, self).__init__()
        self.l1 = nn.L1Loss()

    def forward(self, output, target):
        mask = target[:, :, 4] == 1
        a = output[mask]
        b = target[mask]
        return self.l1(a[:, 0:3], b[:, 0:3])


class Pose2DSimCCLoss(nn.Module):
    """
    2D pose loss combining UDP L1 coordinate loss (on the convention-adapted coordinates) with 1D SimCC KL divergence
    (on the canonical 1D logits, with target shifted by the detached convention-adapter offset so KL sharpens peaks
    without pulling against the convention adapter).
    """

    def __init__(self, kl_weight: float = 0.02, sigma: float = 6.0):
        super().__init__()
        self.kl_weight = kl_weight
        self.sigma = sigma
        self.l1 = nn.L1Loss()

    def forward(self, output: torch.Tensor, target: torch.Tensor,
                simcc_logits: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                canonical_output: Optional[torch.Tensor] = None) -> torch.Tensor:
        mask = target[:, :, 3] == 1
        if not mask.any():
            return torch.tensor(float("nan"), device=output.device)
        loss = self.l1(output[mask][:, 0:2], target[mask][:, 0:2])
        if simcc_logits is not None and self.kl_weight > 0:
            gt_xy = target[:, :, 0:2]
            if canonical_output is not None:
                adapter_delta = (output[:, :, 0:2] - canonical_output[:, :, 0:2]).detach()
                gt_xy = (gt_xy - adapter_delta).clamp(0.0, 1.0)
            kl_x = simcc_1d_kl_loss(simcc_logits[0], gt_xy[:, :, 0], mask, self.sigma)
            kl_y = simcc_1d_kl_loss(simcc_logits[1], gt_xy[:, :, 1], mask, self.sigma)
            loss = loss + self.kl_weight * 0.5 * (kl_x + kl_y)
        return loss


class Pose3DSimCCLoss(nn.Module):
    """
    3D pose loss combining:
      1. Joint L1 loss (on convention-adapted coordinates)
      2. Kinematic bone-vector L1 loss on ``SKELETON_PEDREC`` edges (improves joint angles and proportions)
      3. Left/right bone-length symmetry L1 loss on the canonical 3D skeleton
      4. 1D SimCC KL divergence along x / y / z (adapter-aligned targets, sharpens depth/coordinate distributions)
    """

    def __init__(self, kl_weight: float = 0.02, bone_weight: float = 0.5, sym_weight: float = 0.1,
                 sigma: float = 6.0):
        super().__init__()
        self.kl_weight = kl_weight
        self.bone_weight = bone_weight
        self.sym_weight = sym_weight
        self.sigma = sigma
        self.l1 = nn.L1Loss()
        parents = [p for p, _ in SKELETON_PEDREC]
        children = [c for _, c in SKELETON_PEDREC]
        self.register_buffer("_bone_parents", torch.tensor(parents, dtype=torch.long), persistent=False)
        self.register_buffer("_bone_children", torch.tensor(children, dtype=torch.long), persistent=False)
        self.register_buffer("_sym_l_p", torch.tensor([lp for (lp, _), _ in SYMMETRIC_BONE_PAIRS], dtype=torch.long),
                             persistent=False)
        self.register_buffer("_sym_l_c", torch.tensor([lc for (_, lc), _ in SYMMETRIC_BONE_PAIRS], dtype=torch.long),
                             persistent=False)
        self.register_buffer("_sym_r_p", torch.tensor([rp for _, (rp, _) in SYMMETRIC_BONE_PAIRS], dtype=torch.long),
                             persistent=False)
        self.register_buffer("_sym_r_c", torch.tensor([rc for _, (_, rc) in SYMMETRIC_BONE_PAIRS], dtype=torch.long),
                             persistent=False)

    def _bone_vector_loss(self, pred_xyz: torch.Tensor, gt_xyz: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        valid = mask[:, self._bone_parents] & mask[:, self._bone_children]
        if not valid.any():
            return torch.tensor(0.0, device=pred_xyz.device, dtype=pred_xyz.dtype)
        pred_bones = pred_xyz[:, self._bone_children] - pred_xyz[:, self._bone_parents]
        gt_bones = gt_xyz[:, self._bone_children] - gt_xyz[:, self._bone_parents]
        return self.l1(pred_bones[valid], gt_bones[valid])

    def _symmetry_loss(self, canonical_xyz: torch.Tensor) -> torch.Tensor:
        left_vec = canonical_xyz[:, self._sym_l_c] - canonical_xyz[:, self._sym_l_p]
        right_vec = canonical_xyz[:, self._sym_r_c] - canonical_xyz[:, self._sym_r_p]
        left_len = torch.sqrt((left_vec * left_vec).sum(dim=-1) + 1e-8)
        right_len = torch.sqrt((right_vec * right_vec).sum(dim=-1) + 1e-8)
        return torch.mean(torch.abs(left_len - right_len))

    def forward(self, output: torch.Tensor, target: torch.Tensor,
                simcc_logits: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
                canonical_output: Optional[torch.Tensor] = None) -> torch.Tensor:
        mask = target[:, :, 4] == 1
        if not mask.any():
            return torch.tensor(float("nan"), device=output.device)
        pred_xyz = output[:, :, 0:3]
        gt_xyz = target[:, :, 0:3]
        loss = self.l1(pred_xyz[mask], gt_xyz[mask])
        if self.bone_weight > 0 and output.shape[1] > int(self._bone_children.max()):
            loss = loss + self.bone_weight * self._bone_vector_loss(pred_xyz, gt_xyz, mask)
        if self.sym_weight > 0 and output.shape[1] > int(self._sym_r_c.max()):
            canon_xyz = canonical_output[:, :, 0:3] if canonical_output is not None else pred_xyz
            loss = loss + self.sym_weight * self._symmetry_loss(canon_xyz)
        if simcc_logits is not None and self.kl_weight > 0:
            gt_canon = gt_xyz
            if canonical_output is not None:
                adapter_delta = (pred_xyz - canonical_output[:, :, 0:3]).detach()
                gt_canon = (gt_xyz - adapter_delta).clamp(0.0, 1.0)
            kl_x = simcc_1d_kl_loss(simcc_logits[0], gt_canon[:, :, 0], mask, self.sigma)
            kl_y = simcc_1d_kl_loss(simcc_logits[1], gt_canon[:, :, 1], mask, self.sigma)
            kl_z = simcc_1d_kl_loss(simcc_logits[2], gt_canon[:, :, 2], mask, self.sigma)
            loss = loss + self.kl_weight * (kl_x + kl_y + kl_z) / 3.0
        return loss


class BiternionLoss(nn.Module):
    """
    Normalized chord-distance loss on (cos, sin) vectors for theta and phi (Biternion nets):

        sqrt(2 * (1 - cos(angle difference)) + eps) / pi

    This equals 2 * sin(|Δθ| / 2) / pi ≈ |Δθ| / pi for small errors, matching the linear L1 scale of the 2D / 3D pose
    losses so Kendall uncertainty weighting does not over-weight orientation against pose. A small penalty keeps the
    vector norm close to 1 (well conditioned atan2).
    Targets: B x 2 x 5 (theta / pi, phi / 2pi, score, theta visible, phi visible), as for AngularErrorLoss.
    """

    EPS = 1e-6

    def __init__(self, norm_weight: float = 0.01):
        super(BiternionLoss, self).__init__()
        self.norm_weight = norm_weight
        self.nan = torch.tensor(float('nan'))

    def _chord_loss(self, vectors, angles, mask):
        vectors = vectors[mask].float()
        angles = angles[mask]
        norm = torch.norm(vectors, dim=-1)
        cos_diff = (vectors[:, 0] * torch.cos(angles) + vectors[:, 1] * torch.sin(angles)) / norm.clamp_min(1e-6)
        chord = torch.sqrt(2.0 * (1.0 - cos_diff).clamp_min(0.0) + self.EPS) - math.sqrt(self.EPS)
        return torch.mean(chord / math.pi) + self.norm_weight * torch.mean((norm - 1) ** 2)

    def forward(self, theta_vectors, phi_vectors, target):
        mask_theta = target[:, :, 3] == 1
        mask_phi = target[:, :, 4] == 1
        losses = []
        if mask_theta.any():
            losses.append(self._chord_loss(theta_vectors, target[:, :, 0] * math.pi, mask_theta))
        if mask_phi.any():
            losses.append(self._chord_loss(phi_vectors, target[:, :, 1] * 2 * math.pi, mask_phi))
        if not losses:
            return self.nan.to(target.device)
        return sum(losses) / len(losses)


class JointConfLogitsLoss(nn.Module):
    """Joint confidence loss on logits (BCEWithLogitsLoss, numerically stable and autocast safe)."""

    def __init__(self):
        super(JointConfLogitsLoss, self).__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, target):
        mask = target[:, :, 4] == 1  # joint supported by the dataset
        if not mask.any():
            return torch.tensor(float('nan'), device=logits.device)
        return self.bce(logits[mask].float(), target[mask][:, 2].float())
