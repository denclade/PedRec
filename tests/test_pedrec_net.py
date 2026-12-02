"""PedRecNet v2 heads, losses, multi task weighting, stage initialization and UDP; random weights on the CPU."""
import math

import numpy as np
import pytest
import torch

from pedrec.configs.pedrec_net_config import PedRecNetConfig
from pedrec.inference import gpu_ops
from pedrec.models.data_structures import ImageSize
from pedrec.networks.net_pedrec.pedrec_net import PedRecNet, PedRecNetLossHead
from pedrec.networks.net_pedrec.pedrec_net_factory import load_pedrec_net
from pedrec.networks.net_pedrec.pedrec_net_mtl_wrapper import PedRecNetMTLWrapper
from pedrec.networks.net_pedrec.pedrec_pose_conf_head_heatmap import simcc_1d_statistics
from pedrec.training.experiments.experiment_initializer import initialize_weights_with_same_name_and_shape
from pedrec.utils.augmentation_helper import get_affine_transforms, get_normalization_size, compute_bbox_info
from pedrec.utils.torch_utils.loss_functions import BiternionLoss, Pose2DSimCCLoss, Pose3DSimCCLoss, simcc_1d_kl_loss


def _targets(batch=2, joints=26, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {
        "skeleton": torch.cat([torch.rand(batch, joints, 2, generator=g), torch.ones(batch, joints, 3)], dim=2),
        "skeleton_3d": torch.cat([torch.rand(batch, joints, 3, generator=g), torch.ones(batch, joints, 3)], dim=2),
        "orientation": torch.cat([torch.rand(batch, 2, 2, generator=g), torch.ones(batch, 2, 3)], dim=2),
    }


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    net = PedRecNet(PedRecNetConfig())
    net.init_weights()
    return net


def test_outputs_and_loss(net):
    bbox_info = torch.tensor([[0.1, -0.05, 0.4], [-0.2, 0.1, 0.3]])
    outputs = net(torch.randn(2, 3, 256, 192), bbox_info)
    assert len(outputs) == 8
    assert outputs[0].shape == (2, 26, 3) and outputs[1].shape == (2, 26, 4) and outputs[2].shape == (2, 2, 2)
    assert isinstance(outputs[3], tuple) and len(outputs[3]) == 2
    assert outputs[3][0].shape == (2, 26, 384) and outputs[3][1].shape == (2, 26, 512)
    assert isinstance(outputs[4], tuple) and len(outputs[4]) == 3
    assert all(t.shape == (2, 26, 256) for t in outputs[4])
    assert outputs[5].shape == (2, 2, 2) and outputs[6].shape == (2, 2, 2) and outputs[7].shape == (2, 26)
    assert float(outputs[2].detach().min()) >= 0 and float(outputs[2].detach().max()) <= 1
    loss_head = PedRecNetLossHead(torch.device("cpu"))
    wrapper = PedRecNetMTLWrapper(net, loss_head)
    targets = _targets()
    targets["center"] = torch.tensor([[400.0, 300.0], [800.0, 500.0]])
    targets["scale"] = torch.tensor([[150.0, 200.0], [200.0, 260.0]])
    targets["img_size"] = torch.tensor([[1920.0, 1080.0], [1920.0, 1080.0]])
    _, loss = wrapper(torch.randn(2, 3, 256, 192), targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert loss_head.log_vars.grad is not None
    assert net.head_conf.mlp[0].weight.grad is not None
    assert net.head_orientation.body_orientation.vectors.weight.grad is not None
    assert net.head_orientation.head_roi_proj[0].weight.grad is not None
    assert net.head_pose_3d.encoder.bbox_film[2].weight.grad is not None


def test_kendall_weighting_formula():
    head = PedRecNetLossHead(torch.device("cpu"))
    s = [0.5, -0.5, 1.0, 0.0]
    with torch.no_grad():
        head.log_vars.copy_(torch.tensor(s))
    losses = [torch.tensor(1.0), torch.tensor(2.0), torch.tensor(0.5), torch.tensor(0.3)]
    head.task_losses = lambda outputs, targets, canonical_outputs=None: losses
    expected = sum((1.0 if i == 3 else 0.5) * math.exp(-s[i]) * losses[i].item() + 0.5 * s[i] for i in range(4))
    assert abs(head(None, None).item() - expected) < 1e-5


def test_weighting_bounds_cover_small_pose_losses():
    """The optimal log variance log(L) of a converged normalized pose loss (~0.005) must lie inside the bounds."""
    head = PedRecNetLossHead(torch.device("cpu"), use_p3d_loss=False, use_orientation_loss=False,
                             use_conf_loss=False)
    with torch.no_grad():
        head.log_vars.copy_(torch.tensor([math.log(0.005), 0.0, 0.0, 0.0]))
    head.task_losses = lambda outputs, targets, canonical_outputs=None: [torch.tensor(0.005), None, None, None]
    expected = 0.5 * 1.0 + 0.5 * math.log(0.005)
    assert abs(head(None, None).item() - expected) < 1e-5
    head.reset_log_vars()
    assert torch.equal(head.log_vars.detach(), torch.zeros(4))


def test_weighting_skips_missing_and_disabled_tasks():
    head = PedRecNetLossHead(torch.device("cpu"), use_p3d_loss=False)
    losses = [torch.tensor(1.0), None, torch.tensor(float("nan")), torch.tensor(0.3)]
    head.task_losses = lambda outputs, targets, canonical_outputs=None: losses
    assert abs(head(None, None).item() - (0.5 * 1.0 + 0.3)) < 1e-6


def test_biternion_loss_is_continuous_at_wrap_around():
    loss = BiternionLoss(norm_weight=0)

    def eval_angle(target_deg: float, pred_deg: float) -> torch.Tensor:
        target = torch.zeros(1, 2, 5)
        target[:, :, 3:] = 1
        target[:, :, 0] = 0.5
        target[:, :, 1] = target_deg / 360.0
        theta = torch.tensor([[[0.0, 1.0], [0.0, 1.0]]], requires_grad=True)  # 90 degrees (exact match)
        phi = torch.tensor([[[math.cos(math.radians(pred_deg)), math.sin(math.radians(pred_deg))]] * 2],
                           requires_grad=True)
        val = loss(theta, phi, target)
        val.backward()
        assert torch.isfinite(theta.grad).all() and torch.isfinite(phi.grad).all()
        return val.detach()

    # Exact match has ~0 loss and finite gradients (no sqrt(0) singularity)
    assert eval_angle(90.0, 90.0).item() < 1e-6
    # Wrap-around continuity: 359 vs 1 deg equals 179 vs 181 deg (~2 deg / 180 deg, averaged with 0 theta error)
    wrap_err = eval_angle(359.0, 1.0).item()
    mid_err = eval_angle(179.0, 181.0).item()
    assert abs(wrap_err - mid_err) < 1e-6
    assert 0.004 < wrap_err < 0.007
    # Linear scaling in angle error (unlike quadratic 1 - cos which scales 4x for 2x angle)
    err_10 = eval_angle(0.0, 10.0).item()
    err_20 = eval_angle(0.0, 20.0).item()
    assert 1.9 < err_20 / err_10 < 2.1


def test_simcc_1d_statistics():
    peaked = torch.full((1, 1, 384), -20.0)
    peaked[0, 0, 192] = 20.0
    flat = torch.zeros(1, 1, 384)
    stats = simcc_1d_statistics(torch.cat([peaked, flat], dim=1))
    assert stats.shape == (1, 2, 6)
    assert stats[0, 0, 0] > 0.99 and stats[0, 0, 1] < 0.01 and stats[0, 0, 2] < 0.01  # peak, entropy, spread
    assert stats[0, 1, 0] < 0.01 and stats[0, 1, 1] > 0.99 and stats[0, 1, 2] > 0.25
    assert abs(float(stats[0, 0, 3]) - 192.0 / 383.0) < 1e-3
    assert stats[0, 0, 4] > 0.9 and abs(float(stats[0, 1, 4])) < 1e-5  # max logit contrast


def test_pose_3d_head_enforces_canonical_pelvis_consistency(net):
    from pedrec.models.constants.skeleton_pedrec import SKELETON_PEDREC_JOINT as J
    net.eval()
    with torch.no_grad():
        _, pose_3d, *_ = net(torch.randn(2, 3, 256, 192))
    hip_center = pose_3d[:, J.hip_center.value, :3]
    hip_mid = 0.5 * (pose_3d[:, J.left_hip.value, :3] + pose_3d[:, J.right_hip.value, :3])
    assert torch.allclose(hip_center, torch.full_like(hip_center, 0.5), atol=1e-6)
    assert torch.allclose(hip_mid, torch.full_like(hip_mid, 0.5), atol=1e-5)


def test_conf_head_uses_neck_features_and_cross_joint_context():
    from pedrec.networks.net_pedrec.pedrec_pose_conf_head_heatmap import PedRecPoseConfHeadHeatmap
    torch.manual_seed(0)
    cfg = PedRecNetConfig()
    head = PedRecPoseConfHeadHeatmap(cfg).eval()
    s2d = (torch.randn(1, 26, 384), torch.randn(1, 26, 512))
    s3d = (torch.randn(1, 26, 256), torch.randn(1, 26, 256), torch.randn(1, 26, 256))
    neck_a = torch.randn(1, cfg.model.neck_channels, 32, 24)
    neck_b = neck_a + 3.0
    s2d_mod = (s2d[0].clone(), s2d[1].clone())
    s2d_mod[0][:, 10] += 5.0  # change only joint 10
    with torch.no_grad():
        _, logits_a = head(s2d, s3d, neck_a)
        _, logits_b = head(s2d, s3d, neck_b)
        _, logits_mod = head(s2d_mod, s3d, neck_a)
    assert not torch.allclose(logits_a, logits_b, atol=1e-3)
    # Cross-joint context: modifying joint 10 affects other joints' logits too
    assert not torch.allclose(logits_a[:, :10], logits_mod[:, :10], atol=1e-5)


def test_simcc_compute_budget_and_cliff_head_roi():
    from torch.utils.flop_counter import FlopCounterMode
    torch.manual_seed(0)
    net = PedRecNet(PedRecNetConfig()).eval()
    net.init_weights()
    x = torch.randn(1, 3, 256, 192)
    bb_a = torch.tensor([[0.25, 0.0, 0.3]])
    bb_b = torch.tensor([[-0.25, 0.1, 0.6]])
    with torch.inference_mode(), FlopCounterMode(display=False) as fc:
        out_a = net(x, bb_a)
    gmacs = fc.get_total_flops() / 2e9
    assert gmacs < 3.0, f"SimCC-3D PedRecNet should stay below 3.0 GMACs/crop, got {gmacs:.2f}"
    # Non-zero CLIFF film weights affect 3D pose; orientation head uses bbox_info directly
    with torch.no_grad():
        net.head_pose_3d.encoder.bbox_film[2].weight.fill_(0.2)
        out_a = net(x, bb_a)
        out_b = net(x, bb_b)
    assert not torch.allclose(out_a[1][..., :3], out_b[1][..., :3], atol=1e-4)
    assert not torch.allclose(out_a[2], out_b[2], atol=1e-4)
    # Head RoI changes head orientation without altering body orientation
    feats = net.backbone(x)
    f4_mod = feats[0] + 5.0
    with torch.no_grad():
        ori_a, _, _ = net.head_orientation(feats[-1], out_a[1], bb_a, feats[0], out_a[0])
        ori_b, _, _ = net.head_orientation(feats[-1], out_a[1], bb_a, f4_mod, out_a[0])
    assert torch.allclose(ori_a[:, 0], ori_b[:, 0], atol=1e-6)  # body unchanged
    assert not torch.allclose(ori_a[:, 1], ori_b[:, 1], atol=1e-5)  # head changed


def test_bbox_info_flip_equivariance():
    img_size = np.array([1920.0, 1080.0], dtype=np.float32)
    center = np.array([320.0, 480.0], dtype=np.float32)
    center_flipped = np.array([img_size[0] - center[0] - 1.0, center[1]], dtype=np.float32)
    scale = np.array([150.0, 200.0], dtype=np.float32)
    a = compute_bbox_info(center, scale, img_size)
    b = compute_bbox_info(center_flipped, scale, img_size)
    assert abs(a[0] + b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6 and abs(a[2] - b[2]) < 1e-6


def test_simcc_and_anatomical_losses():
    from pedrec.models.constants.skeleton_pedrec import SKELETON_PEDREC_JOINT as J
    # KL loss is minimized at the target bin
    logits = torch.full((1, 2, 128), -5.0)
    logits[0, 0, 64] = 10.0
    logits[0, 1, 64] = 10.0
    mask = torch.ones(1, 2, dtype=torch.bool)
    kl_match = simcc_1d_kl_loss(logits, torch.tensor([[64 / 127.0, 64 / 127.0]]), mask, sigma=6.0)
    kl_off = simcc_1d_kl_loss(logits, torch.tensor([[10 / 127.0, 110 / 127.0]]), mask, sigma=6.0)
    assert kl_match < kl_off
    # Symmetry loss is zero for symmetric skeleton and positive for asymmetric limb
    pose = torch.full((1, 26, 4), 0.5)
    pose[0, J.left_shoulder.value, :3] = torch.tensor([0.6, 0.7, 0.5])
    pose[0, J.right_shoulder.value, :3] = torch.tensor([0.4, 0.7, 0.5])
    pose[0, J.left_elbow.value, :3] = torch.tensor([0.6, 0.6, 0.5])
    pose[0, J.right_elbow.value, :3] = torch.tensor([0.4, 0.6, 0.5])
    loss_3d = Pose3DSimCCLoss(kl_weight=0.0, bone_weight=0.5, sym_weight=1.0)
    assert loss_3d._symmetry_loss(pose[:, :, :3]).item() < 1e-6
    pose_asym = pose.clone()
    pose_asym[0, J.left_elbow.value, 1] = 0.4  # elongate left upper arm
    assert loss_3d._symmetry_loss(pose_asym[:, :, :3]).item() > 0.01
    # Pose2DSimCCLoss runs cleanly
    p2_loss = Pose2DSimCCLoss()(torch.rand(2, 26, 3), _targets()["skeleton"],
                                simcc_logits=(torch.randn(2, 26, 384), torch.randn(2, 26, 512)))
    assert torch.isfinite(p2_loss)


def test_simcc_soft_argmax_stays_fp32_under_bf16_autocast():
    from pedrec.networks.net_pedrec.pedrec_pose_heads import SoftArgmax1d as SimCCSoftArgmax1d
    logits = torch.zeros(1, 2, 384, dtype=torch.bfloat16)
    logits[0, 0, 192] = 8.0
    logits_shifted = logits.clone()
    logits_shifted[0, 0, 193] = 4.0
    sa = SimCCSoftArgmax1d(384)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        c1 = sa(logits)
        c2 = sa(logits_shifted)
    ref = sa(logits_shifted.float())
    assert c1.dtype == torch.float32 and torch.allclose(c2, ref, atol=1e-6)
    assert abs(float(c2[0, 0] - c1[0, 0])) > 1e-5


def test_initialization_from_predecessor_checkpoint(tmp_path, net):
    """Matching weights are taken over, unknown keys and shape mismatches keep the initialization."""
    torch.manual_seed(1)
    source = PedRecNetMTLWrapper(PedRecNet(PedRecNetConfig()), PedRecNetLossHead(torch.device("cpu")))
    state = {k: v for k, v in source.state_dict().items() if not k.startswith("model.head_orientation.")}
    state["model.head_orientation.body_orientation.vectors.weight"] = torch.zeros(3, 3)  # shape mismatch
    state["model.unknown.weight"] = torch.zeros(1)
    path = str(tmp_path / "experiment_pedrec_v2_x_0.pth")
    torch.save(state, path)
    target = PedRecNetMTLWrapper(net, PedRecNetLossHead(torch.device("cpu")))
    orientation_before = net.head_orientation.body_orientation.vectors.weight.clone()
    initialize_weights_with_same_name_and_shape(target, path)
    first_backbone_param = next(net.backbone.parameters())
    assert torch.equal(first_backbone_param, next(source.model.backbone.parameters()))
    assert torch.equal(net.head_pose_3d.fc_z.weight, source.model.head_pose_3d.fc_z.weight)
    assert torch.equal(net.head_orientation.body_orientation.vectors.weight, orientation_before)


def test_load_pedrec_net_from_training_checkpoint(tmp_path, net):
    path = str(tmp_path / "experiment_pedrec_v2_x_0.pth")
    torch.save(PedRecNetMTLWrapper(net, PedRecNetLossHead(torch.device("cpu"))).state_dict(), path)
    loaded = load_pedrec_net(path)  # MTL checkpoint with the model. prefix
    x = torch.randn(1, 3, 256, 192)
    with torch.no_grad():
        assert torch.allclose(loaded(x)[0], net.eval()(x)[0], atol=1e-5)


def test_crop_normalize_roundtrip():
    """Dataset normalization (UDP) and the inference back-transformation must be inverse to each other."""
    input_size = ImageSize(192, 256)
    bb = np.array([500, 400, 150, 300, 1, 0], dtype=np.float32)
    trans, trans_inv = gpu_ops.get_crop_transforms([bb], input_size)
    joints = np.array([[480.0, 300.0], [530.0, 520.0], [500.0, 400.0]])
    crop = np.c_[joints, np.ones(3)] @ trans[0].T  # dataset: image -> crop pixels
    normalized = crop / get_normalization_size(input_size)
    scale = torch.from_numpy(get_normalization_size(input_size))
    back = gpu_ops.transform_coords_2d(torch.tensor(normalized, dtype=torch.float32)[None] * scale,
                                       torch.from_numpy(trans_inv))
    assert np.abs(back[0].numpy() - joints).max() < 1e-2
    # UDP: the bb center maps to the center pixel of the crop
    center = np.array([[500.0, 400.0, 1.0]]) @ get_affine_transforms(bb[:2], np.array([150, 200]), 0, input_size)[0].T
    assert np.allclose(center, [[95.5, 127.5]])


def _random_adapter():
    from pedrec.networks.net_pedrec.pedrec_convention_adapter import ConventionAdapter
    torch.manual_seed(0)
    adapter = ConventionAdapter()
    with torch.no_grad():
        adapter.offsets.normal_(0, 0.1)
    return adapter


def test_convention_adapter_identity_and_fixed_joints():
    from pedrec.models.constants.skeleton_pedrec import SKELETON_PEDREC_JOINT as J
    from pedrec.networks.net_pedrec.pedrec_convention_adapter import ConventionAdapter, NO_CONVENTION
    pose_2d, pose_3d = torch.rand(4, 26, 3), torch.rand(4, 26, 4)
    adapted_2d, adapted_3d = ConventionAdapter()(pose_2d, pose_3d, torch.tensor([0, 1, 2, 3]))
    assert torch.allclose(adapted_2d, pose_2d) and torch.allclose(adapted_3d, pose_3d)  # starts as identity
    adapter = _random_adapter()
    assert torch.allclose(adapter.matrices().sum(dim=-1), torch.ones(len(adapter.conventions), 26))
    adapted_2d, adapted_3d = adapter(pose_2d, pose_3d, torch.tensor([NO_CONVENTION, 2, 2, 5]))
    assert torch.allclose(adapted_2d[0], pose_2d[0]) and torch.allclose(adapted_3d[0], pose_3d[0])  # SIM
    for joint in (J.left_knee, J.right_ankle, J.left_elbow, J.right_wrist):  # anatomically defined: fixed
        assert torch.allclose(adapted_2d[:, joint.value], pose_2d[:, joint.value])
    assert not torch.allclose(adapted_2d[1, J.left_hip.value], pose_2d[1, J.left_hip.value])
    root = J.hip_center.value
    assert torch.allclose(adapted_3d[:, root, :3], pose_3d[:, root, :3], atol=1e-6)  # root kept
    assert torch.equal(adapted_3d[..., 3], pose_3d[..., 3]) and torch.equal(adapted_2d[..., 2], pose_2d[..., 2])


def test_convention_adapter_is_rotation_and_flip_equivariant():
    from pedrec.utils.skeleton_helper_3d import flip_lr_joints_3d
    adapter = _random_adapter()
    pose_3d = torch.rand(1, 26, 3)
    convention = torch.tensor([2])
    angle = 0.7
    rotation = torch.tensor([[math.cos(angle), 0, math.sin(angle)], [0, 1, 0], [-math.sin(angle), 0, math.cos(angle)]])
    _, adapted = adapter(pose_3d[..., :2], pose_3d, convention)
    _, adapted_rotated = adapter(pose_3d[..., :2], pose_3d @ rotation.T, convention)
    assert torch.allclose(adapted_rotated, adapted @ rotation.T, atol=1e-5)
    flipped = torch.from_numpy(flip_lr_joints_3d(pose_3d[0].numpy().copy()))[None]
    _, adapted_flipped = adapter(flipped[..., :2], flipped, convention)
    expected = torch.from_numpy(flip_lr_joints_3d(adapted[0].detach().numpy().copy()))[None]
    assert torch.allclose(adapted_flipped, expected, atol=1e-5)


def test_convention_adapter_does_not_hide_a_shift_against_the_root():
    """The root takes no offsets from the hips (the canonical root is their mean, such weights are free): a shift of all
    other joints against the root must reach the loss (v2-2026-10-28: root <- 0.86 * hip mean, the canonical skeleton
    drifted ~20 cm on studio images while the adapted poses matched the labels)."""
    from pedrec.models.constants.skeleton_pedrec import SKELETON_PEDREC_JOINT as J
    adapter = _random_adapter()
    root = J.hip_center.value
    with torch.no_grad():  # the learned weights of v2-2026-10-28
        adapter.offsets[:, root, J.left_hip.value] = 0.4
        adapter.offsets[:, root, J.right_hip.value] = 0.4
    weights = adapter.offset_weights()
    assert torch.all(weights[:, root, [J.left_hip.value, J.right_hip.value, J.spine_center.value]] == 0)
    pose_3d = torch.rand(4, 26, 3)
    t = torch.tensor([0.05, -0.03, 0.04])
    shifted = pose_3d + t
    shifted[:, root] = pose_3d[:, root]
    convention = torch.tensor([2, 3, 4, 5])
    _, adapted = adapter(pose_3d[..., :2], pose_3d, convention)
    _, adapted_shifted = adapter(shifted[..., :2], shifted, convention)
    others = [k for k in range(26) if k != root]
    passed_on = ((adapted_shifted - adapted)[:, others] @ t) / (t @ t)
    assert passed_on.min() > 0.5  # 0.14 with the hip weights


def test_convention_adapter_learns_a_hip_convention():
    """Targets with the hips moved down by 15 % of the torso: only the adapter is trained and recovers the offset."""
    from pedrec.models.constants.skeleton_pedrec import SKELETON_PEDREC_JOINT as J
    from pedrec.networks.net_pedrec.pedrec_convention_adapter import ConventionAdapter, get_convention_index
    torch.manual_seed(0)
    pose = torch.rand(256, 26, 3)
    neck, hc = pose[:, J.neck.value], pose[:, J.hip_center.value]
    target = pose.clone()
    for hip in (J.left_hip, J.right_hip, J.hip_center):
        target[:, hip.value] -= 0.15 * (neck - hc)
    target -= target[:, J.hip_center.value:J.hip_center.value + 1] - hc[:, None]
    adapter = ConventionAdapter(reg_weight=0)
    optimizer = torch.optim.Adam(adapter.parameters(), lr=0.01)
    convention = torch.full((256,), get_convention_index("h36m"))
    errors = []
    for _ in range(300):
        _, adapted = adapter(pose[..., :2], pose, convention)
        error = (adapted - target).abs().mean()
        optimizer.zero_grad()
        error.backward()
        optimizer.step()
        errors.append(error.item())
    assert errors[-1] < 0.1 * errors[0]
    description = adapter.describe()[get_convention_index("h36m")]
    assert description.startswith("h36m: ") and "hip_center" not in description  # root stays at the origin


def test_loss_head_without_adapter_ignores_conventions():
    head = PedRecNetLossHead(torch.device("cpu"))
    assert head.convention_adapter is None
    outputs = (torch.rand(2, 26, 3), torch.rand(2, 26, 4))
    assert head.adapt_outputs(outputs, {"convention": torch.tensor([2, 3])}) is outputs


def test_extract_network_from_checkpoint_with_convention_adapter(tmp_path, net):
    from pedrec.tools.networks.mtl_net_extractor import mtl_to_net
    path, output = str(tmp_path / "mtl.pth"), str(tmp_path / "net.pth")
    torch.save(PedRecNetMTLWrapper(net, PedRecNetLossHead(torch.device("cpu"), use_convention_adapter=True))
               .state_dict(), path)
    mtl_to_net(PedRecNetMTLWrapper(PedRecNet(PedRecNetConfig()), PedRecNetLossHead(torch.device("cpu"))), path, output)
    loaded = load_pedrec_net(path)  # inference loads only the network
    assert torch.equal(next(loaded.parameters()), next(net.parameters()))
    assert set(torch.load(output, weights_only=True)) == set(net.state_dict())


def test_validate_pedrec_load_net_handles_adapter_and_plain_weights(tmp_path, net):
    from pedrec.evaluations.validate_pedrec import load_net
    device = torch.device("cpu")
    mtl_path = str(tmp_path / "mtl_adapter.pth")
    plain_path = str(tmp_path / "plain_net.pth")

    loss_head = PedRecNetLossHead(device, use_convention_adapter=True)
    with torch.no_grad():
        loss_head.convention_adapter.offsets.fill_(0.05)
    torch.save(PedRecNetMTLWrapper(net, loss_head).state_dict(), mtl_path)
    torch.save(net.state_dict(), plain_path)

    loaded_mtl = load_net(mtl_path, device)
    assert loaded_mtl.loss_head.convention_adapter is not None
    assert loaded_mtl.adapt_eval_outputs is True
    assert torch.allclose(loaded_mtl.loss_head.convention_adapter.offsets, loss_head.convention_adapter.offsets)

    loaded_canonical = load_net(mtl_path, device, adapt_eval_outputs=False)
    assert loaded_canonical.adapt_eval_outputs is False

    loaded_plain = load_net(plain_path, device)
    assert loaded_plain.loss_head.convention_adapter is None
    assert torch.equal(next(loaded_plain.model.parameters()), next(net.parameters()))


def test_coco_to_results_reads_coco_id_from_dataset_annotations(tmp_path, net):
    import pandas as pd
    from pedrec.tools.resultwriters import coco_to_results

    class _DummyCocoVal(torch.utils.data.Dataset):
        annotations = [{"coco_id": 4201}, {"coco_id": 4202}]

        def __len__(self):
            return len(self.annotations)

        def __getitem__(self, idx):
            img = torch.zeros(3, 256, 192, dtype=torch.float32)
            skeleton = np.zeros((26, 5), dtype=np.float32)
            skeleton[:, 3:] = 1.0
            orientation = np.zeros((2, 5), dtype=np.float32)
            orientation[0, 4] = 1.0
            return img, {
                "idx": idx,
                "center": np.array([100.0, 120.0], dtype=np.float32),
                "scale": np.array([1.0, 1.0], dtype=np.float32),
                "rotation": np.float32(0.0),
                "skeleton": skeleton,
                "orientation": orientation,
                "img_path": f"00000000000{idx}.jpg",
                "img_size": np.array([640.0, 480.0], dtype=np.float32),
            }

    weights_path = str(tmp_path / "net.pth")
    torch.save(net.state_dict(), weights_path)
    out_dir = str(tmp_path / "results")
    coco_to_results.main(out_dir, "test_run", PedRecNetConfig(), _DummyCocoVal(), weights_path, num_workers=0)

    pred_df = pd.read_pickle(tmp_path / "results" / "COCO_pred_df_test_run.pkl")
    gt_df = pd.read_pickle(tmp_path / "results" / "COCO_gt_df_test_run.pkl")
    assert pred_df["coco_id"].tolist() == [4201, 4202]
    assert gt_df["coco_id"].tolist() == [4201, 4202]


def test_convention_adapter_describes_net_offsets_in_body_coordinates():
    from pedrec.models.constants.skeleton_pedrec import SKELETON_PEDREC_JOINT as J
    from pedrec.networks.net_pedrec.pedrec_convention_adapter import ConventionAdapter, get_convention_index
    adapter = ConventionAdapter()
    h36m = get_convention_index("h36m")
    with torch.no_grad():  # wider hips: left_hip -= 0.1 (right_hip - left_hip), symmetrized to 0.05 per side
        adapter.offsets[h36m, J.left_hip.value, J.right_hip.value] = -0.1
    displacement = adapter.displacements()[h36m]
    assert displacement[J.left_hip.value, 0] > 10 and displacement[J.right_hip.value, 0] < -10  # mm, outwards
    assert "hip out +1.1 up +0.0 fwd +0.0 cm" in adapter.describe()[h36m]
    assert adapter.describe()[get_convention_index("fit3d")] == "fit3d: identity"


def test_joint_bias_body_shows_convention_offsets():
    from pedrec.evaluations.eval_np.eval_pose_3d import get_joint_bias_body
    from pedrec.models.constants.skeleton_pedrec import SKELETON_PEDREC_JOINT as J
    from pedrec.networks.net_pedrec.pedrec_convention_adapter import get_reference_pose
    rng = np.random.default_rng(0)
    reference = get_reference_pose().numpy()
    targets, preds = [], []
    for _ in range(8):  # random body rotations around the vertical axis
        angle = rng.uniform(0, 2 * np.pi)
        rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
        pred = reference.copy()
        pred[J.left_hip.value, 0] += 20  # hips 2 cm wider
        pred[J.right_hip.value, 0] -= 20
        pred[J.head_upper.value, 1] -= 30  # head top 3 cm lower
        targets.append(np.concatenate([reference @ rotation.T, np.ones((26, 3))], axis=1))
        preds.append(np.concatenate([pred @ rotation.T, np.ones((26, 1))], axis=1))
    bias = get_joint_bias_body(np.stack(targets), np.stack(preds))
    assert np.allclose(bias[J.left_hip.value], [20, 0, 0], atol=0.5)
    assert np.allclose(bias[J.right_hip.value], [20, 0, 0], atol=0.5)  # outwards for both sides
    assert np.allclose(bias[J.head_upper.value], [0, -30, 0], atol=0.5)
    assert np.allclose(bias[J.left_knee.value], 0, atol=0.5)


def test_joint_bias_body_2d_in_percent_of_torso():
    from pedrec.evaluations.eval_np.eval_pose_2d import get_joint_bias_body_2d
    from pedrec.models.constants.skeleton_pedrec import SKELETON_PEDREC_JOINT as J
    from pedrec.networks.net_pedrec.pedrec_convention_adapter import get_reference_pose
    reference = get_reference_pose().numpy()[:, :2] * np.array([1, -1]) + 500  # image: y down
    for scale in (0.2, 0.5):  # independent of the person size in pixels
        target = reference * scale
        pred = target.copy()
        torso = np.linalg.norm((target[J.left_shoulder.value] + target[J.right_shoulder.value]) / 2 -
                               target[J.hip_center.value])
        pred[J.left_hip.value, 0] += 0.1 * torso  # hips 10 % torso wider (left side is image right here)
        pred[J.right_hip.value, 0] -= 0.1 * torso
        pred[J.head_upper.value, 1] += 0.05 * torso  # head top 5 % lower (image y down)
        labels = np.concatenate([target, np.ones((26, 3))], axis=1)[None]
        bias = get_joint_bias_body_2d(labels, np.concatenate([pred, np.ones((26, 3))], axis=1)[None])
        assert np.allclose(bias[J.left_hip.value], [10, 0], atol=0.1)
        assert np.allclose(bias[J.right_hip.value], [10, 0], atol=0.1)
        assert np.allclose(bias[J.head_upper.value], [0, -5], atol=0.1)


def test_joint_bias_is_a_median_robust_to_failures():
    from pedrec.evaluations.eval_np.eval_pose_3d import get_joint_bias_body
    from pedrec.models.constants.skeleton_pedrec import SKELETON_PEDREC_JOINT as J
    from pedrec.networks.net_pedrec.pedrec_convention_adapter import get_reference_pose
    reference = get_reference_pose().numpy()
    target = np.repeat(np.concatenate([reference, np.ones((26, 3))], axis=1)[None], 5, axis=0)
    pred = target.copy()
    pred[:, J.head_upper.value, 1] -= 20  # 2 cm lower in all frames
    pred[0, J.head_upper.value, 1] -= 500  # one failure
    assert np.isclose(get_joint_bias_body(target, pred)[J.head_upper.value, 1], -20)
