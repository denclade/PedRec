"""
Outdoor / in-the-wild 3D pose evaluation of a PedRecNet checkpoint on 3DPW (default: test split).

Reports canonical (unadapted) root-relative MPJPE, Procrustes-aligned PA-MPJPE (similarity transform: scale + rotation
+ translation) and 3D-PCK@150mm on both:
  * the standard 14-joint 3DPW evaluation subset (directly comparable to HMR / NLF / InstantHMR / Multi-HMR)
  * all supported SMPL joints present in the dataset

    mise run eval:3dpw --weights data/models/pedrec/experiment_pedrec_v2_p2d3d_c_o_0_net.pth
"""
import sys

sys.path.append(".")

import argparse
import os
from typing import Dict, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from pedrec.configs import default_paths
from pedrec.configs.dataset_configs import get_h36m_val_dataset_cfg_default
from pedrec.datasets.pedrec_dataset import PedRecDataset
from pedrec.models.constants.dataset_constants import DatasetType
from pedrec.models.constants.skeleton_pedrec import SKELETON_PEDREC_JOINT as J
from pedrec.networks.net_pedrec.pedrec_net_factory import load_pedrec_net
from pedrec.utils.augmentation_helper import bbox_info_from_labels
from pedrec.utils.torch_utils.torch_helper import get_device

# Standard 14-joint 3DPW evaluation set (ankles, knees, hips, wrists, elbows, shoulders, neck, head)
PW3D_EVAL_14 = (
    J.right_ankle.value, J.right_knee.value, J.right_hip.value,
    J.left_hip.value, J.left_knee.value, J.left_ankle.value,
    J.right_wrist.value, J.right_elbow.value, J.right_shoulder.value,
    J.left_shoulder.value, J.left_elbow.value, J.left_wrist.value,
    J.neck.value, J.head_lower.value,
)


def procrustes_align(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """
    Similarity alignment (Umeyama / Procrustes: optimal scale, rotation without reflection, translation) of
    ``pred`` (K x 3) onto ``target`` (K x 3).
    """
    mu_p = pred.mean(axis=0, keepdims=True)
    mu_t = target.mean(axis=0, keepdims=True)
    p0 = pred - mu_p
    t0 = target - mu_t
    var_p = float(np.sum(p0 * p0))
    if var_p < 1e-12:
        return np.broadcast_to(mu_t, pred.shape).copy()
    cov = p0.T @ t0
    u, s, vt = np.linalg.svd(cov)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1
        s[-1] *= -1
        r = vt.T @ u.T
    scale = float(np.sum(s)) / var_p
    return scale * (p0 @ r.T) + mu_t


def compute_3d_metrics(
    pred_mm: np.ndarray,
    gt_mm: np.ndarray,
    valid_mask: np.ndarray,
    joint_subset: Optional[Sequence[int]] = None,
    pck_thresh_mm: float = 150.0,
) -> Dict[str, float]:
    """
    Computes root-relative MPJPE (mm), PA-MPJPE (mm) and 3D-PCK@threshold (%) over (N, J, 3) predictions and GT.
    """
    if joint_subset is not None:
        idx = np.asarray(joint_subset, dtype=int)
        pred_mm = pred_mm[:, idx]
        gt_mm = gt_mm[:, idx]
        valid_mask = valid_mask[:, idx]

    mpjpe_errs = []
    pa_errs = []
    for p, g, m in zip(pred_mm, gt_mm, valid_mask):
        if int(m.sum()) < 3:
            continue
        pv, gv = p[m], g[m]
        mpjpe_errs.append(np.linalg.norm(pv - gv, axis=-1))
        aligned = procrustes_align(pv, gv)
        pa_errs.append(np.linalg.norm(aligned - gv, axis=-1))

    if not mpjpe_errs:
        return {"mpjpe_mm": float("nan"), "pa_mpjpe_mm": float("nan"), "pck3d_150": float("nan"), "samples": 0}
    all_mpjpe = np.concatenate(mpjpe_errs)
    all_pa = np.concatenate(pa_errs)
    return {
        "mpjpe_mm": float(np.mean(all_mpjpe)),
        "pa_mpjpe_mm": float(np.mean(all_pa)),
        "pck3d_150": float(np.mean(all_mpjpe <= pck_thresh_mm) * 100.0),
        "samples": len(mpjpe_errs),
    }


@torch.inference_mode()
def evaluate_3d_dataset(
    net: torch.nn.Module,
    dataset: PedRecDataset,
    device: torch.device,
    skeleton_3d_range: float = 3000.0,
    batch_size: int = 48,
    num_workers: int = 4,
    joint_subset: Optional[Sequence[int]] = PW3D_EVAL_14,
    desc: str = "3D eval",
) -> Dict[str, Dict[str, float]]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    net.eval()
    preds_all, gts_all, masks_all = [], [], []
    for images, labels in tqdm(loader, desc=desc, unit="batch", dynamic_ncols=True):
        images = images.to(device)
        bbox_info = bbox_info_from_labels(labels, device=device)
        outputs = net(images, bbox_info) if bbox_info is not None else net(images)
        pred_3d = (outputs[1][..., :3].float().cpu().numpy() - 0.5) * skeleton_3d_range
        gt = labels["skeleton_3d"].numpy()
        gt_3d = (gt[..., :3] - 0.5) * skeleton_3d_range
        mask = (gt[..., 3] == 1) & (gt[..., 4] == 1) & np.isfinite(gt_3d).all(axis=-1)
        preds_all.append(pred_3d)
        gts_all.append(gt_3d)
        masks_all.append(mask)

    pred_mm = np.concatenate(preds_all, axis=0)
    gt_mm = np.concatenate(gts_all, axis=0)
    valid_mask = np.concatenate(masks_all, axis=0)
    results = {"all": compute_3d_metrics(pred_mm, gt_mm, valid_mask, joint_subset=None)}
    if joint_subset is not None:
        results["14j"] = compute_3d_metrics(pred_mm, gt_mm, valid_mask, joint_subset=joint_subset)
    return results


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", default=None,
                        help=f"PedRecNet *_net.pth or MTL checkpoint (default: <data-dir>/{default_paths.PEDREC_NET_WEIGHTS}).")
    parser.add_argument("--data-dir", default=None, help="Data root (default: $PEDREC_DATA_DIR or 'data').")
    parser.add_argument("--split", default="test", choices=["test", "val", "train"])
    parser.add_argument("--subsample", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    data_root = default_paths.get_data_root(args.data_dir)
    weights = args.weights or default_paths.pedrec_net_weights(args.data_dir)
    pw3d_dir = os.path.join(data_root, "datasets", "3DPW")
    df_name = f"pw3d_{args.split}_pedrec.pkl"
    if not os.path.isfile(os.path.join(pw3d_dir, df_name)):
        raise SystemExit(
            f"3DPW dataframe missing: {os.path.join(pw3d_dir, df_name)}\n"
            "Download 3DPW (mise run download:datasets:3dpw --accept-license) and convert it (mise run data:convert:3dpw)."
        )
    device = get_device(use_gpu=not args.cpu)
    net = load_pedrec_net(weights, device)
    trans = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_cfg = get_h36m_val_dataset_cfg_default()
    val_cfg.subsample = args.subsample
    dataset = PedRecDataset(pw3d_dir, df_name, DatasetType.VALIDATE, val_cfg, net.cfg.model.input_size, trans)
    results = evaluate_3d_dataset(
        net, dataset, device, skeleton_3d_range=val_cfg.skeleton_3d_range,
        batch_size=args.batch_size, num_workers=args.num_workers, desc=f"3DPW {args.split}",
    )
    r14, rall = results["14j"], results["all"]
    print(f"\n3DPW ({args.split}, n={r14['samples']}, canonical without adapter):")
    print(f"  14 joints : MPJPE = {r14['mpjpe_mm']:.2f} mm | PA-MPJPE = {r14['pa_mpjpe_mm']:.2f} mm | "
          f"3D-PCK@150mm = {r14['pck3d_150']:.2f} %")
    print(f"  All joints: MPJPE = {rall['mpjpe_mm']:.2f} mm | PA-MPJPE = {rall['pa_mpjpe_mm']:.2f} mm | "
          f"3D-PCK@150mm = {rall['pck3d_150']:.2f} %")


if __name__ == "__main__":
    main()
