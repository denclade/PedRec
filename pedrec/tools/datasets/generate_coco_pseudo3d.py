"""
Generates 2D-GT-verified 3D pseudo ground truth on COCO 2017 train using a strong teacher model (default: NLF-L
TorchScript from https://github.com/isarandi/nlf/releases).

Why: COCO provides ~150k diverse real in-the-wild pedestrian/human crops with 2D keypoints and MEBOW orientations, but
no native 3D labels. Distilling 3D pose from NLF-L on COCO closes the studio -> real-world 3D domain gap without
downloading any new images.

Quality gate (critical): every predicted 3D joint is checked against the real COCO 2D keypoint ground truth via 2D
reprojection consistency (``err_px / max(bb_w, bb_h) <= --max-reproj-err``, default 0.08). Only joints passing the check
receive ``vis_3d = 1``; crops with fewer than ``--min-valid-joints`` consistent joints receive no 3D label and remain
normal 2D + orientation samples. During training, ``CocoDataset`` assigns convention ``coco_pseudo3d`` to labeled
samples so the convention adapter protects PedRec's canonical SIM skeleton from any teacher joint-definition bias.

    mise run data:coco:pseudo3d   # requires CUDA GPU + nlf_l_multi_0.3.2.torchscript
"""
import sys

sys.path.append(".")

import argparse
import json
import os
import pickle
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torchvision  # noqa: F401 - registers torchvision::nms and custom ops needed by NLF TorchScript
from tqdm import tqdm

from pedrec.configs.default_paths import get_data_root
from pedrec.models.constants.skeleton_pedrec import SKELETON_PEDREC_JOINT as J, SKELETON_PEDREC_JOINTS
from pedrec.tools.datasets.download_datasets import download

NUM_JOINTS = len(SKELETON_PEDREC_JOINTS)
NLF_DEFAULT_URL = "https://github.com/isarandi/nlf/releases/download/v0.3.2/nlf_l_multi_0.3.2.torchscript"
NLF_DEFAULT_FILENAME = "nlf_l_multi_0.3.2.torchscript"

# COCO-17 (indices 0..16) + derived pelvis/spine/neck indices in PedRec-26
COCO_INDICES = list(range(17))
# NLF SMPL-24 joint mapping -> PedRec-26 (used when teacher returns 24 SMPL joints)
NLF_SMPL24_TO_PEDREC = {
    J.hip_center.value: 0,
    J.left_hip.value: 1,
    J.right_hip.value: 2,
    J.left_knee.value: 4,
    J.right_knee.value: 5,
    J.spine_center.value: 6,
    J.left_ankle.value: 7,
    J.right_ankle.value: 8,
    J.left_foot_end.value: 10,
    J.right_foot_end.value: 11,
    J.neck.value: 12,
    J.head_lower.value: 15,
    J.left_shoulder.value: 16,
    J.right_shoulder.value: 17,
    J.left_elbow.value: 18,
    J.right_elbow.value: 19,
    J.left_wrist.value: 20,
    J.right_wrist.value: 21,
    J.left_hand_end.value: 22,
    J.right_hand_end.value: 23,
}


def filter_pseudo_3d(
    pred_2d: np.ndarray,
    pred_3d_cam_mm: np.ndarray,
    gt_2d: np.ndarray,
    gt_vis: np.ndarray,
    bb_size: float,
    pred_supported: np.ndarray,
    max_reproj_err: float = 0.08,
    min_valid_joints: int = 8,
    pred_conf: Optional[np.ndarray] = None,
    min_conf: float = 0.3,
) -> Optional[np.ndarray]:
    """
    Filters a teacher's 26-joint 3D prediction against COCO 2D GT keypoints and returns a hip-centered (26, 6) float32
    PedRec 3D skeleton array ``(x, y, z [mm, y-up], score, visible, supported)`` or ``None`` if too few joints agree.

    :param pred_2d: (26, 2) teacher 2D coordinates in image pixels
    :param pred_3d_cam_mm: (26, 3) teacher 3D coordinates in mm (OpenCV camera coordinates: x right, y down, z forward)
    :param gt_2d: (26, 2) COCO GT 2D keypoints in image pixels
    :param gt_vis: (26,) bool mask of visible COCO GT keypoints
    :param bb_size: max(bb_w, bb_h) in pixels
    :param pred_supported: (26,) bool mask of joints provided by the teacher
    """
    bb_size = max(float(bb_size), 1.0)
    if not (pred_supported[J.left_hip.value] and pred_supported[J.right_hip.value]):
        return None
    if not np.isfinite(pred_3d_cam_mm[pred_supported]).all():
        return None

    # Reprojection consistency check on all joints that have both COCO 2D GT and teacher prediction
    consistent = np.zeros(NUM_JOINTS, dtype=bool)
    checkable = gt_vis & pred_supported & np.isfinite(pred_2d).all(axis=-1)
    if checkable.any():
        reproj_err = np.linalg.norm(pred_2d[checkable] - gt_2d[checkable], axis=-1) / bb_size
        consistent[checkable] = reproj_err <= max_reproj_err
    if pred_conf is not None:
        consistent &= (pred_conf >= min_conf)

    # Require both hips to be consistent (or valid teacher confidence with enough overall consistent joints)
    if int(consistent.sum()) < min_valid_joints:
        return None

    # Allow derived torso / non-COCO teacher joints only when their anchoring COCO joints passed consistency
    valid_3d = consistent.copy()
    hips_ok = consistent[J.left_hip.value] and consistent[J.right_hip.value]
    shoulders_ok = consistent[J.left_shoulder.value] and consistent[J.right_shoulder.value]
    if hips_ok and pred_supported[J.hip_center.value]:
        valid_3d[J.hip_center.value] = True
    if shoulders_ok and pred_supported[J.neck.value]:
        valid_3d[J.neck.value] = True
    if hips_ok and shoulders_ok and pred_supported[J.spine_center.value]:
        valid_3d[J.spine_center.value] = True
    if shoulders_ok and pred_supported[J.head_lower.value]:
        valid_3d[J.head_lower.value] = True
    for ankle, foot in ((J.left_ankle.value, J.left_foot_end.value), (J.right_ankle.value, J.right_foot_end.value)):
        if consistent[ankle] and pred_supported[foot]:
            valid_3d[foot] = True
    for wrist, hand in ((J.left_wrist.value, J.left_hand_end.value), (J.right_wrist.value, J.right_hand_end.value)):
        if consistent[wrist] and pred_supported[hand]:
            valid_3d[hand] = True

    if not hips_ok:
        return None

    # Convert OpenCV (y down) -> PedRec (y up), center at hip midpoint, check plausible 3D range
    xyz = pred_3d_cam_mm.copy().astype(np.float32)
    xyz[:, 1] *= -1.0
    hip_mid = 0.5 * (xyz[J.left_hip.value] + xyz[J.right_hip.value])
    xyz -= hip_mid
    xyz[J.hip_center.value] = 0.0
    if np.abs(xyz[valid_3d]).max() > 1490.0:  # outside PedRec's +-1500 mm cube
        return None

    out = np.zeros((NUM_JOINTS, 6), dtype=np.float32)
    out[valid_3d, :3] = xyz[valid_3d]
    out[valid_3d, 3] = 1.0  # score
    out[valid_3d, 4] = 1.0  # visible
    out[valid_3d, 5] = 1.0  # supported
    return out


class NlfTeacher:
    """Wrapper around the NLF-L TorchScript release (``nlf_l_multi_0.3.2.torchscript``)."""

    def __init__(self, weights_path: str, device: torch.device):
        import torchvision  # noqa: F401 - ensure torchvision::nms op is registered before torch.jit.load
        self.device = device
        self.model = torch.jit.load(weights_path, map_location=device).eval()
        self._estimate_fn = (
            getattr(self.model, "estimate_parametric_batched", None)
            or getattr(self.model, "estimate_smpl_batched")
        )

    @staticmethod
    def _uncertainties_mm_to_conf(unc_mm: np.ndarray, max_unc_mm: float = 300.0) -> np.ndarray:
        """Converts NLF per-joint uncertainties (mm, or normalized [0, 1] if <= 1) into confidence in [0, 1]."""
        if unc_mm.size and float(np.nanmax(unc_mm)) <= 1.5:
            return np.clip(1.0 - unc_mm, 0.0, 1.0)
        return np.clip(1.0 - unc_mm / max_unc_mm, 0.0, 1.0)

    @torch.inference_mode()
    def __call__(self, image_rgb: np.ndarray, bboxes_xywh: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Runs NLF on one RGB image and M person boxes ``[x, y, w, h]`` and returns
        ``(pred_2d: M x 26 x 2, pred_3d_cam_mm: M x 26 x 3, supported: (26,), conf: M x 26)``.
        """
        m = len(bboxes_xywh)
        frame = torch.from_numpy(np.ascontiguousarray(image_rgb)).permute(2, 0, 1).unsqueeze(0).to(self.device)
        boxes = torch.as_tensor(bboxes_xywh, dtype=torch.float32, device=self.device)
        if boxes.shape[-1] == 4:
            boxes = torch.cat([boxes, torch.ones((m, 1), device=self.device)], dim=-1)
        with torch.device(self.device):
            pred = self._estimate_fn(frame, [boxes])
        j3d = pred["joints3d"][0].float().cpu().numpy()  # M x K x 3 (mm in NLF)
        j2d = pred["joints2d"][0].float().cpu().numpy() if "joints2d" in pred else None
        if j2d is None:
            # Project using default pinhole (NLF uses fov=55 deg when intrinsics are omitted)
            h, w = image_rgb.shape[:2]
            f = max(h, w) / (2.0 * np.tan(np.deg2rad(55.0 / 2.0)))
            j2d = j3d[..., :2] / np.clip(j3d[..., 2:3], 1e-3, None) * f + np.array([w / 2.0, h / 2.0])
        if np.nanmedian(np.linalg.norm(j3d[:, 16] - j3d[:, 1], axis=-1)) < 5.0:
            j3d = j3d * 1000.0  # meters -> mm
        pred_2d = np.zeros((m, NUM_JOINTS, 2), dtype=np.float32)
        pred_3d = np.zeros((m, NUM_JOINTS, 3), dtype=np.float32)
        supported = np.zeros(NUM_JOINTS, dtype=bool)
        for p_idx, s_idx in NLF_SMPL24_TO_PEDREC.items():
            if s_idx < j3d.shape[1]:
                pred_2d[:, p_idx] = j2d[:, s_idx]
                pred_3d[:, p_idx] = j3d[:, s_idx]
                supported[p_idx] = True
        conf = np.ones((m, NUM_JOINTS), dtype=np.float32)
        if "joint_uncertainties" in pred:
            unc_conf = self._uncertainties_mm_to_conf(pred["joint_uncertainties"][0].float().cpu().numpy())
            for p_idx, s_idx in NLF_SMPL24_TO_PEDREC.items():
                if s_idx < unc_conf.shape[1]:
                    conf[:, p_idx] = unc_conf[:, s_idx]
        return pred_2d, pred_3d, supported, conf


def generate(
    coco_dir: str,
    teacher: Callable,
    output_path: str,
    split: str = "train2017",
    max_reproj_err: float = 0.08,
    min_valid_joints: int = 8,
    max_images: Optional[int] = None,
) -> Dict[str, int]:
    from pycocotools.coco import COCO

    ann_file = os.path.join(coco_dir, "annotations", f"person_keypoints_{split}.json")
    img_dir = os.path.join(coco_dir, split)
    coco = COCO(ann_file)
    img_ids = sorted(coco.getImgIds(catIds=coco.getCatIds(catNms=["person"])))
    if max_images is not None:
        img_ids = img_ids[:max_images]

    pseudo_3d: Dict[int, np.ndarray] = {}
    total_anns = 0
    kept_anns = 0

    for img_id in tqdm(img_ids, desc=f"COCO pseudo-3D ({split})", unit="img", dynamic_ncols=True):
        img_info = coco.loadImgs(img_id)[0]
        ann_ids = coco.getAnnIds(imgIds=img_id, catIds=[1], iscrowd=False)
        anns = [a for a in coco.loadAnns(ann_ids) if a.get("num_keypoints", 0) >= 6 and a.get("area", 0) > 0]
        if not anns:
            continue
        img_path = os.path.join(img_dir, img_info["file_name"])
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        bboxes = np.asarray([a["bbox"] for a in anns], dtype=np.float32)  # M x 4 (x, y, w, h)
        pred_2d, pred_3d, supported, conf = teacher(img_rgb, bboxes)

        for idx, ann in enumerate(anns):
            total_anns += 1
            kps = np.asarray(ann["keypoints"], dtype=np.float32).reshape(17, 3)
            gt_2d = np.zeros((NUM_JOINTS, 2), dtype=np.float32)
            gt_vis = np.zeros(NUM_JOINTS, dtype=bool)
            for coco_j in range(17):
                if kps[coco_j, 2] > 0:
                    # COCO joints 0..16 match PedRec joints 0..16 (see CocoDataset.get_joint_data)
                    gt_2d[coco_j] = kps[coco_j, :2]
                    gt_vis[coco_j] = True
            bb_size = max(float(ann["bbox"][2]), float(ann["bbox"][3]))
            filtered = filter_pseudo_3d(
                pred_2d[idx], pred_3d[idx], gt_2d, gt_vis, bb_size, supported,
                max_reproj_err=max_reproj_err, min_valid_joints=min_valid_joints,
                pred_conf=conf[idx] if conf is not None else None,
            )
            if filtered is not None:
                pseudo_3d[int(ann["id"])] = filtered
                kept_anns += 1

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    tmp = output_path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(pseudo_3d, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, output_path)
    meta = {
        "split": split,
        "total_annotations": total_anns,
        "kept_annotations": kept_anns,
        "keep_ratio": round(kept_anns / max(total_anns, 1), 4),
        "max_reproj_err": max_reproj_err,
        "min_valid_joints": min_valid_joints,
    }
    with open(output_path + ".json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"COCO pseudo-3D: kept {kept_anns}/{total_anns} ({100 * meta['keep_ratio']:.1f}%) -> {output_path}")
    return meta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=None, help="Data root (default: $PEDREC_DATA_DIR or 'data').")
    parser.add_argument("--teacher-weights", default=None,
                        help=f"Path to NLF TorchScript model (default: <data-dir>/models/teachers/{NLF_DEFAULT_FILENAME}).")
    parser.add_argument("--download-teacher", action="store_true",
                        help="Download the NLF-L TorchScript teacher (~250 MB) from GitHub releases if missing.")
    parser.add_argument("--split", default="train2017", choices=["train2017", "val2017"])
    parser.add_argument("--output", default=None, help="Default: <coco-dir>/coco_train_pseudo3d.pkl")
    parser.add_argument("--max-reproj-err", type=float, default=0.08,
                        help="Max 2D reprojection error relative to bbox size (default: 0.08).")
    parser.add_argument("--min-valid-joints", type=int, default=8)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args(argv)

    data_root = get_data_root(args.data_dir)
    coco_dir = os.path.join(data_root, "datasets", "COCO")
    teacher_path = args.teacher_weights or os.path.join(data_root, "models", "teachers", NLF_DEFAULT_FILENAME)
    if not os.path.isfile(teacher_path):
        if args.download_teacher:
            download(NLF_DEFAULT_URL, teacher_path)
        else:
            raise SystemExit(
                f"Teacher weights not found: {teacher_path}\n"
                f"Pass --download-teacher to fetch {NLF_DEFAULT_FILENAME} from GitHub releases, or download it from\n"
                f"https://github.com/isarandi/nlf/releases and pass --teacher-weights <path>."
            )
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    teacher = NlfTeacher(teacher_path, device)
    default_name = "coco_train_pseudo3d.pkl" if args.split == "train2017" else "coco_val_pseudo3d.pkl"
    output_path = args.output or os.path.join(coco_dir, default_name)
    generate(coco_dir, teacher, output_path, split=args.split, max_reproj_err=args.max_reproj_err,
             min_valid_joints=args.min_valid_joints, max_images=args.max_images)


if __name__ == "__main__":
    main()
