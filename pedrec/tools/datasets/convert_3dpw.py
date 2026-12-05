"""
3DPW (3D Poses in the Wild; von Marcard et al., ECCV 2018; https://virtualhumans.mpi-inf.mpg.de/3dpw/) -> PedRec
dataframes (primary outdoor / in-the-wild 3D evaluation benchmark; ~8.8 GB download).

Uses the SMPL 24-joint world positions (``jointPositions``), camera extrinsics (``cam_poses``) and intrinsics
(``cam_intrinsics``) stored directly in the official ``sequenceFiles/{train,validation,test}/*.pkl`` files, so no
external SMPL body model files are required. Images in ``imageFiles/<seq>/image_XXXXX.jpg`` are symlinked (with copy
fallback) into ``images/<seq>/img_XXXXX.jpg`` to match the standard PedRec image pattern without duplicating storage.

Note: keep the ``test`` split strictly for evaluation (``mise run eval:3dpw``) and never mix it into training.

    mise run data:convert:3dpw   # --root data/datasets/3DPW
"""
import sys

sys.path.append(".")

import argparse
import glob
import os
import pickle
from typing import List, Optional

import cv2
import numpy as np
from tqdm import tqdm

from pedrec.configs.default_paths import get_data_root
from pedrec.tools.datasets.pedrec_df_writer import (
    J,
    PedRecDfWriter,
    Sequence,
    complete_derived_joints,
    link_or_copy,
    project,
    to_mm,
    to_pedrec_joints,
)

# SMPL 24-joint order stored in 3DPW ``jointPositions`` (N x 72 -> N x 24 x 3, meters in world coordinates)
SMPL24_MAPPING = {
    J.hip_center: 0,
    J.left_hip: 1,
    J.right_hip: 2,
    J.left_knee: 4,
    J.right_knee: 5,
    J.spine_center: 6,
    J.left_ankle: 7,
    J.right_ankle: 8,
    J.left_foot_end: 10,
    J.right_foot_end: 11,
    J.neck: 12,
    J.head_lower: 15,
    J.left_shoulder: 16,
    J.right_shoulder: 17,
    J.left_elbow: 18,
    J.right_elbow: 19,
    J.left_wrist: 20,
    J.right_wrist: 21,
    J.left_hand_end: 22,
    J.right_hand_end: 23,
}
FPS = 30.0
SPLIT_MAP = {"train": ("train", 0), "validation": ("val", 1), "test": ("test", 2)}


def _load_3dpw_pkl(path: str) -> dict:
    with open(path, "rb") as f:
        try:
            return pickle.load(f, encoding="latin1")
        except TypeError:
            f.seek(0)
            return pickle.load(f)


def _resolve_frame_image(seq_img_dir: str, f_idx: int, frame_id: int) -> Optional[str]:
    """
    Resolve the 3DPW JPEG for annotation frame ``f_idx``.

    Official 3DPW ``imageFiles/<seq>/image_00000.jpg .. image_{N-1}.jpg`` are indexed 0..N-1 at 30 Hz (matching
    ``f_idx``), whereas ``img_frame_ids`` stores the 60 Hz IMU indices (0, 2, 4, ...). Fall back to ``frame_id``
    only if no 0-based ``f_idx`` image exists.
    """
    direct = os.path.join(seq_img_dir, f"image_{f_idx:05d}.jpg")
    if os.path.isfile(direct):
        return direct
    by_id = os.path.join(seq_img_dir, f"image_{frame_id:05d}.jpg")
    return by_id if os.path.isfile(by_id) else None


def _image_size(path: str):
    img = cv2.imread(path)
    if img is None:
        return 1080, 1920
    return int(img.shape[1]), int(img.shape[0])


def convert_split(root: str, output_dir: str, raw_split: str, out_split: str, dataset_type: int,
                  image_step: int = 1, link_images: bool = True) -> int:
    seq_dir = os.path.join(root, "sequenceFiles", raw_split)
    if not os.path.isdir(seq_dir):
        return 0
    pkl_files = sorted(glob.glob(os.path.join(seq_dir, "*.pkl")))
    if not pkl_files:
        return 0
    writer = PedRecDfWriter(dataset_type)
    img_root = os.path.join(root, "imageFiles")
    count = 0
    for pkl_path in tqdm(pkl_files, desc=f"3DPW {out_split}", unit="seq", dynamic_ncols=True):
        data = _load_3dpw_pkl(pkl_path)
        seq_name = str(data.get("sequence", os.path.splitext(os.path.basename(pkl_path))[0]))
        cam_poses = np.asarray(data["cam_poses"], dtype=np.float64)  # N x 4 x 4 (world -> camera)
        K = np.asarray(data["cam_intrinsics"], dtype=np.float64)  # 3 x 3
        focal = np.array([K[0, 0], K[1, 1]], dtype=np.float64)
        center = np.array([K[0, 2], K[1, 2]], dtype=np.float64)
        frame_ids = np.asarray(data.get("img_frame_ids", np.arange(len(cam_poses))), dtype=int)
        seq_img_dir = os.path.join(img_root, seq_name)
        first_img = _resolve_frame_image(seq_img_dir, 0, int(frame_ids[0])) if len(frame_ids) else None
        img_w, img_h = _image_size(first_img) if first_img is not None else (1080, 1920)

        joint_positions = data["jointPositions"]
        campose_valid = data.get("campose_valid")
        rot = cam_poses[:, :3, :3]  # N x 3 x 3
        trans = cam_poses[:, :3, 3]  # N x 3

        out_img_dir = os.path.join(output_dir, "images", seq_name)
        linked_frames = set()
        for person_idx, raw_joints in enumerate(joint_positions):
            joints_world = np.asarray(raw_joints, dtype=np.float64).reshape(-1, 24, 3)
            n = min(len(joints_world), len(cam_poses))
            joints_world = joints_world[:n]
            joints_cam = np.einsum("nij,nkj->nki", rot[:n], joints_world) + trans[:n, None, :]
            joints_2d = project(joints_cam, focal, center)
            p2d, supported = to_pedrec_joints(joints_2d, SMPL24_MAPPING)
            p3d, _ = to_pedrec_joints(joints_cam, SMPL24_MAPPING)
            p3d = to_mm(p3d)
            p2d = complete_derived_joints(p2d, supported.copy())
            p3d = complete_derived_joints(p3d, supported)

            valid = np.ones(n, dtype=bool)
            if campose_valid is not None and person_idx < len(campose_valid):
                valid &= np.asarray(campose_valid[person_idx][:n], dtype=bool)
            # Filter frames where the person is behind the camera or mostly outside the frame
            inside = ((p2d[:, supported, 0] >= 0) & (p2d[:, supported, 0] < img_w) &
                      (p2d[:, supported, 1] >= 0) & (p2d[:, supported, 1] < img_h))
            valid &= (inside.sum(axis=1) >= 6) & (joints_cam[:, 0, 2] > 0.2)

            image_frames = []
            for f_idx in range(0, n, image_step):
                if not valid[f_idx]:
                    continue
                src_img = _resolve_frame_image(seq_img_dir, f_idx, int(frame_ids[f_idx]))
                if src_img is not None:
                    if link_images and f_idx not in linked_frames:
                        link_or_copy(src_img, os.path.join(out_img_dir, f"img_{f_idx + 1:05d}.jpg"))
                        linked_frames.add(f_idx)
                    image_frames.append(f_idx)

            seq = Sequence(
                dataset="3DPW",
                name=seq_name,
                subject_id=f"{seq_name}_p{person_idx}",
                joints_2d=p2d,
                joints_3d_cam=p3d,
                supported=supported,
                img_width=img_w,
                img_height=img_h,
                fps=FPS,
                frame_ids=frame_ids[:n],
                valid=valid,
            )
            writer.add(seq, image_frames=np.asarray(image_frames, dtype=int) if image_frames else None)
            count += len(image_frames)

    writer.save(
        os.path.join(output_dir, f"pw3d_{out_split}_pedrec.pkl"),
        os.path.join(output_dir, f"pw3d_{out_split}_seq.pkl"),
    )
    return count


def convert(root: str, output_dir: str, splits: Optional[List[str]] = None, image_step: int = 1,
            link_images: bool = True):
    selected = splits or list(SPLIT_MAP.keys())
    for raw_split in selected:
        out_split, dtype = SPLIT_MAP[raw_split]
        n = convert_split(root, output_dir, raw_split, out_split, dtype, image_step=image_step,
                          link_images=link_images)
        print(f"3DPW {out_split}: {n} frames written -> {output_dir}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=os.path.join(get_data_root(), "datasets", "3DPW"),
                        help="Directory with 3DPW sequenceFiles/ and imageFiles/.")
    parser.add_argument("--output-dir", default=None, help="Default: --root")
    parser.add_argument("--splits", nargs="*", default=["train", "validation", "test"],
                        choices=["train", "validation", "test"])
    parser.add_argument("--image-step", type=int, default=1, help="Keep every n-th frame (default: 1 = all frames).")
    parser.add_argument("--no-link-images", action="store_true", help="Do not create images/<seq>/img_*.jpg symlinks.")
    args = parser.parse_args(argv)
    convert(args.root, args.output_dir or args.root, args.splits, args.image_step, link_images=not args.no_link_images)


if __name__ == "__main__":
    main()
