"""
BEDLAM v1 MP4 (Black et al., CVPR 2023; https://huggingface.co/datasets/Intelligent-Systems/BEDLAM) -> PedRec
dataframes (photorealistic synthetic multi-person scenes with exact 3D SMPL-X ground truth, ~20 GB MP4 download).

Reads BEDLAM annotation ``*.npz`` files (pre-extracted ``joints3d`` / ``cam_int`` / ``cam_ext``, or SMPL-X ``poses`` +
``betas`` + ``trans`` evaluated via ``smplx``) and extracts every ``--frame-stride``-th frame from the matching MP4
movies into ``images/<seq>/img_XXXXX.jpg`` (downscaled to ``--max-image-size``, default 1024 px).

Writes ``bedlam_{train,val}_pedrec.pkl`` (images for PedRecNet) and ``bedlam_{train,val}_seq.pkl`` (30 fps sequences
for the temporal lifter). Once converted, ``train:pedrec`` and ``train:lifter`` pick BEDLAM up automatically.

    mise run data:convert:bedlam   # --root data/datasets/BEDLAM --frame-stride 10
"""
import sys

sys.path.append(".")

import argparse
import glob
import os
import zlib
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from pedrec.configs.default_paths import get_data_root
from pedrec.tools.datasets.pedrec_df_writer import (
    FrameExtractor,
    J,
    PedRecDfWriter,
    Sequence,
    complete_derived_joints,
    image_scale,
    project,
    to_mm,
    to_pedrec_joints,
)

# SMPL-X / SMPL body joints 0-21 plus optional toe/head vertices or OpenPose-style joints
SMPLX_BODY_MAPPING = {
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
}
# When SMPL-X full joints (>= 55) are present, indices 23/24 are eyes; with extra vertices we also map nose/ears/head_top
SMPLX_FULL_MAPPING = {
    **SMPLX_BODY_MAPPING,
    J.left_eye: 23,
    J.right_eye: 24,
}
FPS = 30.0


def _index_videos(root: str) -> Dict[str, str]:
    """Maps sequence stem (e.g. seq_000001) and parent/stem to mp4 path."""
    videos: Dict[str, str] = {}
    for path in glob.glob(os.path.join(root, "**", "*.mp4"), recursive=True):
        stem = os.path.splitext(os.path.basename(path))[0]
        parent = os.path.basename(os.path.dirname(path))
        videos[f"{parent}/{stem}"] = path
        videos.setdefault(stem, path)
    return videos


def _find_video(npz_path: str, videos: Dict[str, str]) -> Optional[str]:
    stem = os.path.splitext(os.path.basename(npz_path))[0]
    parent = os.path.basename(os.path.dirname(npz_path))
    for key in (f"{parent}/{stem}", stem, stem.replace("_gt", ""), stem.replace("_smplx", "")):
        if key in videos:
            return videos[key]
    return None


def _video_size(path: str) -> Tuple[int, int]:
    cap = cv2.VideoCapture(path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    cap.release()
    return w, h


def _extract_joints_and_camera(data, body_models_dir: Optional[str], device: str = "cpu"):
    """
    Extracts (joints_cam: P x N x K x 3 in meters, focal: (2,), center: (2,), mapping) from a BEDLAM npz archive.

    Supports both precomputed ``joints3d`` arrays (e.g. BEDLAM processed npz) and raw SMPL-X parameter archives
    (``poses`` / ``global_orient`` + ``body_pose`` + ``betas`` + ``trans``) evaluated via ``smplx``.
    """
    if "cam_int" in data:
        K = np.asarray(data["cam_int"], dtype=np.float64)
        if K.ndim == 3:
            K = K[0]
        focal = np.array([K[0, 0], K[1, 1]], dtype=np.float64)
        center = np.array([K[0, 2], K[1, 2]], dtype=np.float64)
    elif "focal" in data and "princpt" in data:
        focal = np.asarray(data["focal"], dtype=np.float64).reshape(-1)[:2]
        center = np.asarray(data["princpt"], dtype=np.float64).reshape(-1)[:2]
    else:
        focal = np.array([1000.0, 1000.0], dtype=np.float64)
        center = np.array([640.0, 360.0], dtype=np.float64)

    if "joints3d" in data or "joints_cam" in data:
        key = "joints_cam" if "joints_cam" in data else "joints3d"
        joints = np.asarray(data[key], dtype=np.float64)
        if joints.ndim == 3:
            joints = joints[None]  # 1 x N x K x 3
        if "cam_ext" in data and key == "joints3d":
            ext = np.asarray(data["cam_ext"], dtype=np.float64)
            if ext.ndim == 2:
                ext = ext[None]
            rot = ext[:, :3, :3]
            trans = ext[:, :3, 3]
            joints = np.einsum("nij,pnkj->pnki", rot[:joints.shape[1]], joints) + trans[None, :joints.shape[1], None, :]
        mapping = SMPLX_FULL_MAPPING if joints.shape[2] >= 25 else SMPLX_BODY_MAPPING
        return joints, focal, center, mapping

    if "poses" in data and body_models_dir is not None:
        from pedrec.tools.datasets.convert_amass import BodyModels, MAPPING as AMASS_MAPPING
        models = BodyModels(body_models_dir, device)
        joints_world = models.joints(data, step=1, max_frames=len(data["poses"]))
        if "cam_ext" in data:
            ext = np.asarray(data["cam_ext"], dtype=np.float64)
            if ext.ndim == 2:
                ext = np.broadcast_to(ext, (len(joints_world), 4, 4))
            joints_cam = np.einsum("nij,nkj->nki", ext[:len(joints_world), :3, :3], joints_world) + \
                ext[:len(joints_world), :3, 3][:, None, :]
        else:
            joints_cam = joints_world
        return joints_cam[None], focal, center, AMASS_MAPPING

    return None, focal, center, SMPLX_BODY_MAPPING


def convert(root: str, output_dir: str, body_models: Optional[str] = None, frame_stride: int = 10,
            max_image_size: Optional[int] = 1024, val_every: int = 20, workers: Optional[int] = None,
            device: str = "cpu") -> Dict[str, int]:
    npz_files = sorted(glob.glob(os.path.join(root, "**", "*.npz"), recursive=True))
    videos = _index_videos(root)
    writers = {"train": PedRecDfWriter(0), "val": PedRecDfWriter(1)}
    counts = {"train": 0, "val": 0}

    with FrameExtractor(workers, total=len(npz_files), desc="BEDLAM") as extractor:
        for npz_path in npz_files:
            video = _find_video(npz_path, videos)
            if video is None:
                extractor.progress.update(1)
                continue
            data = np.load(npz_path, allow_pickle=True)
            joints_all, focal, center, mapping = _extract_joints_and_camera(data, body_models, device=device)
            if joints_all is None or joints_all.shape[1] == 0:
                extractor.progress.update(1)
                continue

            width, height = _video_size(video)
            scale = image_scale(width, height, max_image_size)
            rel_name = os.path.splitext(os.path.relpath(npz_path, root))[0].replace(os.sep, "_")
            split = "val" if zlib.crc32(rel_name.encode()) % val_every == 0 else "train"

            sequences = []
            for p_idx, joints_cam in enumerate(joints_all):
                joints_2d = project(joints_cam, focal, center) * scale
                p2d, supported = to_pedrec_joints(joints_2d, mapping)
                p3d, _ = to_pedrec_joints(joints_cam, mapping)
                p3d = to_mm(p3d)
                p2d = complete_derived_joints(p2d, supported.copy())
                p3d = complete_derived_joints(p3d, supported)
                out_w, out_h = int(round(width * scale)), int(round(height * scale))
                inside = ((p2d[:, supported, 0] >= 0) & (p2d[:, supported, 0] < out_w) &
                          (p2d[:, supported, 1] >= 0) & (p2d[:, supported, 1] < out_h))
                valid = (inside.sum(axis=1) >= 6) & (joints_cam[:, 0, 2] > 0.2)
                sequences.append(Sequence(
                    dataset="BEDLAM",
                    name=rel_name,
                    subject_id=f"{rel_name}_p{p_idx}",
                    joints_2d=p2d,
                    joints_3d_cam=p3d,
                    supported=supported,
                    img_width=out_w,
                    img_height=out_h,
                    fps=FPS,
                    valid=valid,
                ))

            num_frames = len(sequences[0].joints_2d)
            selected_frames = np.arange(0, num_frames, max(frame_stride, 1))

            def add(frames, sequences=sequences, split=split):
                for seq in sequences:
                    writers[split].add(seq, frames)
                counts[split] += len(frames) * len(sequences) if frames is not None else 0

            extractor.submit(video, os.path.join(output_dir, "images", rel_name), selected_frames, add, scale)

    for split, writer in writers.items():
        writer.save(
            os.path.join(output_dir, f"bedlam_{split}_pedrec.pkl"),
            os.path.join(output_dir, f"bedlam_{split}_seq.pkl"),
        )
    print(f"BEDLAM converted -> {output_dir} (train={counts['train']}, val={counts['val']} person-frames)")
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=os.path.join(get_data_root(), "datasets", "BEDLAM"),
                        help="Directory containing BEDLAM movies/ and annotation *.npz files.")
    parser.add_argument("--output-dir", default=None, help="Default: --root")
    parser.add_argument("--body-models", default=os.path.join(get_data_root(), "models", "body_models"),
                        help="Optional SMPL-H/SMPL-X body model directory if npz files contain poses without joints3d.")
    parser.add_argument("--frame-stride", type=int, default=10, help="Extract every n-th video frame (default: 10).")
    parser.add_argument("--max-image-size", type=int, default=1024, help="Downscale extracted images (0 = original).")
    parser.add_argument("--val-every", type=int, default=20, help="1 in N sequences assigned to val (default: 20).")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    convert(args.root, args.output_dir or args.root, args.body_models, args.frame_stride,
            args.max_image_size or None, args.val_every, args.workers, args.device)


if __name__ == "__main__":
    main()
