"""
BEDLAM v1 (Black et al., CVPR 2023; https://huggingface.co/datasets/Intelligent-Systems/BEDLAM) -> PedRec dataframes.

Supports the official ``all_npz_12_smpl_training`` grouped ``.npz`` labels (placed under ``datasets/BEDLAM/labels/``)
paired with either:
  * the Hugging Face MP4 movies (``<root>/<group>/mp4/seq_XXXXXX.mp4``, ~21.7 GB total, downloaded via
    ``mise run download:datasets:bedlam --accept-license``), or
  * extracted 6fps/30fps PNG folders (``<root>/<group>/png/seq_XXXXXX/seq_XXXXXX_0000.png``).

Uses the neutral SMPL+H body model already installed for AMASS (``models/body_models/smplh/neutral/model.npz``) to
compute all 26 PedRec joints (0.00 px verified reprojection error against BEDLAM ``gtkps``), and automatically rotates
landscape MP4 frames 90° clockwise for portrait ``closeup`` scenes (``cx < cy``).

Also supports per-sequence ``.npz`` files with precomputed ``joints_cam`` / ``joints3d``.

Writes ``bedlam_{train,val}_pedrec.pkl`` and ``bedlam_{train,val}_seq.pkl``. Once converted, ``train:pedrec`` and
``train:lifter`` pick BEDLAM up automatically.

    mise run data:convert:bedlam   # --root data/datasets/BEDLAM --sample-step 2
"""
import sys

sys.path.append(".")

import argparse
import glob
import os
import re
import shutil
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from tqdm import tqdm

from pedrec.configs.default_paths import get_data_root
from pedrec.tools.datasets.convert_amass import BodyModels, HEAD_TOP_VERTEX, MAPPING as SMPLH_MAPPING, VERTICES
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

SMPLX_BODY_MAPPING = {
    J.hip_center: 0, J.left_hip: 1, J.right_hip: 2, J.left_knee: 4, J.right_knee: 5, J.spine_center: 6,
    J.left_ankle: 7, J.right_ankle: 8, J.left_foot_end: 10, J.right_foot_end: 11, J.neck: 12, J.head_lower: 15,
    J.left_shoulder: 16, J.right_shoulder: 17, J.left_elbow: 18, J.right_elbow: 19, J.left_wrist: 20, J.right_wrist: 21,
}
SMPLX_FULL_MAPPING = {**SMPLX_BODY_MAPPING, J.left_eye: 23, J.right_eye: 24}

_GROUP_SUFFIX_RE = re.compile(r"_(6fps|30fps)$")
_FRAME_NUM_RE = re.compile(r"_(\d+)\.[^.]+$")


def _group_name_from_npz(npz_path: str) -> str:
    stem = os.path.splitext(os.path.basename(npz_path))[0]
    return _GROUP_SUFFIX_RE.sub("", stem)


def _group_fps_from_npz(npz_path: str) -> float:
    stem = os.path.splitext(os.path.basename(npz_path))[0]
    return 30.0 if stem.endswith("_30fps") else 6.0


def _parse_imgname(imgname: str) -> Tuple[str, int]:
    """Parses ``seq_000000/seq_000000_0005.png`` -> ``('seq_000000', 5)``."""
    norm = str(imgname).replace("\\", "/")
    parts = norm.split("/")
    seq_name = parts[0] if len(parts) > 1 else os.path.splitext(norm)[0]
    m = _FRAME_NUM_RE.search(parts[-1])
    frame_idx = int(m.group(1)) if m else 0
    return seq_name, frame_idx


def _find_group_videos(root: str, group: str) -> Dict[str, str]:
    """Maps ``seq_XXXXXX`` -> mp4 path for a BEDLAM scene group."""
    videos: Dict[str, str] = {}
    for base in (os.path.join(root, group, "mp4"), os.path.join(root, group)):
        if not os.path.isdir(base):
            continue
        for path in glob.glob(os.path.join(base, "**", "*.mp4"), recursive=True):
            videos[os.path.splitext(os.path.basename(path))[0]] = path
    return videos


def _find_group_png(root: str, group: str, imgname: str) -> Optional[str]:
    norm = str(imgname).replace("\\", "/")
    for candidate in (
        os.path.join(root, group, "png", norm),
        os.path.join(root, group, norm),
    ):
        if os.path.isfile(candidate):
            return candidate
    return None


def _extract_video_frames(video_path: str, out_dir: str, frame_indices: List[int],
                          rotate_cw: bool, max_image_size: Optional[int], quality: int = 92) -> Tuple[int, int, float, set]:
    """Extracts the requested frame indices from ``video_path`` as ``img_<idx+1:05d>.jpg``."""
    os.makedirs(out_dir, exist_ok=True)
    needed = sorted(set(int(i) for i in frame_indices))
    cap = cv2.VideoCapture(video_path)
    raw_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    raw_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    do_rotate = rotate_cw and raw_w > raw_h
    w, h = (raw_h, raw_w) if do_rotate else (raw_w, raw_h)
    scale = image_scale(w, h, max_image_size)
    out_w, out_h = int(round(w * scale)), int(round(h * scale))

    written = set()
    to_decode = []
    for idx in needed:
        dst = os.path.join(out_dir, f"img_{idx + 1:05d}.jpg")
        if os.path.isfile(dst):
            written.add(idx)
        else:
            to_decode.append(idx)

    if to_decode:
        target_set = set(to_decode)
        max_f = to_decode[-1]
        cur = 0
        while cur <= max_f:
            ok, frame = cap.read()
            if not ok:
                break
            if cur in target_set:
                if do_rotate:
                    frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
                if scale < 1.0:
                    frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
                dst = os.path.join(out_dir, f"img_{cur + 1:05d}.jpg")
                cv2.imwrite(dst, frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
                written.add(cur)
            cur += 1
    cap.release()
    return out_w, out_h, scale, written


def _smplh_joints_cam(model, vertex_ids_list: List[int], pose_cam: np.ndarray, shape: np.ndarray,
                      trans_cam: np.ndarray, cam_ext_t: np.ndarray, device: str, chunk: int = 512) -> np.ndarray:
    """Computes N x 32 x 3 camera-space joints (meters, y-down OpenCV) using neutral SMPL+H."""
    n = len(pose_cam)
    num_betas = model.num_betas
    out = []
    zeros_hand = torch.zeros((chunk, 45), dtype=torch.float32, device=device)
    with torch.inference_mode():
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            m = end - start
            p = torch.as_tensor(pose_cam[start:end], dtype=torch.float32, device=device)
            b = torch.zeros((m, num_betas), dtype=torch.float32, device=device)
            sb = torch.as_tensor(shape[start:end], dtype=torch.float32, device=device)
            k = min(sb.shape[1], num_betas)
            b[:, :k] = sb[:, :k]
            t = torch.as_tensor(trans_cam[start:end], dtype=torch.float32, device=device)
            res = model(
                global_orient=p[:, :3],
                body_pose=p[:, 3:66],
                left_hand_pose=zeros_hand[:m],
                right_hand_pose=zeros_hand[:m],
                transl=t,
                betas=b,
                return_verts=True,
            )
            pts = torch.cat([res.joints[:, :22], res.vertices[:, vertex_ids_list]], dim=1).cpu().numpy()
            pts = pts + cam_ext_t[start:end, None, :]
            out.append(pts)
    return np.concatenate(out, axis=0) if out else np.zeros((0, 32, 3), dtype=np.float32)


def _convert_grouped_bedlam_npz(
    npz_path: str,
    root: str,
    output_dir: str,
    smplh_model,
    vertex_ids_list: List[int],
    writers: Dict[str, PedRecDfWriter],
    sample_step: int,
    max_image_size: Optional[int],
    val_every: int,
    workers: int,
    device: str,
) -> Dict[str, int]:
    """Converts one official BEDLAM ``all_npz_12_smpl_training`` grouped ``.npz`` file."""
    group = _group_name_from_npz(npz_path)
    fps = _group_fps_from_npz(npz_path)
    videos = _find_group_videos(root, group)
    data = np.load(npz_path, allow_pickle=True)
    imgnames = data["imgname"]
    if len(imgnames) == 0:
        return {"train": 0, "val": 0}

    # Check whether this group has either MP4 videos or extracted PNGs on disk
    sample_seq, _ = _parse_imgname(imgnames[0])
    has_pngs = _find_group_png(root, group, imgnames[0]) is not None
    if not videos and not has_pngs:
        return {"train": 0, "val": 0}

    # Group row indices by sequence name (preserving frame ordering)
    seq_rows: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    for row_idx, imgname in enumerate(imgnames):
        seq_name, frame_idx = _parse_imgname(imgname)
        if videos and seq_name not in videos:
            continue
        seq_rows[seq_name].append((frame_idx, row_idx))

    if not seq_rows:
        return {"train": 0, "val": 0}

    # Subsample by distinct frame indices within each sequence (keeps all people on selected frames!)
    selected_per_seq: Dict[str, List[Tuple[int, int]]] = {}
    selected_row_ids: List[int] = []
    for seq_name, pairs in sorted(seq_rows.items()):
        unique_frames = sorted(set(f for f, _ in pairs))
        kept_frames = set(unique_frames[::max(sample_step, 1)])
        kept_pairs = [(f, r) for f, r in pairs if f in kept_frames]
        if kept_pairs:
            selected_per_seq[seq_name] = kept_pairs
            selected_row_ids.extend(r for _, r in kept_pairs)

    if not selected_row_ids:
        return {"train": 0, "val": 0}

    row_arr = np.asarray(selected_row_ids, dtype=np.int64)
    row_to_pos = {int(r): i for i, r in enumerate(row_arr)}
    pose_cam = np.asarray(data["pose_cam"][row_arr], dtype=np.float32)
    shape = np.asarray(data["shape"][row_arr], dtype=np.float32)
    trans_cam = np.asarray(data["trans_cam"][row_arr], dtype=np.float32)
    cam_int = np.asarray(data["cam_int"][row_arr], dtype=np.float64)
    cam_ext_t = np.asarray(data["cam_ext"][row_arr, :3, 3], dtype=np.float64)

    joints_cam_all = _smplh_joints_cam(smplh_model, vertex_ids_list, pose_cam, shape, trans_cam, cam_ext_t, device)
    # Portrait closeup scenes have cx < cy (e.g. 360 x 640 -> 720 x 1280)
    rotate_cw = bool(cam_int[0, 0, 2] < cam_int[0, 1, 2])

    # Extract needed video frames in parallel across sequences of this group
    seq_meta: Dict[str, Tuple[int, int, float, set]] = {}

    def _prep_seq(item):
        seq_name, pairs = item
        rel_dir = f"{group}_{seq_name}"
        out_img_dir = os.path.join(output_dir, "images", rel_dir)
        frames = [f for f, _ in pairs]
        if videos:
            return seq_name, _extract_video_frames(videos[seq_name], out_img_dir, frames, rotate_cw, max_image_size)
        # Fallback: copy/link existing PNGs
        os.makedirs(out_img_dir, exist_ok=True)
        written = set()
        out_w, out_h, scale = 1280, 720, 1.0
        for f_idx, r_idx in pairs:
            src = _find_group_png(root, group, imgnames[r_idx])
            if src is None:
                continue
            dst = os.path.join(out_img_dir, f"img_{f_idx + 1:05d}.jpg")
            if not os.path.isfile(dst):
                img = cv2.imread(src)
                if img is None:
                    continue
                if rotate_cw and img.shape[1] > img.shape[0]:
                    img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
                scale = image_scale(img.shape[1], img.shape[0], max_image_size)
                out_w, out_h = int(round(img.shape[1] * scale)), int(round(img.shape[0] * scale))
                if scale < 1.0:
                    img = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_AREA)
                cv2.imwrite(dst, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            written.add(f_idx)
        return seq_name, (out_w, out_h, scale, written)

    items = list(selected_per_seq.items())
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for seq_name, meta in tqdm(pool.map(_prep_seq, items), total=len(items), desc=group, unit="seq",
                                       leave=False, dynamic_ncols=True):
                seq_meta[seq_name] = meta
    else:
        for item in tqdm(items, desc=group, unit="seq", leave=False, dynamic_ncols=True):
            seq_name, meta = _prep_seq(item)
            seq_meta[seq_name] = meta

    counts = {"train": 0, "val": 0}
    for seq_name, pairs in selected_per_seq.items():
        out_w, out_h, scale, written = seq_meta[seq_name]
        if not written:
            continue
        rel_dir = f"{group}_{seq_name}"
        split = "val" if zlib.crc32(rel_dir.encode()) % val_every == 0 else "train"
        valid_pairs = [(f, r) for f, r in pairs if f in written]
        if not valid_pairs:
            continue

        # Sort by (frame_idx, row_idx) and emit PedRec rows for this sequence
        valid_pairs.sort()
        pos = np.asarray([row_to_pos[r] for _, r in valid_pairs], dtype=np.int64)
        frame_ids = np.asarray([f for f, _ in valid_pairs], dtype=np.int64)
        jc = joints_cam_all[pos]  # M x 32 x 3 (meters)
        K = cam_int[pos]  # M x 3 x 3
        focal = np.stack([K[:, 0, 0], K[:, 1, 1]], axis=-1)[:, None, :]
        center = np.stack([K[:, 0, 2], K[:, 1, 2]], axis=-1)[:, None, :]
        j2d = (jc[..., :2] / np.clip(jc[..., 2:3], 1e-6, None) * focal + center) * scale

        p2d, supported = to_pedrec_joints(j2d, SMPLH_MAPPING)
        p3d, _ = to_pedrec_joints(jc, SMPLH_MAPPING)
        p3d = to_mm(p3d)
        inside = ((p2d[:, supported, 0] >= 0) & (p2d[:, supported, 0] < out_w) &
                  (p2d[:, supported, 1] >= 0) & (p2d[:, supported, 1] < out_h))
        valid = (inside.sum(axis=1) >= 6) & (jc[:, 0, 2] > 0.2) & np.isfinite(p3d).all(axis=(1, 2))
        keep = np.flatnonzero(valid)
        if len(keep) == 0:
            continue

        seq = Sequence(
            dataset="BEDLAM",
            name=rel_dir,
            subject_id=rel_dir,
            joints_2d=p2d[keep],
            joints_3d_cam=p3d[keep],
            supported=supported,
            img_width=out_w,
            img_height=out_h,
            fps=fps / max(sample_step, 1),
            valid=np.ones(len(keep), dtype=bool),
        )
        # Write exact original MP4 frame numbers as img_ids (img_<frame+1:05d>.jpg)
        writer = writers[split]
        df_chunk = writer._frames_df(seq, np.arange(len(keep)), os.path.join("images", rel_dir), frame_ids[keep] + 1)
        writer.chunks_images.append(df_chunk)
        writer.chunks_sequences.append(df_chunk)
        writer.scene_id += 1
        counts[split] += len(keep)

    return counts


def _index_videos_flat(root: str) -> Dict[str, str]:
    videos: Dict[str, str] = {}
    for path in glob.glob(os.path.join(root, "**", "*.mp4"), recursive=True):
        stem = os.path.splitext(os.path.basename(path))[0]
        parent = os.path.basename(os.path.dirname(path))
        videos[f"{parent}/{stem}"] = path
        videos.setdefault(stem, path)
    return videos


def _convert_per_sequence_npz(
    npz_files: List[str],
    root: str,
    output_dir: str,
    writers: Dict[str, PedRecDfWriter],
    frame_stride: int,
    max_image_size: Optional[int],
    val_every: int,
    workers: Optional[int],
) -> Dict[str, int]:
    """Fallback converter for per-sequence npz files with precomputed ``joints_cam`` / ``joints3d``."""
    videos = _index_videos_flat(root)
    counts = {"train": 0, "val": 0}
    with FrameExtractor(workers, total=len(npz_files), desc="BEDLAM (per-seq)") as extractor:
        for npz_path in npz_files:
            stem = os.path.splitext(os.path.basename(npz_path))[0]
            parent = os.path.basename(os.path.dirname(npz_path))
            video = videos.get(f"{parent}/{stem}") or videos.get(stem)
            if video is None:
                extractor.progress.update(1)
                continue
            data = np.load(npz_path, allow_pickle=True)
            key = "joints_cam" if "joints_cam" in data else ("joints3d" if "joints3d" in data else None)
            if key is None:
                extractor.progress.update(1)
                continue
            joints_all = np.asarray(data[key], dtype=np.float64)
            if joints_all.ndim == 3:
                joints_all = joints_all[None]
            K = np.asarray(data["cam_int"], dtype=np.float64) if "cam_int" in data else np.diag([1000.0, 1000.0, 1.0])
            if K.ndim == 3:
                K = K[0]
            focal = np.array([K[0, 0], K[1, 1]], dtype=np.float64)
            center = np.array([K[0, 2], K[1, 2]], dtype=np.float64)
            mapping = SMPLX_FULL_MAPPING if joints_all.shape[2] >= 25 else SMPLX_BODY_MAPPING

            cap = cv2.VideoCapture(video)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
            cap.release()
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
                sequences.append(Sequence("BEDLAM", rel_name, f"{rel_name}_p{p_idx}", p2d, p3d, supported,
                                          out_w, out_h, 30.0, valid=valid))

            selected = np.arange(0, len(sequences[0].joints_2d), max(frame_stride, 1))

            def add(frames, sequences=sequences, split=split):
                for seq in sequences:
                    writers[split].add(seq, frames)
                counts[split] += len(frames) * len(sequences) if frames is not None else 0

            extractor.submit(video, os.path.join(output_dir, "images", rel_name), selected, add, scale)
    return counts


def convert(root: str, output_dir: str, body_models: Optional[str] = None, frame_stride: int = 2,
            max_image_size: Optional[int] = 1024, val_every: int = 20, workers: Optional[int] = None,
            device: Optional[str] = None) -> Dict[str, int]:
    npz_files = sorted(glob.glob(os.path.join(root, "**", "*.npz"), recursive=True))
    grouped_npzs, per_seq_npzs = [], []
    for path in npz_files:
        try:
            with np.load(path, allow_pickle=True) as probe:
                files = set(probe.files)
        except Exception:
            continue
        if {"imgname", "pose_cam", "shape", "trans_cam", "cam_int", "cam_ext"}.issubset(files):
            grouped_npzs.append(path)
        elif "joints_cam" in files or "joints3d" in files:
            per_seq_npzs.append(path)

    writers = {"train": PedRecDfWriter(0), "val": PedRecDfWriter(1)}
    counts = {"train": 0, "val": 0}
    num_workers = workers if workers is not None else min(os.cpu_count() or 1, 8)

    if grouped_npzs:
        bm_dir = body_models or os.path.join(get_data_root(), "models", "body_models")
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        from smplx.vertex_ids import vertex_ids
        smplh_model = BodyModels(bm_dir, dev)._load("neutral").to(dev).eval()
        vertex_ids_list = [vertex_ids["smplh"][name] for name in VERTICES] + [HEAD_TOP_VERTEX]
        for path in tqdm(grouped_npzs, desc="BEDLAM groups", unit="group", dynamic_ncols=True):
            c = _convert_grouped_bedlam_npz(
                path, root, output_dir, smplh_model, vertex_ids_list, writers,
                sample_step=frame_stride, max_image_size=max_image_size, val_every=val_every,
                workers=num_workers, device=dev,
            )
            counts["train"] += c["train"]
            counts["val"] += c["val"]

    if per_seq_npzs:
        c = _convert_per_sequence_npz(per_seq_npzs, root, output_dir, writers, frame_stride,
                                      max_image_size, val_every, workers)
        counts["train"] += c["train"]
        counts["val"] += c["val"]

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
                        help="Directory containing BEDLAM scene groups (mp4/) and labels/all_npz_12_smpl_training/.")
    parser.add_argument("--output-dir", default=None, help="Default: --root")
    parser.add_argument("--body-models", default=os.path.join(get_data_root(), "models", "body_models"),
                        help="Directory with smplh/neutral/model.npz (from AMASS).")
    parser.add_argument("--frame-stride", type=int, default=2,
                        help="Keep every n-th annotated frame per sequence (default: 2 on 6fps = 3fps -> ~250k crops).")
    parser.add_argument("--max-image-size", type=int, default=1024, help="Downscale extracted images (0 = original).")
    parser.add_argument("--val-every", type=int, default=20, help="1 in N sequences assigned to val (default: 20).")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--device", default=None, help="SMPL+H device (default: cuda if available else cpu).")
    args = parser.parse_args(argv)
    convert(args.root, args.output_dir or args.root, args.body_models, args.frame_stride,
            args.max_image_size or None, args.val_every, args.workers, args.device)


if __name__ == "__main__":
    main()
