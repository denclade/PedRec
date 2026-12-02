"""
MuPoTS-3D (Mehta et al., 3DV 2018; https://vcai.mpi-inf.mpg.de/projects/SingleShotMultiPerson/) -> PedRec evaluation
dataframe (20 outdoor / real multi-person test sequences with severe occlusions, ~5.6 GB).

Expected layout below ``--root`` (either directly or inside ``MultiPersonTestSet/``):
    TS1..TS20/annot.mat
    TS1..TS20/img_000000.jpg ...

Images are symlinked (with copy fallback) into ``images/TS<k>/img_00001.jpg`` to match the standard PedRec image
pattern without duplicating storage. Writes ``mupots_val_pedrec.pkl`` (evaluation only).

    mise run data:convert:mupots   # --root data/datasets/MuPoTS-3D
"""
import sys

sys.path.append(".")

import argparse
import os
import shutil

import cv2
import numpy as np
from tqdm import tqdm

from pedrec.configs.default_paths import get_data_root
from pedrec.tools.datasets.pedrec_df_writer import J, PedRecDfWriter, Sequence, to_mm, to_pedrec_joints

# Official MuPoTS-3D / MPI-INF-3DHP 17-joint order:
# 0 head_top, 1 neck, 2 right_shoulder, 3 right_elbow, 4 right_wrist, 5 left_shoulder, 6 left_elbow, 7 left_wrist,
# 8 right_hip, 9 right_knee, 10 right_ankle, 11 left_hip, 12 left_knee, 13 left_ankle, 14 pelvis, 15 spine, 16 head
MUPOTS17_MAPPING = {
    J.head_upper: 0,
    J.neck: 1,
    J.right_shoulder: 2,
    J.right_elbow: 3,
    J.right_wrist: 4,
    J.left_shoulder: 5,
    J.left_elbow: 6,
    J.left_wrist: 7,
    J.right_hip: 8,
    J.right_knee: 9,
    J.right_ankle: 10,
    J.left_hip: 11,
    J.left_knee: 12,
    J.left_ankle: 13,
    J.hip_center: 14,
    J.spine_center: 15,
    J.head_lower: 16,
}
FPS = 30.0


def _link_or_copy(src: str, dst: str):
    if os.path.exists(dst):
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        os.symlink(os.path.abspath(src), dst)
    except OSError:
        shutil.copy2(src, dst)


def _find_ts_root(root: str) -> str:
    nested = os.path.join(root, "MultiPersonTestSet")
    return nested if os.path.isdir(nested) else root


def _image_size(path: str):
    img = cv2.imread(path)
    if img is None:
        return 2048, 2048
    return int(img.shape[1]), int(img.shape[0])


def convert(root: str, output_dir: str, link_images: bool = True) -> int:
    import scipy.io
    ts_root = _find_ts_root(root)
    ts_dirs = sorted(
        (d for d in os.listdir(ts_root) if d.startswith("TS") and os.path.isfile(os.path.join(ts_root, d, "annot.mat"))),
        key=lambda d: int(d[2:]) if d[2:].isdigit() else 999,
    )
    writer = PedRecDfWriter(dataset_type=1)
    total_frames = 0
    for ts_name in tqdm(ts_dirs, desc="MuPoTS-3D", unit="seq", dynamic_ncols=True):
        seq_dir = os.path.join(ts_root, ts_name)
        mat = scipy.io.loadmat(os.path.join(seq_dir, "annot.mat"), squeeze_me=False)
        annots = mat["annotations"]  # (num_frames, num_persons) object array
        num_frames, num_persons = annots.shape
        first_img = os.path.join(seq_dir, "img_000000.jpg")
        img_w, img_h = _image_size(first_img) if os.path.isfile(first_img) else (2048, 2048)
        out_img_dir = os.path.join(output_dir, "images", ts_name)
        linked = set()

        for person_idx in range(num_persons):
            joints_2d = np.zeros((num_frames, 17, 2), dtype=np.float64)
            joints_3d = np.zeros((num_frames, 17, 3), dtype=np.float64)
            valid = np.zeros(num_frames, dtype=bool)
            for f_idx in range(num_frames):
                entry = annots[f_idx, person_idx]
                if entry.size == 0:
                    continue
                is_valid = int(np.asarray(entry["isValidFrame"][0, 0]).reshape(-1)[0])
                if not is_valid:
                    continue
                j2 = np.asarray(entry["annot2"][0, 0], dtype=np.float64).T  # 17 x 2
                j3 = np.asarray(entry["annot3"][0, 0], dtype=np.float64).T  # 17 x 3
                if j2.shape != (17, 2) or j3.shape != (17, 3):
                    continue
                joints_2d[f_idx] = j2
                joints_3d[f_idx] = j3
                valid[f_idx] = True

            p2d, supported = to_pedrec_joints(joints_2d, MUPOTS17_MAPPING)
            p3d, _ = to_pedrec_joints(joints_3d, MUPOTS17_MAPPING)
            if valid.any():
                p3d[valid] = to_mm(p3d[valid])

            image_frames = []
            for f_idx in np.flatnonzero(valid):
                src_img = os.path.join(seq_dir, f"img_{int(f_idx):06d}.jpg")
                if os.path.isfile(src_img):
                    if link_images and int(f_idx) not in linked:
                        _link_or_copy(src_img, os.path.join(out_img_dir, f"img_{int(f_idx) + 1:05d}.jpg"))
                        linked.add(int(f_idx))
                    image_frames.append(int(f_idx))

            seq = Sequence(
                dataset="MuPoTS-3D",
                name=ts_name,
                subject_id=f"{ts_name}_p{person_idx}",
                joints_2d=p2d,
                joints_3d_cam=p3d,
                supported=supported,
                img_width=img_w,
                img_height=img_h,
                fps=FPS,
                valid=valid,
            )
            writer.add(seq, image_frames=np.asarray(image_frames, dtype=int) if image_frames else None)
            total_frames += len(image_frames)

    out_path = os.path.join(output_dir, "mupots_val_pedrec.pkl")
    writer.save(out_path, None)
    print(f"MuPoTS-3D: {total_frames} frames written -> {out_path}")
    return total_frames


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=os.path.join(get_data_root(), "datasets", "MuPoTS-3D"),
                        help="Directory containing MultiPersonTestSet/TS1..TS20 or TS1..TS20 directly.")
    parser.add_argument("--output-dir", default=None, help="Default: --root")
    parser.add_argument("--no-link-images", action="store_true")
    args = parser.parse_args(argv)
    convert(args.root, args.output_dir or args.root, link_images=not args.no_link_images)


if __name__ == "__main__":
    main()
