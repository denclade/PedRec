"""Tests for real-world 3D datasets: 3DPW, MuPoTS-3D, BEDLAM, COCO 3D pseudo-GT, outdoor eval and downloaders."""
import functools
import http.server
import json
import os
import pickle
import threading
import zipfile

import cv2
import numpy as np
import pytest
import scipy.io
import torch
from torchvision import transforms

from pedrec.configs.dataset_configs import get_coco_dataset_cfg_default, get_h36m_val_dataset_cfg_default
from pedrec.configs.pedrec_net_config import PedRecNetConfig
from pedrec.datasets.coco_dataset import CocoDataset
from pedrec.datasets.pedrec_dataset import PedRecDataset
from pedrec.evaluations.eval_3dpw import PW3D_EVAL_14, compute_3d_metrics, evaluate_3d_dataset, procrustes_align
from pedrec.models.constants.dataset_constants import DatasetType
from pedrec.models.constants.skeleton_pedrec import SKELETON_PEDREC_JOINT as J
from pedrec.networks.net_pedrec.pedrec_convention_adapter import get_convention_index
from pedrec.networks.net_pedrec.pedrec_net import PedRecNet
from pedrec.tools.datasets import check_datasets as cd
from pedrec.tools.datasets import cleanup_sim_c01, convert_3dpw, convert_bedlam, convert_mupots, download_datasets as dd
from pedrec.tools.datasets.generate_coco_pseudo3d import NlfTeacher, filter_pseudo_3d, generate as generate_coco_pseudo3d
from pedrec.training.experiments.experiment_path_helper import get_experiment_paths


def _standing_smpl24(num_frames: int = 4, z_m: float = 3.0) -> np.ndarray:
    """Synthetic upright SMPL-24 joints in camera/world coords (meters, y down, z forward)."""
    j = np.zeros((num_frames, 24, 3), dtype=np.float64)
    j[:, :, 2] = z_m
    j[:, 0] = [0.0, 0.0, z_m]       # pelvis
    j[:, 1] = [0.1, 0.0, z_m]       # left_hip
    j[:, 2] = [-0.1, 0.0, z_m]      # right_hip
    j[:, 4] = [0.1, 0.45, z_m]      # left_knee
    j[:, 5] = [-0.1, 0.45, z_m]     # right_knee
    j[:, 6] = [0.0, -0.25, z_m]     # spine
    j[:, 7] = [0.1, 0.85, z_m]      # left_ankle
    j[:, 8] = [-0.1, 0.85, z_m]     # right_ankle
    j[:, 10] = [0.1, 0.90, z_m + 0.1]
    j[:, 11] = [-0.1, 0.90, z_m + 0.1]
    j[:, 12] = [0.0, -0.55, z_m]    # neck
    j[:, 15] = [0.0, -0.70, z_m]    # head
    j[:, 16] = [0.18, -0.52, z_m]   # left_shoulder
    j[:, 17] = [-0.18, -0.52, z_m]  # right_shoulder
    j[:, 18] = [0.25, -0.25, z_m]   # left_elbow
    j[:, 19] = [-0.25, -0.25, z_m]  # right_elbow
    j[:, 20] = [0.28, 0.0, z_m]     # left_wrist
    j[:, 21] = [-0.28, 0.0, z_m]    # right_wrist
    j[:, 22] = [0.30, 0.08, z_m]
    j[:, 23] = [-0.30, 0.08, z_m]
    return j


def test_convert_3dpw_and_eval(tmp_path):
    root = tmp_path / "3DPW"
    seq_dir = root / "sequenceFiles" / "test"
    img_dir = root / "imageFiles" / "downtown_walk_00"
    seq_dir.mkdir(parents=True)
    img_dir.mkdir(parents=True)
    n = 4
    for i in range(n):
        assert cv2.imwrite(str(img_dir / f"image_{i:05d}.jpg"), np.full((480, 640, 3), 120, np.uint8))
    joints = _standing_smpl24(n)
    cam_poses = np.repeat(np.eye(4, dtype=np.float64)[None], n, axis=0)
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pkl_data = {
        "sequence": "downtown_walk_00",
        "jointPositions": [joints.reshape(n, 72)],
        "cam_poses": cam_poses,
        "cam_intrinsics": K,
        "campose_valid": [np.ones(n, dtype=bool)],
        # Real 3DPW stores 60 Hz IMU indices here while imageFiles/ is 30 Hz (image_00000..image_{n-1})
        "img_frame_ids": np.arange(n, dtype=np.int64) * 2,
    }
    with open(seq_dir / "downtown_walk_00.pkl", "wb") as f:
        pickle.dump(pkl_data, f)

    # Pre-seed a broken absolute symlink to verify convert_3dpw refreshes stale links cleanly
    stale_link = root / "images" / "downtown_walk_00" / "img_00001.jpg"
    stale_link.parent.mkdir(parents=True, exist_ok=True)
    os.symlink("/nonexistent/host/image_00000.jpg", stale_link)

    convert_3dpw.convert(str(root), str(root), splits=["test"])
    df_path = root / "pw3d_test_pedrec.pkl"
    assert df_path.is_file() and (root / "pw3d_test_seq.pkl").is_file()
    for i in range(n):
        link = root / "images" / "downtown_walk_00" / f"img_{i + 1:05d}.jpg"
        assert link.is_file()
        if link.is_symlink():
            target = os.readlink(link)
            assert not os.path.isabs(target), f"expected relative symlink, got {target}"
            assert target.endswith(f"image_{i:05d}.jpg")

    trans = transforms.Compose([transforms.ToTensor()])
    val_cfg = get_h36m_val_dataset_cfg_default()
    val_cfg.subsample = 1
    net = PedRecNet(PedRecNetConfig()).eval()
    net.init_weights()
    ds = PedRecDataset(str(root), "pw3d_test_pedrec.pkl", DatasetType.VALIDATE, val_cfg,
                       net.cfg.model.input_size, trans)
    assert len(ds) == n
    res = evaluate_3d_dataset(net, ds, torch.device("cpu"), batch_size=2, num_workers=0)
    assert res["14j"]["samples"] == n and np.isfinite(res["14j"]["mpjpe_mm"]) and np.isfinite(res["14j"]["pa_mpjpe_mm"])
    assert res["14j"]["mpjpe_mm"] > 0 and res["14j"]["pa_mpjpe_mm"] > 0
    assert 0.0 <= res["14j"]["pck3d_150"] <= 100.0


def test_procrustes_align_recovers_similarity_transform():
    rng = np.random.default_rng(42)
    gt = rng.normal(size=(14, 3)) * 500.0
    # Random proper rotation (det = +1) + scale + translation
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    pred = 1.35 * (gt @ q.T) + np.array([120.0, -80.0, 250.0])
    aligned = procrustes_align(pred, gt)
    assert np.allclose(aligned, gt, atol=1e-5)
    m = compute_3d_metrics(pred[None], gt[None], np.ones((1, 14), dtype=bool), joint_subset=None)
    assert m["pa_mpjpe_mm"] < 1e-4 and m["mpjpe_mm"] > 100.0


def test_convert_mupots(tmp_path):
    root = tmp_path / "MuPoTS-3D" / "MultiPersonTestSet" / "TS1"
    root.mkdir(parents=True)
    n = 3
    for i in range(n):
        assert cv2.imwrite(str(root / f"img_{i:06d}.jpg"), np.full((480, 640, 3), 90, np.uint8))
    # Build MATLAB-style (n, 1) object array of structs
    dtype = np.dtype([("isValidFrame", object), ("annot2", object), ("annot3", object)])
    annots = np.empty((n, 1), dtype=object)
    j3 = np.zeros((3, 17), dtype=np.float64)
    j3[2, :] = 3000.0
    j3[1, 0] = -800.0  # head_top
    j3[0, 5] = 180.0; j3[1, 5] = -500.0  # left_shoulder
    j3[0, 11] = 100.0; j3[1, 11] = 0.0   # left_hip
    j2 = j3[:2] / (j3[2:3] / 600.0) + np.array([[320.0], [240.0]])
    for i in range(n):
        entry = np.empty((1, 1), dtype=dtype)
        entry["isValidFrame"][0, 0] = np.array([[1]])
        entry["annot2"][0, 0] = j2
        entry["annot3"][0, 0] = j3
        annots[i, 0] = entry
    scipy.io.savemat(str(root / "annot.mat"), {"annotations": annots})

    total = convert_mupots.convert(str(tmp_path / "MuPoTS-3D"), str(tmp_path / "MuPoTS-3D"))
    assert total == n
    assert (tmp_path / "MuPoTS-3D" / "mupots_val_pedrec.pkl").is_file()
    link = tmp_path / "MuPoTS-3D" / "images" / "TS1" / "img_00001.jpg"
    assert link.is_file()
    if link.is_symlink():
        assert not os.path.isabs(os.readlink(link))


def test_convert_bedlam(tmp_path):
    root = tmp_path / "BEDLAM"
    (root / "movies" / "g1").mkdir(parents=True)
    (root / "data" / "g1").mkdir(parents=True)
    n = 12
    video_path = root / "movies" / "g1" / "seq_01.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 480))
    for _ in range(n):
        writer.write(np.full((480, 640, 3), 100, np.uint8))
    writer.release()
    joints = _standing_smpl24(n)
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    np.savez(root / "data" / "g1" / "seq_01.npz", joints_cam=joints, cam_int=K)

    counts = convert_bedlam.convert(str(root), str(root), frame_stride=5, max_image_size=320, val_every=2, workers=0)
    assert counts["train"] + counts["val"] == 3  # frames 0, 5, 10
    assert (root / "bedlam_train_pedrec.pkl").is_file() and (root / "bedlam_val_pedrec.pkl").is_file()


def test_convert_bedlam_grouped_smpl_format_and_portrait_rotation(tmp_path, monkeypatch):
    """Tests the official all_npz_12_smpl_training grouped npz + HF mp4 layout, including portrait closeup rotation."""
    root = tmp_path / "BEDLAM"
    group = "20221011_1_250_batch01hand_closeup_suburb_a"
    (root / group / "mp4").mkdir(parents=True)
    (root / "labels" / "all_npz_12_smpl_training").mkdir(parents=True)
    # Landscape 640x360 MP4 for a portrait closeup scene (cx < cy -> must rotate 90 deg CW to 360x640)
    video_path = root / group / "mp4" / "seq_000000.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 360))
    for _ in range(12):
        writer.write(np.full((360, 640, 3), 110, np.uint8))
    writer.release()

    # 2 people on frame 0 and 2 people on frame 5
    imgnames = np.array([
        "seq_000000/seq_000000_0000.png",
        "seq_000000/seq_000000_0000.png",
        "seq_000000/seq_000000_0005.png",
        "seq_000000/seq_000000_0005.png",
    ])
    K = np.broadcast_to(np.array([[500.0, 0.0, 180.0], [0.0, 500.0, 320.0], [0.0, 0.0, 1.0]]), (4, 3, 3)).copy()
    cam_ext = np.broadcast_to(np.eye(4), (4, 4, 4)).copy()
    cam_ext[:, :3, 3] = [0.0, 0.0, 3.0]
    np.savez(
        root / "labels" / "all_npz_12_smpl_training" / f"{group}_6fps.npz",
        imgname=imgnames,
        pose_cam=np.zeros((4, 72), dtype=np.float32),
        shape=np.zeros((4, 11), dtype=np.float32),
        trans_cam=np.zeros((4, 3), dtype=np.float32),
        cam_int=K,
        cam_ext=cam_ext,
        gender=np.array(["female"] * 4),
    )

    class _DummyBodyModels:
        def __init__(self, *a, **k):
            pass

        def _load(self, gender):
            return torch.nn.Identity()

    def _fake_smplh(model, v_ids, pose_cam, shape, trans_cam, cam_ext_t, device, chunk=512):
        n = len(pose_cam)
        j24 = _standing_smpl24(n, z_m=3.0)
        out = np.zeros((n, 32, 3), dtype=np.float32)
        out[:, :22] = j24[:, :22]
        out[:, 22:] = j24[:, 15:16]  # face/toe/hand/head_top placeholders
        return out

    monkeypatch.setattr(convert_bedlam, "BodyModels", _DummyBodyModels)
    monkeypatch.setattr(convert_bedlam, "_smplh_joints_cam", _fake_smplh)

    counts = convert_bedlam.convert(str(root), str(root), frame_stride=1, max_image_size=None, val_every=100,
                                    workers=1, device="cpu")
    assert counts["train"] + counts["val"] == 4  # both people on both frames
    extracted = root / "images" / f"{group}_seq_000000" / "img_00001.jpg"
    assert extracted.is_file()
    img = cv2.imread(str(extracted))
    assert img.shape[:2] == (640, 360)  # rotated 90 deg CW to portrait!


def test_coco_pseudo3d_filter_and_dataset_loading(tmp_path):
    # 1. Unit test filter_pseudo_3d
    n_j = 26
    pred_2d = np.full((n_j, 2), 100.0, dtype=np.float32)
    gt_2d = pred_2d.copy()
    gt_vis = np.zeros(n_j, dtype=bool)
    gt_vis[:17] = True
    pred_supported = np.ones(n_j, dtype=bool)
    pred_3d_cam = np.zeros((n_j, 3), dtype=np.float32)
    pred_3d_cam[:, 2] = 3000.0
    pred_3d_cam[J.left_hip.value] = [100.0, 0.0, 3000.0]
    pred_3d_cam[J.right_hip.value] = [-100.0, 0.0, 3000.0]
    pred_3d_cam[J.left_shoulder.value] = [180.0, -550.0, 3000.0]  # OpenCV y-down -> PedRec y-up = +550

    out = filter_pseudo_3d(pred_2d, pred_3d_cam, gt_2d, gt_vis, bb_size=200.0, pred_supported=pred_supported)
    assert out is not None
    assert np.allclose(out[J.hip_center.value, :3], 0.0)
    assert out[J.left_shoulder.value, 1] == pytest.approx(550.0)  # y flipped to y-up
    assert out[J.left_shoulder.value, 4] == 1.0 and out[J.left_shoulder.value, 5] == 1.0

    # Large 2D reprojection mismatch rejects the sample
    bad_2d = pred_2d + 100.0
    assert filter_pseudo_3d(bad_2d, pred_3d_cam, gt_2d, gt_vis, bb_size=200.0, pred_supported=pred_supported) is None

    # 2. End-to-end COCO generator + CocoDataset loading
    coco_dir = tmp_path / "COCO"
    (coco_dir / "annotations").mkdir(parents=True)
    (coco_dir / "train2017").mkdir(parents=True)
    assert cv2.imwrite(str(coco_dir / "train2017" / "000000000001.jpg"), np.full((320, 240, 3), 128, np.uint8))
    kps = []
    for j in range(17):
        kps.extend([120.0 + (j % 3) * 10.0, 80.0 + j * 8.0, 2])
    coco_json = {
        "images": [{"id": 1, "file_name": "000000000001.jpg", "width": 240, "height": 320}],
        "categories": [{"id": 1, "name": "person"}],
        "annotations": [{"id": 101, "image_id": 1, "category_id": 1, "bbox": [60, 40, 120, 220],
                         "area": 26400, "iscrowd": 0, "num_keypoints": 17, "keypoints": kps}],
    }
    (coco_dir / "annotations" / "person_keypoints_train2017.json").write_text(json.dumps(coco_json))
    (coco_dir / "annotations" / "train_hoe.json").write_text(json.dumps({}))

    def fake_teacher(img_rgb, bboxes):
        p2 = np.zeros((len(bboxes), 26, 2), dtype=np.float32)
        for j in range(17):
            p2[0, j] = [kps[j * 3], kps[j * 3 + 1]]
        return p2, pred_3d_cam[None], np.ones(26, dtype=bool), np.ones((1, 26), dtype=np.float32)

    out_pkl = coco_dir / "coco_train_pseudo3d.pkl"
    meta = generate_coco_pseudo3d(str(coco_dir), fake_teacher, str(out_pkl))
    assert meta["kept_annotations"] == 1 and out_pkl.is_file()

    cfg = get_coco_dataset_cfg_default()
    cfg.rotation_factor = 0
    cfg.half_body_prob = 0.0
    cfg.flip = False
    ds = CocoDataset(str(coco_dir), DatasetType.TRAIN, cfg, PedRecNetConfig().model.input_size, None)
    _, labels = ds[0]
    assert labels["convention"] == get_convention_index("coco_pseudo3d")
    assert labels["skeleton_3d"][:, 4].sum() >= 10


def test_nlf_teacher_registers_torchvision_and_converts_mm_uncertainties():
    # torchvision::nms must be registered upon importing generate_coco_pseudo3d (needed by NLF TorchScript)
    assert hasattr(torch.ops, "torchvision") and hasattr(torch.ops.torchvision, "nms")
    conf = NlfTeacher._uncertainties_mm_to_conf(np.array([30.0, 150.0, 350.0], dtype=np.float32))
    assert conf[0] == pytest.approx(0.9) and conf[1] == pytest.approx(0.5) and conf[2] == pytest.approx(0.0)


def test_download_license_gates_and_3dpw_fetch(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        dd.get_3dpw(str(tmp_path), accept_license=False, keep_archives=False)
    with pytest.raises(SystemExit):
        dd.get_mupots(str(tmp_path), accept_license=False, keep_archives=False)
    with pytest.raises(SystemExit):
        dd.get_bedlam(str(tmp_path), accept_license=False)
    assert dd.BEDLAM_DEFAULT_PATTERNS == ["*/mp4/*_mp4.tar", "*/ground_truth/*_gt.tar.gz"]

    # Test 3DPW and MuPoTS-3D downloads from local HTTP server
    www = tmp_path / "www"
    www.mkdir()
    with zipfile.ZipFile(www / "sequenceFiles.zip", "w") as z:
        z.writestr("sequenceFiles/test/s.pkl", b"seq")
    with zipfile.ZipFile(www / "imageFiles.zip", "w") as z:
        z.writestr("imageFiles/s/image_00000.jpg", b"img")
    with zipfile.ZipFile(www / "MultiPersonTestSet.zip", "w") as z:
        z.writestr("MultiPersonTestSet/TS1/annot.mat", b"mat")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(www))
    handler.log_message = lambda *a, **k: None
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("NO_PROXY", "127.0.0.1")
        base_url = f"http://127.0.0.1:{httpd.server_address[1]}"
        monkeypatch.setattr(dd, "PW3D_BASE_URL", base_url)
        monkeypatch.setattr(dd, "MUPOTS_URLS", [f"{base_url}/MultiPersonTestSet.zip"])
        dd.get_3dpw(str(tmp_path / "datasets"), accept_license=True, keep_archives=False)
        dd.get_mupots(str(tmp_path / "datasets"), accept_license=True, keep_archives=False)
    finally:
        httpd.shutdown()
    assert (tmp_path / "datasets" / "3DPW" / "sequenceFiles" / "test" / "s.pkl").is_file()
    assert (tmp_path / "datasets" / "3DPW" / "imageFiles" / "s" / "image_00000.jpg").is_file()
    assert (tmp_path / "datasets" / "MuPoTS-3D" / "TS1" / "annot.mat").is_file()


def test_cleanup_sim_c01_dry_run_and_apply_protects_val(tmp_path):
    import pandas as pd
    c01 = tmp_path / "Conti01"
    for run in ("Conti01_01", "Conti01_10"):
        for cam in ("Left10", "Left15", "Right20", "Right_Driving"):
            d = c01 / run / cam
            d.mkdir(parents=True)
            (d / "view_cam-frame_00001.jpg").write_bytes(b"jpgdata")
        ann = c01 / run / "annotations"
        ann.mkdir(parents=True)
        (ann / "actions.csv").write_bytes(b"csvdata")
    (c01 / "rt_conti_01_train.pkl").write_bytes(b"legacy")
    (c01 / "C01F_train_pred_df_experiment_pedrec_v2_p2d3d_c_o_0_allframes.pkl").write_bytes(b"stale")
    (c01 / "C01F_train_pred_df_experiment_pedrec_p2d3d_c_o_h36m_sim_mebow_0_allframes.pkl").write_bytes(b"v1")

    train_df = pd.DataFrame({
        "scene_id": [0, 0, 1, 1, 2, 2, 3, 3],
        "scene_start": [0, 0, 2, 2, 4, 4, 6, 6],
        "scene_end": [1, 1, 3, 3, 5, 5, 7, 7],
        "img_dir": pd.Categorical([
            "Conti01_01/Left10", "Conti01_01/Left10",
            "Conti01_01/Left15", "Conti01_01/Left15",
            "Conti01_01/Right20", "Conti01_01/Right20",
            "Conti01_01/Right_Driving", "Conti01_01/Right_Driving",
        ]),
    })
    val_df = pd.DataFrame({
        "scene_id": [0, 0, 1, 1],
        "scene_start": [0, 0, 2, 2],
        "scene_end": [1, 1, 3, 3],
        "img_dir": pd.Categorical([
            "Conti01_10/Left10", "Conti01_10/Left10",
            "Conti01_10/Left15", "Conti01_10/Left15",
        ]),
    })
    train_df.to_pickle(c01 / "rt_conti_01_train_FIN.pkl")
    val_df.to_pickle(c01 / "rt_conti_01_val_FIN.pkl")

    # Dry-run leaves everything untouched
    plan = cleanup_sim_c01.build_plan(str(c01))
    assert plan.rows_before == 8 and plan.rows_after == 4
    cleanup_sim_c01.execute_plan(plan, apply=False)
    assert (c01 / "Conti01_01" / "Left10").is_dir() and (c01 / "rt_conti_01_train.pkl").is_file()

    # Apply prunes dropped train cameras, annotations, and legacy/stale files, while keeping val untouched
    cleanup_sim_c01.execute_plan(plan, apply=True, backup_df=True)
    assert not (c01 / "Conti01_01" / "Left10").exists()
    assert not (c01 / "Conti01_01" / "Right20").exists()
    assert (c01 / "Conti01_01" / "Left15").is_dir()
    assert (c01 / "Conti01_01" / "Right_Driving").is_dir()
    # Val camera Left10 must survive because val_FIN references it!
    assert (c01 / "Conti01_10" / "Left10").is_dir()
    assert (c01 / "Conti01_10" / "Left15").is_dir()
    assert not (c01 / "Conti01_01" / "annotations").exists()
    assert not (c01 / "Conti01_10" / "annotations").exists()
    assert not (c01 / "rt_conti_01_train.pkl").exists()
    assert not (c01 / "C01F_train_pred_df_experiment_pedrec_v2_p2d3d_c_o_0_allframes.pkl").exists()
    assert (c01 / "rt_conti_01_train_FIN.pkl.bak").is_file()

    pruned = pd.read_pickle(c01 / "rt_conti_01_train_FIN.pkl")
    assert len(pruned) == 4
    assert list(pruned["scene_start"]) == [0, 0, 2, 2]
    assert list(pruned["scene_end"]) == [1, 1, 3, 3]
    assert set(pruned["img_dir"].astype(str).unique()) == {"Conti01_01/Left15", "Conti01_01/Right_Driving"}


def test_check_datasets_reports_new_realworld_sets(tmp_path):
    paths = get_experiment_paths(str(tmp_path))
    datasets = tmp_path / "datasets"
    (datasets / "3DPW" / "sequenceFiles" / "test").mkdir(parents=True)
    (datasets / "3DPW" / "sequenceFiles" / "test" / "a.pkl").write_bytes(b"x")
    (datasets / "MuPoTS-3D" / "MultiPersonTestSet" / "TS1").mkdir(parents=True)
    (datasets / "MuPoTS-3D" / "MultiPersonTestSet" / "TS1" / "annot.mat").write_bytes(b"x")
    (datasets / "BEDLAM" / "data").mkdir(parents=True)
    (datasets / "BEDLAM" / "data" / "s.npz").write_bytes(b"x")
    eval_items = {i.name: i for i in cd.check_evaluation(paths).items}
    assert eval_items["3DPW outdoor 3D (test)"].status == cd.PARTIAL
    assert eval_items["3DPW outdoor 3D (test)"].fix == "mise run data:convert:3dpw"
    assert eval_items["MuPoTS-3D outdoor 3D"].status == cd.PARTIAL
    assert eval_items["MuPoTS-3D outdoor 3D"].fix == "mise run data:convert:mupots"
    extra_group, _ = cd.check_extra_3d(str(datasets), str(tmp_path), cd.ImageSampler(os.devnull, samples=10))
    extra_items = {i.name: i for i in extra_group.items}
    assert extra_items["BEDLAM"].status == cd.PARTIAL
    assert extra_items["BEDLAM"].fix == "mise run data:convert:bedlam"
