"""
Outdoor multi-person 3D pose evaluation of a PedRecNet checkpoint on MuPoTS-3D (Mehta et al., 3DV 2018).

Reports canonical 3D-PCK@150mm (the official MuPoTS-3D metric), root-relative MPJPE and Procrustes-aligned PA-MPJPE.

    mise run eval:mupots --weights data/models/pedrec/experiment_pedrec_v2_p2d3d_c_o_0_net.pth
"""
import sys

sys.path.append(".")

import argparse
import os

from torchvision import transforms

from pedrec.configs import default_paths
from pedrec.configs.dataset_configs import get_h36m_val_dataset_cfg_default
from pedrec.datasets.pedrec_dataset import PedRecDataset
from pedrec.evaluations.eval_3dpw import PW3D_EVAL_14, evaluate_3d_dataset
from pedrec.models.constants.dataset_constants import DatasetType
from pedrec.networks.net_pedrec.pedrec_net_factory import load_pedrec_net
from pedrec.utils.torch_utils.torch_helper import get_device


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", default=None,
                        help=f"PedRecNet *_net.pth or MTL checkpoint (default: <data-dir>/{default_paths.PEDREC_NET_WEIGHTS}).")
    parser.add_argument("--data-dir", default=None, help="Data root (default: $PEDREC_DATA_DIR or 'data').")
    parser.add_argument("--subsample", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    data_root = default_paths.get_data_root(args.data_dir)
    weights = args.weights or default_paths.pedrec_net_weights(args.data_dir)
    mupots_dir = os.path.join(data_root, "datasets", "MuPoTS-3D")
    df_name = "mupots_val_pedrec.pkl"
    if not os.path.isfile(os.path.join(mupots_dir, df_name)):
        raise SystemExit(
            f"MuPoTS-3D dataframe missing: {os.path.join(mupots_dir, df_name)}\n"
            "Download MuPoTS-3D (mise run download:datasets:mupots --accept-license) and convert it "
            "(mise run data:convert:mupots)."
        )
    device = get_device(use_gpu=not args.cpu)
    net = load_pedrec_net(weights, device)
    trans = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_cfg = get_h36m_val_dataset_cfg_default()
    val_cfg.subsample = args.subsample
    dataset = PedRecDataset(mupots_dir, df_name, DatasetType.VALIDATE, val_cfg, net.cfg.model.input_size, trans)
    results = evaluate_3d_dataset(
        net, dataset, device, skeleton_3d_range=val_cfg.skeleton_3d_range,
        batch_size=args.batch_size, num_workers=args.num_workers, joint_subset=PW3D_EVAL_14, desc="MuPoTS-3D",
    )
    r14, rall = results["14j"], results["all"]
    print(f"\nMuPoTS-3D (n={rall['samples']}, canonical without adapter):")
    print(f"  All 17 joints: 3D-PCK@150mm = {rall['pck3d_150']:.2f} % | MPJPE = {rall['mpjpe_mm']:.2f} mm | "
          f"PA-MPJPE = {rall['pa_mpjpe_mm']:.2f} mm")
    print(f"  14 joints    : 3D-PCK@150mm = {r14['pck3d_150']:.2f} % | MPJPE = {r14['mpjpe_mm']:.2f} mm | "
          f"PA-MPJPE = {r14['pa_mpjpe_mm']:.2f} mm")


if __name__ == "__main__":
    main()
