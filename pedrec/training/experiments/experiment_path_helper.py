import os

from pedrec.configs.default_paths import get_data_root
from pedrec.models.experiments.experiment_paths import ExperimentPaths


CONTI01_DIR_ENV = "PEDREC_CONTI01_DIR"


def _resolve_conti01_dir(datasets: str, explicit_data_root: bool) -> str:
    """Use PEDREC_CONTI01_DIR when populated (e.g. read-only VM share at /mnt/conti01), else datasets/Conti01."""
    if not explicit_data_root:
        env_dir = os.environ.get(CONTI01_DIR_ENV)
        if env_dir and os.path.isdir(env_dir):
            with os.scandir(env_dir) as entries:
                if any(entries):
                    return env_dir
    return os.path.join(datasets, "Conti01")


def get_experiment_paths(data_root: str = None) -> ExperimentPaths:
    """
    Builds the default dataset / checkpoint layout below the data root (``PEDREC_DATA_DIR``, default ``data``).
    Override individual attributes on the returned object if your layout differs.
    """
    root = get_data_root(data_root)
    datasets = os.path.join(root, "datasets")
    models = os.path.join(root, "models")
    checkpoints = os.path.join(models, "pedrec", "single_results")
    conti01_dir = _resolve_conti01_dir(datasets, explicit_data_root=data_root is not None)

    return ExperimentPaths(
        output_dir=checkpoints,
        coco_dir=os.path.join(datasets, "COCO"),
        tud_dir=os.path.join(datasets, "cvpr10_multiview_pedestrians"),
        sim_train_dir=os.path.join(datasets, "ROMb"),
        sim_val_dir=os.path.join(datasets, "RT3DValidate"),
        h36m_train_dir=os.path.join(datasets, "Human3.6m", "train"),
        h36m_val_dir=os.path.join(datasets, "Human3.6m", "val"),
        sim_c01_dir=conti01_dir,
        sim_c01_filename="rt_conti_01_train_FIN.pkl",
        sim_c01_results_filename="C01F_train_pred_df_experiment_pedrec_v2_p2d3d_c_o_0_allframes.pkl",
        sim_c01_val_dir=conti01_dir,
        sim_c01_val_filename="rt_conti_01_val_FIN.pkl",
        sim_c01_val_results_filename="C01F_pred_df_experiment_pedrec_v2_p2d3d_c_o_0_allframes.pkl",
        sim_c01_lifted_results_filename="C01F_train_pred_df_experiment_pedrec_v2_p2d3d_c_o_0_allframes_lifted.pkl",
        sim_c01_val_lifted_results_filename="C01F_pred_df_experiment_pedrec_v2_p2d3d_c_o_0_allframes_lifted.pkl",

        ehpi3d_output_dir=os.path.join(models, "ehpi3d"),
        ehpi_videos_dir=os.path.join(root, "videos", "ehpi_videos"),
        datasets_dir=datasets,
    )

