"""
Checks the data root before training: which models and datasets are downloaded / converted / missing, whether the
images the training reads exist (sampled at exactly the dataframe rows the training uses) and what to do next.

    mise run data:check                 # or: python pedrec/tools/datasets/check_datasets.py [--samples 200]

Exit code 0 when everything needed by ``train:pedrec`` is present, 1 otherwise. Image samples of large dataframes
are cached in ``<datasets>/.check_cache.json`` (invalidated when the dataframe changes).
"""
import sys

sys.path.append('.')

import argparse
import glob
import json
import os
import shutil
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from pedrec.configs import default_paths
from pedrec.configs.default_paths import get_data_root
from pedrec.datasets.extra_3d_datasets import EXTRA_3D_DATASETS, mpi_inf_3dhp_test_set_dir
from pedrec.training.experiments.experiment_path_helper import get_experiment_paths

OK, PARTIAL, MISSING, OPTIONAL, INFO = "ok", "partial", "missing", "optional", "info"
SYMBOLS = {OK: "✔", PARTIAL: "◐", MISSING: "✖", OPTIONAL: "○", INFO: "·"}
COLORS = {OK: "32", PARTIAL: "33", MISSING: "31", OPTIONAL: "36", INFO: "37"}

SIM_PATTERN = "view_{cam_name}-frame_{id}.{type}"  # SIM-ROM / SIM-Circle / SIM-C01 (dataset_configs.py)
IMG_PATTERN = "img_{id}.{type}"  # Human3.6m and the converted datasets
H36M_STEPS = {"train": 10, "val": 64}  # rows the training / validation loads (systematic subsampling)
COCO_IMAGES = {"train": 118287, "val": 5000}
AMASS_ROM_SUBSETS = ("PosePrior", "MPI_Limits")  # range of motion subset; current AMASS downloads name it PosePrior


@dataclass
class Item:
    name: str
    status: str
    detail: str = ""
    fix: str = ""


@dataclass
class Group:
    title: str
    items: List[Item] = field(default_factory=list)

    def add(self, name: str, status: str, detail: str = "", fix: str = "") -> Item:
        item = Item(name, status, detail, fix)
        self.items.append(item)
        return item

    @property
    def complete(self) -> bool:
        return all(item.status in (OK, INFO, OPTIONAL) for item in self.items)


# ---------------------------------------------------------------------------------------------------------- helpers
def count_files(directory: str, suffixes: Tuple[str, ...] = (), limit: Optional[int] = None) -> int:
    if not os.path.isdir(directory):
        return 0
    count = 0
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.is_file() and (not suffixes or entry.name.lower().endswith(suffixes)):
                count += 1
                if limit and count >= limit:
                    break
    return count


def file_status(path: str) -> bool:
    return os.path.isfile(path)


class ImageSampler:
    """Image paths of n dataframe rows (evenly spread over the rows the training reads), cached per dataframe."""

    def __init__(self, cache_path: str, samples: int):
        self.cache_path, self.samples = cache_path, samples
        try:
            with open(cache_path) as f:
                self.cache = json.load(f)
        except (OSError, ValueError):
            self.cache = {}
        self.changed = False

    def _key(self, df_path: str, *parts) -> str:
        stat = os.stat(df_path)
        return "|".join([os.path.abspath(df_path), str(stat.st_size), str(stat.st_mtime_ns)] + [str(p) for p in parts])

    def _read(self, df_path: str):
        """Reads the dataframe (once per run), drops cache entries of older versions of it."""
        import pandas as pd
        if getattr(self, "_df_path", None) != df_path:
            print(f"  reading {df_path} ...", flush=True)
            self._df, self._df_path = pd.read_pickle(df_path), df_path
            current = self._key(df_path)
            self.cache = {k: v for k, v in self.cache.items()
                          if not k.startswith(os.path.abspath(df_path) + "|") or k.startswith(current + "|")}
            self.changed = True
        return self._df

    def img_dirs(self, df_path: str) -> List[str]:
        """All image directories of the dataframe (e.g. H36M: <subject>/Images/<video name>)."""
        key = self._key(df_path, "img_dirs")
        if key not in self.cache:
            self.cache[key] = sorted(self._read(df_path)["img_dir"].astype(str).unique().tolist())
            self.changed = True
        return self.cache[key]

    def paths(self, df_path: str, pattern: str, step: int = 1) -> List[str]:
        key = self._key(df_path, pattern, step, self.samples)
        if key not in self.cache:
            df = self._read(df_path)
            rows = np.arange(0, len(df), step)
            rows = rows[np.unique(np.linspace(0, len(rows) - 1, min(self.samples, len(rows))).astype(int))] \
                if len(rows) else rows
            sample = df.iloc[rows]
            paths = []
            for img_dir, img_id, img_type in zip(sample["img_dir"].astype(str), sample["img_id"], sample["img_type"]):
                cam_name = os.path.basename(os.path.normpath(img_dir))
                paths.append(os.path.join(img_dir, pattern.format(id=str(int(img_id)).zfill(5), type=img_type,
                                                                  cam_name=cam_name)))
            self.cache[key] = paths
            self.changed = True
        return self.cache[key]

    def check(self, root: str, df_path: str, pattern: str, step: int = 1) -> Tuple[int, int, Optional[str]]:
        """(present, checked, first missing path)"""
        paths = self.paths(df_path, pattern, step)
        missing = [p for p in paths if not os.path.isfile(os.path.join(root, p))]
        return len(paths) - len(missing), len(paths), missing[0] if missing else None

    def save(self):
        if self.changed:
            try:
                with open(self.cache_path, "w") as f:
                    json.dump(self.cache, f)
            except OSError:
                pass


def check_df_with_images(group: Group, name: str, root: str, filename: str, sampler: ImageSampler, pattern: str,
                         step: int, df_fix: str, image_fix: str, required: bool = True) -> bool:
    """Dataframe + sampled images; returns True if both are complete."""
    df_path = os.path.join(root, filename)
    if not os.path.isfile(df_path):
        group.add(f"{name} dataframe", MISSING if required else OPTIONAL, df_path, df_fix)
        return False
    group.add(f"{name} dataframe", OK, df_path)
    present, checked, first_missing = sampler.check(root, df_path, pattern, step)
    detail = f"{present}/{checked} sampled images present" + (f" (every {step}th row)" if step > 1 else "")
    if checked and present == checked:
        group.add(f"{name} images", OK, detail)
        return True
    status = PARTIAL if present else (MISSING if required else OPTIONAL)
    group.add(f"{name} images", status, f"{detail}, e.g. missing {os.path.join(root, first_missing)}", image_fix)
    return False


# ---------------------------------------------------------------------------------------------------------- checks
def check_models(data_root: str) -> Group:
    group = Group("Pretrained models (mise run download:models)")
    fix = "mise run download:models"
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        group.add("Hugging Face cache", INFO, "huggingface_hub not installed, not checked")
        return group

    def cached(repo: str, files: Tuple[str, ...]) -> bool:
        return any(isinstance(try_to_load_from_cache(repo, f), str) for f in files)
    repo = default_paths.RTDETR_MODEL
    group.add("RT-DETR detector", OK if cached(repo, ("model.safetensors", "pytorch_model.bin")) else MISSING, repo, fix)
    try:
        import timm
        from pedrec.configs.pedrec_net_config import PedRecNetConfig
        backbone = PedRecNetConfig().model.backbone
        repo = timm.models.get_pretrained_cfg(backbone).hf_hub_id
        group.add("Backbone ImageNet weights", OK if cached(repo, ("model.safetensors", "pytorch_model.bin"))
                  else MISSING, f"{backbone} ({repo}), needed for the first stage p2d_c", fix)
    except Exception as e:  # timm missing / unknown model: do not fail the check
        group.add("Backbone ImageNet weights", INFO, f"not checked ({e})")
    return group


def check_pedrec_training(paths, datasets: str, sampler: ImageSampler) -> Group:
    group = Group("PedRecNet training (train:pedrec, stages p2d_c -> p2d3d_c_o)")
    # COCO
    coco = paths.coco_dir
    annotations = [os.path.join(coco, "annotations", f"person_keypoints_{s}2017.json") for s in ("train", "val")]
    missing = [a for a in annotations if not os.path.isfile(a)]
    group.add("COCO keypoint annotations", MISSING if missing else OK, missing[0] if missing else
              os.path.join(coco, "annotations"), "mise run download:datasets:coco --parts annotations")
    for split, expected in COCO_IMAGES.items():
        n = count_files(os.path.join(coco, f"{split}2017"), (".jpg",))
        status = OK if n >= expected else (PARTIAL if n else MISSING)
        group.add(f"COCO {split}2017 images", status, f"{n}/{expected} images",
                  f"mise run download:datasets:coco --parts {split}")
    mebow = [os.path.join(coco, "annotations", f"{s}_hoe.json") for s in ("train", "val")]
    missing = [m for m in mebow if not os.path.isfile(m)]
    group.add("MEBOW orientation labels (COCO)", MISSING if missing else OK,
              (f"missing {missing[0]}; needed by p2d3d_c_o (orientation)" if missing else "train_hoe.json, val_hoe.json"),
              "mise run download:datasets:info mebow  (by e-mail from the MEBOW authors)")
    pseudo3d = os.path.join(coco, "coco_train_pseudo3d.pkl")
    group.add("COCO 3D pseudo-GT (optional)", OK if os.path.isfile(pseudo3d) else OPTIONAL,
              pseudo3d if os.path.isfile(pseudo3d) else "not generated (recommended for in-the-wild 3D)",
              "mise run data:coco:pseudo3d --download-teacher")
    # Human3.6m
    for split, root, filename in (("train", paths.h36m_train_dir, paths.h36m_train_filename),
                                  ("val", paths.h36m_val_dir, paths.h36m_val_filename)):
        videos = sum(count_files(os.path.join(d, "Videos"), (".mp4",)) for d in glob.glob(os.path.join(root, "S*")))
        images_ok = check_df_with_images(group, f"Human3.6m {split}", root, filename, sampler, IMG_PATTERN,
                                         H36M_STEPS[split], "mise run download:datasets:pedrec --parts h36m",
                                         "mise run data:h36m:images")
        if images_ok:
            group.add(f"Human3.6m {split} videos", INFO, f"{videos} videos (only needed to extract the images)")
            continue
        fix = "mise run download:datasets:info h36m  (registration, only the \"Videos\"), then mise run data:h36m:images"
        df_path = os.path.join(root, filename)
        if not videos or not os.path.isfile(df_path):
            group.add(f"Human3.6m {split} videos", OK if videos else MISSING,
                      f"{videos} videos below {os.path.join(root, 'S*', 'Videos')}", fix)
            continue
        missing: Dict[str, List[str]] = {}
        needed: Dict[str, int] = {}
        for img_dir in sampler.img_dirs(df_path):  # <subject>/Images/<video name>
            subject, _, name = img_dir.replace("\\", "/").split("/")
            needed[subject] = needed.get(subject, 0) + 1
            if not os.path.isfile(os.path.join(root, subject, "Videos", f"{name}.mp4")):
                missing.setdefault(subject, []).append(f"{name}.mp4")
        if not missing:
            group.add(f"Human3.6m {split} videos", OK, f"all {sum(needed.values())} videos present")
        else:
            detail = "; ".join(f"{subject}: {len(names)}/{needed[subject]} missing (e.g. {sorted(names)[0]})"
                               for subject, names in sorted(missing.items()))
            group.add(f"Human3.6m {split} videos", PARTIAL if len(missing) < len(needed) or videos else MISSING,
                      detail + " - subject archive incomplete?", fix)
    # SIM
    check_df_with_images(group, "SIM-ROM (train)", paths.sim_train_dir, paths.sim_train_filename, sampler, SIM_PATTERN,
                         1, "mise run download:datasets:pedrec --parts rom",
                         "mise run download:datasets:pedrec --parts rom (archive incomplete?)")
    check_df_with_images(group, "SIM-Circle (val)", paths.sim_val_dir, paths.sim_val_filename, sampler, SIM_PATTERN,
                         10, "mise run download:datasets:pedrec --parts circle",
                         "mise run download:datasets:pedrec --parts circle (archive incomplete?)")
    return group


def check_lifter_actions(paths, sampler: ImageSampler) -> Tuple[Group, bool]:
    """Returns the group and whether train:lifter:data (PedRecNet results on the SIM-C01 images) is possible."""
    group = Group("3D lifter + action recognition (train:lifter:data, train:lifter, train:ehpi3d)")
    c01_fix = "mise run download:datasets:pedrec --parts c01"
    train_df = os.path.join(paths.sim_c01_dir, paths.sim_c01_filename)
    val_df = os.path.join(paths.sim_c01_val_dir, paths.sim_c01_val_filename)
    for name, path in (("SIM-C01 train dataframe", train_df), ("SIM-C01 val dataframe", val_df)):
        group.add(name, OK if os.path.isfile(path) else MISSING, path, c01_fix)
    images_ok = False
    if os.path.isfile(train_df):
        present, checked, first_missing = sampler.check(paths.sim_c01_dir, train_df, SIM_PATTERN, 1)
        images_ok = checked > 0 and present == checked
        if images_ok:
            group.add("SIM-C01 images", OK, f"{present}/{checked} sampled images present")
        else:
            group.add("SIM-C01 images", MISSING if not present else PARTIAL,
                      f"{present}/{checked} sampled images present (not published). Without them train:lifter:data "
                      "(and therefore train:all after the PedRecNet stages) can not run",
                      "copy the SIM-C01 images into " + paths.sim_c01_dir + "; otherwise: mise run train:lifter "
                      "(ground truth + noise) and mise run train:ehpi3d --variant gt")
    results = [(f"SIM-C01 {s} PedRecNet v2 results", os.path.join(d, f)) for s, d, f in (
        ("train", paths.sim_c01_dir, paths.sim_c01_results_filename),
        ("val", paths.sim_c01_val_dir, paths.sim_c01_val_results_filename))]
    lifted = [(f"SIM-C01 {s} lifted results", os.path.join(d, f)) for s, d, f in (
        ("train", paths.sim_c01_dir, paths.sim_c01_lifted_results_filename),
        ("val", paths.sim_c01_val_dir, paths.sim_c01_val_lifted_results_filename))]
    for name, path in results:
        group.add(name, OK if os.path.isfile(path) else INFO,
                  path if os.path.isfile(path) else "written by mise run train:lifter:data (after the PedRecNet stages)")
    for name, path in lifted:
        group.add(name, OK if os.path.isfile(path) else INFO,
                  path if os.path.isfile(path) else "written by mise run train:ehpi3d:data (after train:lifter)")
    return group, images_ok


def _amass_body_model(data_root: str) -> Optional[str]:
    base = os.path.join(data_root, "models", "body_models")
    for candidate in (os.path.join(base, "smplh", "SMPLH_MALE.npz"), os.path.join(base, "smplh", "male", "model.npz"),
                      os.path.join(base, "male", "model.npz")):
        if os.path.isfile(candidate):
            return candidate
    return None


def check_extra_3d(datasets: str, data_root: str, sampler: ImageSampler) -> Tuple[Group, Dict[str, bool]]:
    """Optional additional 3D datasets; returns the group and which datasets are converted."""
    group = Group("Additional 3D datasets (optional, used automatically once converted)")
    converted: Dict[str, bool] = {}
    for extra in EXTRA_3D_DATASETS:
        root = os.path.join(datasets, extra.directory)
        convert = "mise run data:convert:" + ("3dhp" if extra.name == "mpi_inf_3dhp" else extra.name)
        if extra.name == "mpi_inf_3dhp":
            raw = len(glob.glob(os.path.join(root, "S*", "Seq*", "annot.mat")))
            videos = len(glob.glob(os.path.join(root, "S*", "Seq*", "imageSequence", "video_*.avi")))
            test = len(glob.glob(os.path.join(mpi_inf_3dhp_test_set_dir(root), "TS*", "annot_data.mat")))
            raw_detail = f"{raw}/16 training sequences, {videos} videos, {test}/6 test sequences"
            get = "mise run download:datasets:3dhp --accept-license"
        elif extra.name == "fit3d":
            raw = len(glob.glob(os.path.join(root, "train", "*", "joints3d_25", "*.json")))
            videos = len(glob.glob(os.path.join(root, "train", "*", "videos", "*", "*.mp4")))
            raw_detail = f"{raw} sequences, {videos} videos"
            get = "mise run download:datasets:info fit3d (registration)"
        elif extra.name == "aistpp":
            annotations = root if os.path.isdir(os.path.join(root, "keypoints3d")) else os.path.join(root, "annotations")
            raw = count_files(os.path.join(annotations, "keypoints3d"), (".pkl",))
            videos = count_files(os.path.join(root, "videos"), (".mp4",))
            raw_detail = f"{raw}/1408 sequences, {videos} videos"
            get = "mise run download:datasets:aistpp --accept-terms --views c01 c05 c09 (or --annotations-only)"
        elif extra.name == "bedlam":
            npzs = len(glob.glob(os.path.join(root, "**", "*.npz"), recursive=True))
            videos = len(glob.glob(os.path.join(root, "**", "*.mp4"), recursive=True))
            tars = len(glob.glob(os.path.join(root, "**", "*_mp4.tar"), recursive=True))
            raw = npzs or videos or tars
            raw_detail = f"{npzs} npz labels, {videos} mp4 videos" + (f", {tars} tar archives" if tars else "")
            get = "mise run download:datasets:bedlam --accept-license (~21.7 GB MP4 via Hugging Face)"
        else:  # amass
            subsets = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))) \
                if os.path.isdir(root) else []
            raw = len(glob.glob(os.path.join(root, "**", "*_poses.npz"), recursive=True))
            body_model = _amass_body_model(data_root)
            raw_detail = f"{raw} sequences in {', '.join(subsets) or 'no subsets'}; SMPL+H body model: " + \
                         (body_model or "missing (models/body_models/smplh/{male,female,neutral}/model.npz)")
            get = "mise run download:datasets:info amass (registration, + SMPL+H body model)"
            has_rom = any(name in subsets for name in AMASS_ROM_SUBSETS)
            if raw and not has_rom:
                raw_detail += "; PosePrior / MPI_Limits (range of motion) missing"
        kind = "pedrec" if extra.has_images else "seq"
        train_path = extra.path(datasets, "train", kind)
        converted[extra.name] = train_path is not None
        if train_path is None:
            if raw:
                group.add(extra.title, PARTIAL, f"downloaded ({raw_detail}), not converted", convert)
            else:
                group.add(extra.title, OPTIONAL, "not downloaded", get)
            continue
        group.add(f"{extra.title} converted", OK, f"{os.path.basename(train_path)} ({raw_detail})")
        if extra.has_images:
            present, checked, first_missing = sampler.check(os.path.dirname(train_path), train_path, IMG_PATTERN)
            group.add(f"{extra.title} images", OK if present == checked else PARTIAL,
                      f"{present}/{checked} sampled images present"
                      + (f", e.g. missing {first_missing}" if first_missing else ""), "" if present == checked else convert)
        if extra.name == "amass" and raw and not has_rom:
            group.add("AMASS PosePrior", OPTIONAL, "range of motion subset (PosePrior, formerly MPI_Limits) not "
                      "downloaded", get)
    return group, converted


def check_evaluation(paths) -> Group:
    group = Group("Evaluation only")
    tud = count_files(paths.tud_dir, (".png", ".jpg"), limit=10)
    group.add("TUD multiview pedestrians", OK if tud else OPTIONAL,
              paths.tud_dir if tud else "eval:tud-orientation only", "mise run download:datasets:info tud")
    pw3d_root = os.path.join(paths.datasets_dir, "3DPW")
    pw3d_test = os.path.join(pw3d_root, "pw3d_test_pedrec.pkl")
    pw3d_raw = len(glob.glob(os.path.join(pw3d_root, "sequenceFiles", "test", "*.pkl")))
    if os.path.isfile(pw3d_test):
        group.add("3DPW outdoor 3D (test)", OK, pw3d_test)
    elif pw3d_raw:
        group.add("3DPW outdoor 3D (test)", PARTIAL, f"downloaded ({pw3d_raw} test seqs), not converted",
                  "mise run data:convert:3dpw")
    else:
        group.add("3DPW outdoor 3D (test)", OPTIONAL, "eval:3dpw (primary real outdoor 3D benchmark, ~8.8 GB)",
                  "mise run download:datasets:3dpw --accept-license")
    mupots_root = os.path.join(paths.datasets_dir, "MuPoTS-3D")
    mupots_df = os.path.join(mupots_root, "mupots_val_pedrec.pkl")
    mupots_raw = len(glob.glob(os.path.join(mupots_root, "**", "TS*", "annot.mat"), recursive=True))
    if os.path.isfile(mupots_df):
        group.add("MuPoTS-3D outdoor 3D", OK, mupots_df)
    elif mupots_raw:
        group.add("MuPoTS-3D outdoor 3D", PARTIAL, f"downloaded ({mupots_raw}/20 seqs), not converted",
                  "mise run data:convert:mupots")
    else:
        group.add("MuPoTS-3D outdoor 3D", OPTIONAL, "eval:mupots (multi-person outdoor 3D benchmark, ~5.6 GB)",
                  "mise run download:datasets:mupots --accept-license")
    return group


def check_weights(data_root: str) -> Group:
    group = Group("Trained v2 weights (results of the training)")
    for name, path, task in (("PedRecNet", default_paths.pedrec_net_weights(data_root), "mise run train:pedrec:chain"),
                             ("3D lifter", default_paths.lifter_weights(data_root), "mise run train:lifter"),
                             ("Action recognition", default_paths.ehpi3d_weights(data_root), "mise run train:ehpi3d")):
        group.add(name, OK if os.path.isfile(path) else INFO, path if os.path.isfile(path) else f"not trained yet ({task})")
    return group


# ---------------------------------------------------------------------------------------------------------- output
def _fmt(status: str, text: str, color: bool) -> str:
    symbol = SYMBOLS[status]
    return f"\033[{COLORS[status]}m{symbol}\033[0m {text}" if color else f"{symbol} {text}"


def merge_steps(fixes: List[str]) -> List[str]:
    """Unique fixes in order; several "--parts" of the same download task become one command."""
    steps: List[str] = []
    parts: Dict[str, List[str]] = {}
    for fix in fixes:
        if " --parts " in fix:
            task, part = fix.split(" --parts ", 1)
            if task not in parts:
                parts[task] = []
                steps.append(task)
            if part not in parts[task]:
                parts[task].append(part)
        elif fix not in steps:
            steps.append(fix)
    all_parts = {"mise run download:datasets:coco": 3, "mise run download:datasets:pedrec": 4}
    return [step if step not in parts or len(parts[step]) == all_parts.get(step) else
            f"{step} --parts {' '.join(parts[step])}" for step in steps]


def print_report(groups: List[Group], summary: List[str], steps: List[str], recommendations: List[str],
                 color: bool, data_root: str = ""):
    def short(text: str) -> str:  # paths relative to the data root
        for prefix in {os.path.abspath(data_root), data_root} - {""}:
            text = text.replace(prefix.rstrip(os.sep) + os.sep, "")
        return text
    for group in groups:
        print(f"\n{group.title}")
        for item in group.items:
            print("  " + _fmt(item.status, f"{item.name:36} {short(item.detail)}", color))
            if item.fix and item.status in (MISSING, PARTIAL):
                print(f"  {'':38}-> {short(item.fix)}")
    print("\nSummary")
    for line in summary:
        print("  " + line)
    if steps:
        print("\nNext steps")
        for i, step in enumerate(steps, 1):
            print(f"  {i}. {short(step)}")
    if recommendations:
        print("\nRecommendations")
        for line in recommendations:
            print(f"  - {line}")


def run(data_root: Optional[str] = None, samples: int = 200, color: Optional[bool] = None) -> int:
    data_root = get_data_root(data_root)
    paths = get_experiment_paths(data_root)
    datasets = paths.datasets_dir
    print(f"Data root: {os.path.abspath(data_root)}")
    sampler = ImageSampler(os.path.join(datasets, ".check_cache.json") if os.path.isdir(datasets)
                           else os.devnull, samples)
    models = check_models(data_root)
    pedrec = check_pedrec_training(paths, datasets, sampler)
    lifter, c01_images = check_lifter_actions(paths, sampler)
    extra, converted = check_extra_3d(datasets, data_root, sampler)
    groups = [models, pedrec, lifter, extra, check_evaluation(paths), check_weights(data_root)]
    sampler.save()

    color = sys.stdout.isatty() if color is None else color
    ready_pedrec = models.complete and pedrec.complete
    lifter_dfs = all(item.status == OK for item in lifter.items if item.name.endswith("dataframe"))
    ready_all = ready_pedrec and lifter_dfs and c01_images

    def line(ready: bool, task: str, note: str = "") -> str:
        return _fmt(OK if ready else MISSING, f"{task:14} {'ready' if ready else 'not ready'}{note}", color)
    summary = [line(ready_pedrec, "train:pedrec"),
               line(lifter_dfs, "train:lifter", " (ground truth sequences + noise; PedRecNet inputs only with the "
                                                "SIM-C01 images)"),
               line(ready_all, "train:all", "" if c01_images else " (train:lifter:data needs the SIM-C01 images)")]
    steps = merge_steps([item.fix for group in groups for item in group.items
                         if item.status in (MISSING, PARTIAL) and item.fix])
    recommendations = []
    if not os.path.isfile(os.path.join(paths.coco_dir, "coco_train_pseudo3d.pkl")):
        recommendations.append("In-the-wild 3D (0 GB new images): generate 2D-verified 3D pseudo-GT on COCO train "
                               "with NLF-L (mise run data:coco:pseudo3d --download-teacher)")
    if not converted.get("bedlam"):
        recommendations.append("In-the-wild 3D diversity (~20 GB): BEDLAM v1 MP4 (mise run download:datasets:bedlam "
                               "--accept-license, then mise run data:convert:bedlam)")
    if not os.path.isfile(os.path.join(datasets, "3DPW", "pw3d_test_pedrec.pkl")):
        recommendations.append("Outdoor 3D benchmark (~8.8 GB): 3DPW test set for real-life MPJPE / PA-MPJPE "
                               "(mise run download:datasets:3dpw --accept-license, then mise run data:convert:3dpw)")
    if not converted.get("amass"):
        recommendations.append("3D lifter: AMASS with at least PosePrior (= MPI_Limits, joint limits / range of "
                               "motion) and CMU "
                               "gives far more pose variety than H36M + SIM (mise run download:datasets:info amass)")
    if not converted.get("fit3d") and not converted.get("aistpp"):
        recommendations.append("3D head of PedRecNet: real images of extreme poses from Fit3D (fitness, registration) "
                               "and/or AIST++ (dance, 3 views are enough: --views c01 c05 c09)")
    if not converted.get("mpi_inf_3dhp"):
        recommendations.append("Optional: MPI-INF-3DHP for outdoor scenes and unusual camera views")
    if any(converted.values()):
        recommendations.append("The additional datasets are balanced by the stage dataset weights "
                               "(pedrec_stages.py, override with --dataset-weights, see the protocol for the shares)")
    total, used, free = shutil.disk_usage(datasets if os.path.isdir(datasets) else data_root if os.path.isdir(
        data_root) else ".")
    recommendations.append(f"Free disk space: {free / 1e9:.0f} GB")
    print_report(groups, summary, steps, recommendations, color, data_root)
    return 0 if ready_pedrec else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=None, help="Data root (default: $PEDREC_DATA_DIR or 'data').")
    parser.add_argument("--samples", type=int, default=200, help="Sampled images per dataframe (default 200).")
    parser.add_argument("--no-color", action="store_true")
    args = parser.parse_args(argv)
    sys.exit(run(args.data_dir, args.samples, False if args.no_color else None))


if __name__ == "__main__":
    main()
