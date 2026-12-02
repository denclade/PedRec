"""
Reduces disk usage and ``train:lifter:data`` runtime of the SIM-C01 (Conti01) dataset without breaking temporal
sequences or validation comparability:

  1. Prunes redundant training cameras in ``rt_conti_01_train_FIN.pkl`` and deletes their image directories (by default
     keeps ``Left15``, ``Left_Driving``, ``Right15``, ``Right_Driving`` = 4 of 8 cameras -> ~50% smaller, ~2x faster
     ``train:lifter:data`` while keeping every remaining 30 fps sequence contiguous). All directories referenced by
     ``rt_conti_01_val_FIN.pkl`` (``Conti01_10/*``) are strictly protected and never modified.
  2. Removes unused raw simulation ``Conti01_*/annotations/`` directories (~14 GB) and legacy non-v2 root pickles
     (``rt_conti_01_a*.pkl``, ``rt_conti_01_{train,val}.pkl``, old v1 prediction dataframes unless ``--keep-v1-results``).

Runs as a **dry-run** by default; pass ``--apply`` to actually rewrite the training dataframe and delete files.

    mise run data:cleanup:sim-c01            # dry-run: show what would be removed and how much space is freed
    mise run data:cleanup:sim-c01 --apply    # execute cleanup
"""
import sys

sys.path.append(".")

import argparse
import glob
import os
import shutil
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Set

import numpy as np
import pandas as pd

from pedrec.configs.default_paths import get_data_root
from pedrec.utils.pandas_helper import read_pedrec_df

DEFAULT_KEEP_CAMERAS = ("Left15", "Left_Driving", "Right15", "Right_Driving")
LEGACY_ROOT_FILES = (
    "rt_conti_01_a.pkl",
    "rt_conti_01_a_env23oc.pkl",
    "rt_conti_01_a_results.pkl",
    "rt_conti_01_a_results_with_orientation.pkl",
    "rt_conti_01_train.pkl",
    "rt_conti_01_val.pkl",
)
V1_RESULT_GLOB = "C01F_*_h36m_sim_mebow_*"
V2_TRAIN_RESULT_GLOB = "C01F_train_pred_df_experiment_pedrec_v2_*"


@dataclass
class CleanupPlan:
    c01_dir: str
    train_df_path: str
    val_df_path: str
    rows_before: int = 0
    rows_after: int = 0
    scenes_before: int = 0
    scenes_after: int = 0
    protected_val_dirs: Set[str] = field(default_factory=set)
    dirs_to_remove: List[str] = field(default_factory=list)
    files_to_remove: List[str] = field(default_factory=list)
    rewrite_train_df: bool = False
    keep_cameras: Set[str] = field(default_factory=set)


def _norm_rel(path: str) -> str:
    return os.path.normpath(str(path).replace("\\", "/"))


def _camera_name(img_dir: str) -> str:
    return os.path.basename(_norm_rel(img_dir))


def _estimate_dir_bytes(path: str, max_sample: int = 200) -> int:
    """Fast directory size estimate (exact for <= max_sample files, sampled mean * count for huge image folders)."""
    if not os.path.isdir(path):
        return 0
    total_files = 0
    sampled_bytes = 0
    sampled_count = 0
    for root, _, files in os.walk(path):
        for name in files:
            total_files += 1
            if sampled_count < max_sample:
                try:
                    sampled_bytes += os.path.getsize(os.path.join(root, name))
                    sampled_count += 1
                except OSError:
                    pass
    if sampled_count == 0:
        return 0
    return int(round(sampled_bytes / sampled_count * total_files))


def recompute_scene_bounds(df: pd.DataFrame) -> pd.DataFrame:
    """Recomputes contiguous ``scene_start`` / ``scene_end`` row indices per ``(scene_id, img_dir)`` after filtering."""
    df = df.reset_index(drop=True)
    if len(df) == 0:
        return df
    group_keys = [df["scene_id"], df["img_dir"].astype(str)]
    idx_series = pd.Series(np.arange(len(df), dtype=np.int64), index=df.index)
    df["scene_start"] = idx_series.groupby(group_keys, sort=False).transform("min").astype(df["scene_start"].dtype)
    df["scene_end"] = idx_series.groupby(group_keys, sort=False).transform("max").astype(df["scene_end"].dtype)
    if isinstance(df["img_dir"].dtype, pd.CategoricalDtype):
        df["img_dir"] = df["img_dir"].cat.remove_unused_categories()
    return df


def build_plan(
    c01_dir: str,
    keep_cameras: Sequence[str] = DEFAULT_KEEP_CAMERAS,
    prune_cameras: bool = True,
    clean_unused: bool = True,
    keep_v1_results: bool = False,
) -> CleanupPlan:
    train_df_path = os.path.join(c01_dir, "rt_conti_01_train_FIN.pkl")
    val_df_path = os.path.join(c01_dir, "rt_conti_01_val_FIN.pkl")
    plan = CleanupPlan(
        c01_dir=c01_dir,
        train_df_path=train_df_path,
        val_df_path=val_df_path,
        keep_cameras=set(keep_cameras),
    )

    if os.path.isfile(val_df_path):
        val_df = read_pedrec_df(val_df_path)
        plan.protected_val_dirs = {_norm_rel(d) for d in val_df["img_dir"].astype(str).unique()}

    if prune_cameras and os.path.isfile(train_df_path):
        train_df = read_pedrec_df(train_df_path)
        plan.rows_before = len(train_df)
        plan.scenes_before = int(train_df[["scene_id", "img_dir"]].drop_duplicates().shape[0])
        img_dirs = train_df["img_dir"].astype(str).map(_norm_rel)
        keep_mask = img_dirs.map(lambda d: d in plan.protected_val_dirs or _camera_name(d) in plan.keep_cameras)
        plan.rows_after = int(keep_mask.sum())
        plan.scenes_after = int(train_df.loc[keep_mask, ["scene_id", "img_dir"]].drop_duplicates().shape[0])
        plan.rewrite_train_df = plan.rows_after < plan.rows_before

        dropped_rel_dirs = sorted(set(img_dirs[~keep_mask].unique()) - plan.protected_val_dirs)
        for rel in dropped_rel_dirs:
            full = os.path.join(c01_dir, rel)
            if os.path.isdir(full):
                plan.dirs_to_remove.append(full)

        # Also catch any camera folders on disk not referenced by val_FIN and not in keep_cameras
        for run_dir in sorted(glob.glob(os.path.join(c01_dir, "Conti01_*"))):
            if not os.path.isdir(run_dir):
                continue
            for entry in sorted(os.listdir(run_dir)):
                if entry == "annotations":
                    continue
                full = os.path.join(run_dir, entry)
                if not os.path.isdir(full):
                    continue
                rel = _norm_rel(os.path.relpath(full, c01_dir))
                if rel in plan.protected_val_dirs or entry in plan.keep_cameras:
                    continue
                if full not in plan.dirs_to_remove:
                    plan.dirs_to_remove.append(full)

        if plan.rewrite_train_df:
            # Stale v2 train predictions no longer align with the pruned train dataframe
            for path in sorted(glob.glob(os.path.join(c01_dir, V2_TRAIN_RESULT_GLOB))):
                if os.path.isfile(path):
                    plan.files_to_remove.append(path)

    if clean_unused:
        for ann_dir in sorted(glob.glob(os.path.join(c01_dir, "Conti01_*", "annotations"))):
            if os.path.isdir(ann_dir) and ann_dir not in plan.dirs_to_remove:
                plan.dirs_to_remove.append(ann_dir)
        for name in LEGACY_ROOT_FILES:
            path = os.path.join(c01_dir, name)
            if os.path.isfile(path) and path not in plan.files_to_remove:
                plan.files_to_remove.append(path)
        if not keep_v1_results:
            for path in sorted(glob.glob(os.path.join(c01_dir, V1_RESULT_GLOB))):
                if os.path.isfile(path) and path not in plan.files_to_remove:
                    plan.files_to_remove.append(path)

    return plan


def execute_plan(plan: CleanupPlan, apply: bool = False, backup_df: bool = False) -> int:
    """Prints the plan (and executes it if ``apply=True``). Returns estimated bytes freed."""
    dir_bytes = sum(_estimate_dir_bytes(d) for d in plan.dirs_to_remove)
    file_bytes = sum(os.path.getsize(f) for f in plan.files_to_remove if os.path.isfile(f))
    total_bytes = dir_bytes + file_bytes

    mode = "APPLY" if apply else "DRY-RUN"
    print(f"\nSIM-C01 cleanup [{mode}] in {os.path.realpath(plan.c01_dir)}")
    print(f"  Protected val img_dirs : {len(plan.protected_val_dirs)} (untouched)")
    if plan.rows_before:
        print(f"  Train dataframe rows   : {plan.rows_before:,} -> {plan.rows_after:,} "
              f"(scenes: {plan.scenes_before} -> {plan.scenes_after}, keep cameras: {sorted(plan.keep_cameras)})")
    print(f"  Directories to remove  : {len(plan.dirs_to_remove)} (~{dir_bytes / 1e9:.2f} GB estimated)")
    for d in plan.dirs_to_remove[:12]:
        print(f"    - {os.path.relpath(d, plan.c01_dir)}")
    if len(plan.dirs_to_remove) > 12:
        print(f"    ... and {len(plan.dirs_to_remove) - 12} more directories")
    print(f"  Files to remove        : {len(plan.files_to_remove)} ({file_bytes / 1e9:.2f} GB)")
    for f in plan.files_to_remove:
        print(f"    - {os.path.relpath(f, plan.c01_dir)}")
    print(f"  Estimated space freed  : ~{total_bytes / 1e9:.2f} GB")

    if not apply:
        print("\nDry-run only: nothing was modified. Re-run with --apply to execute.")
        return total_bytes

    if not os.access(os.path.realpath(plan.c01_dir), os.W_OK):
        raise SystemExit(f"Directory is not writable (read-only mount?): {os.path.realpath(plan.c01_dir)}\n"
                         "Run this task on the host where Conti01 is mounted read-write.")

    if plan.rewrite_train_df:
        train_df = read_pedrec_df(plan.train_df_path)
        img_dirs = train_df["img_dir"].astype(str).map(_norm_rel)
        keep_mask = img_dirs.map(lambda d: d in plan.protected_val_dirs or _camera_name(d) in plan.keep_cameras)
        filtered = recompute_scene_bounds(train_df.loc[keep_mask].copy())
        if len(filtered) != plan.rows_after:
            raise RuntimeError(f"Expected {plan.rows_after} rows after filtering, got {len(filtered)}")
        if backup_df:
            bak = plan.train_df_path + ".bak"
            if not os.path.exists(bak):
                shutil.copy2(plan.train_df_path, bak)
                print(f"  Backed up original train dataframe -> {bak}")
        tmp = plan.train_df_path + ".tmp"
        filtered.to_pickle(tmp)
        os.replace(tmp, plan.train_df_path)
        print(f"  Rewrote {plan.train_df_path} ({len(filtered):,} rows)")

    for d in plan.dirs_to_remove:
        # Final safety guard: never delete a protected validation image directory
        if _norm_rel(os.path.relpath(d, plan.c01_dir)) in plan.protected_val_dirs:
            raise RuntimeError(f"Refusing to delete protected validation directory: {d}")
        shutil.rmtree(d)
    for f in plan.files_to_remove:
        if os.path.isfile(f):
            os.remove(f)
    print(f"Done. Freed ~{total_bytes / 1e9:.2f} GB. Run `mise run train:lifter:data` after training PedRecNet.")
    return total_bytes


def parse_args(argv: Optional[Iterable[str]] = None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--c01-dir", default=None, help="SIM-C01 directory (default: $PEDREC_DATA_DIR/datasets/Conti01).")
    parser.add_argument("--keep-cameras", nargs="+", default=list(DEFAULT_KEEP_CAMERAS),
                        help=f"Training camera directories to keep (default: {' '.join(DEFAULT_KEEP_CAMERAS)}).")
    parser.add_argument("--no-prune-cameras", action="store_true", help="Skip Option 1 (keep all training cameras).")
    parser.add_argument("--no-clean-unused", action="store_true",
                        help="Skip Option 3 (keep raw annotations/ and legacy root pickles).")
    parser.add_argument("--keep-v1-results", action="store_true", help="Keep old v1 C01F_*_h36m_sim_mebow_* files.")
    parser.add_argument("--backup-df", action="store_true",
                        help="Save rt_conti_01_train_FIN.pkl.bak before rewriting.")
    parser.add_argument("--apply", action="store_true", help="Actually modify files (default is dry-run).")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Optional[Iterable[str]] = None):
    args = parse_args(argv)
    c01_dir = args.c01_dir or os.path.join(get_data_root(), "datasets", "Conti01")
    if not os.path.isdir(c01_dir):
        raise SystemExit(f"SIM-C01 directory not found: {c01_dir}")
    plan = build_plan(
        c01_dir,
        keep_cameras=args.keep_cameras,
        prune_cameras=not args.no_prune_cameras,
        clean_unused=not args.no_clean_unused,
        keep_v1_results=args.keep_v1_results,
    )
    execute_plan(plan, apply=args.apply, backup_df=args.backup_df)


if __name__ == "__main__":
    main()
