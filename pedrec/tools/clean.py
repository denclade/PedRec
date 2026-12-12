"""
Remove recreatable virtual environments and build / runtime caches to free disk space when the project is idle.

Cleans:
  - Local workspace: ``.venv`` (emptied in place if mounted, e.g. on ``/persist`` in ``dev-sandbox``),
    ``__pycache__`` / ``*.py[co]``, ``.ipynb_checkpoints``, and test / lint / packaging caches
    (``.pytest_cache``, ``.mypy_cache``, ``.ruff_cache``, ``.hypothesis``, ``.tox``, ``.cache``,
    ``build``, ``dist``, ``*.egg-info``, ``.eggs``, ``htmlcov``, ``.coverage*``, ``coverage.xml``).
  - Shared caches (skipped with ``--local-only``): ``uv`` package cache (``uv cache clean``),
    TorchInductor / Triton JIT compile caches, only PedRec's two Hugging Face model caches
    (RT-DETRv2 detector and HGNetV2-B3 backbone; never touches other HF repos or auth tokens),
    and overlay-safe Nix GC (via ``nix-store --delete``; on overlay stores such as ``dev-sandbox``
    only dead paths exclusive to ``/nix/.rw-store/store`` and absent from ``/nix/.ro-store`` are
    deleted so no whiteouts mask boot-image paths).
  - Filesystem trim (Linux, always last, skipped with ``--no-trim``): runs ``fstrim -av`` (via
    passwordless ``sudo -n`` when non-root) so sparse VM disks (e.g. ``dev-sandbox`` ``/persist``,
    ``/home``, and ``/nix/.rw-store``) return freed blocks to the host.

Never touches ``data/`` (``$PEDREC_DATA_DIR``), ``.env``, ``mise.local.toml``, or ``.git/``.

Usage:
    mise run clean               # remove .venv and recreatable caches, then fstrim
    mise run clean --dry-run     # preview what would be removed and estimated space freed
    mise run clean --local-only  # clean workspace only, keep shared uv / Torch / HF caches
    mise run clean --keep-venv   # clean caches only, keep .venv
    mise run clean --no-trim     # skip fstrim after cleaning
"""
import argparse
import getpass
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple


REPO_ROOT = Path(__file__).resolve().parents[2]

# Keep in sync with pedrec.configs.default_paths.RTDETR_MODEL and PedRecNetConfig().model.backbone
# (verified by tests/test_clean.py; kept literal here so clean.py has zero third-party imports).
HF_MODEL_REPOS: Tuple[str, ...] = (
    "PekingU/rtdetr_v2_r18vd",
    "timm/hgnetv2_b3.ssld_stage2_ft_in1k",
)

ROOT_CACHE_DIRS: Tuple[str, ...] = (
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".hypothesis",
    ".tox",
    ".cache",
    ".eggs",
    "build",
    "dist",
    "htmlcov",
)

ROOT_CACHE_GLOBS: Tuple[str, ...] = (
    "*.egg-info",
    ".coverage",
    ".coverage.*",
    "coverage.xml",
    "nosetests.xml",
)

RECURSIVE_CACHE_DIRS: Tuple[str, ...] = ("__pycache__", ".ipynb_checkpoints")
STRAY_BYTECODE_SUFFIXES: Tuple[str, ...] = (".pyc", ".pyo")
PRUNED_ROOT_DIRS: Tuple[str, ...] = (".git", ".venv", "data")

NIX_STORE_DIR = Path("/nix/store")
NIX_RO_STORE_DIR = Path("/nix/.ro-store")
NIX_RW_STORE_DIR = Path("/nix/.rw-store/store")
PROC_MOUNTS = Path("/proc/mounts")


class CleanActionKind(Enum):
    REMOVE_PATH = "remove_path"
    EMPTY_MOUNTPOINT = "empty_mountpoint"
    UV_CACHE_CLEAN = "uv_cache_clean"
    NIX_STORE_DELETE = "nix_store_delete"


class TrimStatus(Enum):
    TRIMMED = "trimmed"
    SKIPPED = "skipped"
    FAILED = "failed"


@dataclass(frozen=True)
class TrimResult:
    status: TrimStatus
    lines: Tuple[str, ...] = ()
    message: str = ""


@dataclass(frozen=True)
class CleanItem:
    label: str
    kind: CleanActionKind
    paths: Tuple[Path, ...]
    size_bytes: int
    recreates_with: Optional[str] = None
    measure_paths: Optional[Tuple[Path, ...]] = None


@dataclass(frozen=True)
class CleanPlan:
    root: Path
    items: Tuple[CleanItem, ...]
    total_unique_bytes: int


def format_bytes(num_bytes: int) -> str:
    value = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{int(value)} B" if unit == "B" else f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def _measure_path(path: Path, seen_inodes: Optional[Set[Tuple[int, int]]] = None) -> int:
    """Apparent size in bytes without following symlinks; optionally deduplicates hardlinked inodes."""
    try:
        st = os.lstat(path)
    except OSError:
        return 0
    if not path.is_symlink() and path.is_dir():
        total = 0
        stack = [path]
        while stack:
            try:
                with os.scandir(stack.pop()) as entries:
                    for entry in entries:
                        try:
                            est = entry.stat(follow_symlinks=False)
                        except OSError:
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        else:
                            if seen_inodes is not None and est.st_ino != 0:
                                key = (est.st_dev, est.st_ino)
                                if key in seen_inodes:
                                    continue
                                seen_inodes.add(key)
                            total += est.st_size
            except OSError:
                continue
        return total

    if seen_inodes is not None and st.st_ino != 0:
        key = (st.st_dev, st.st_ino)
        if key in seen_inodes:
            return 0
        seen_inodes.add(key)
    return st.st_size


def _measure_paths(paths: Iterable[Path], seen_inodes: Optional[Set[Tuple[int, int]]] = None) -> int:
    return sum(_measure_path(p, seen_inodes) for p in paths)


def _dir_has_entries(path: Path, ignore_names: Sequence[str] = ()) -> bool:
    ignored = set(ignore_names)
    try:
        with os.scandir(path) as entries:
            return any(entry.name not in ignored for entry in entries)
    except OSError:
        return False


def _path_item(label: str, path: Path, *, recreates_with: Optional[str] = None) -> Optional[CleanItem]:
    """Create a mountpoint- and symlink-aware CleanItem for a single path, or None if absent/empty mountpoint."""
    if path.is_symlink():
        return CleanItem(label, CleanActionKind.REMOVE_PATH, (path,), _measure_path(path), recreates_with)
    if os.path.ismount(path):
        if not _dir_has_entries(path):
            return None
        return CleanItem(
            f"{label}/* (mountpoint kept)", CleanActionKind.EMPTY_MOUNTPOINT, (path,), _measure_path(path), recreates_with
        )
    if path.exists():
        return CleanItem(label, CleanActionKind.REMOVE_PATH, (path,), _measure_path(path), recreates_with)
    return None


def _resolve_home(env: Mapping[str, str]) -> Path:
    home = env.get("HOME") or env.get("USERPROFILE")
    return Path(home).expanduser() if home else Path.home()


def resolve_hf_hub_cache_dir(env: Mapping[str, str]) -> Path:
    if env.get("HF_HUB_CACHE"):
        return Path(env["HF_HUB_CACHE"]).expanduser()
    if env.get("HF_HOME"):
        return Path(env["HF_HOME"]).expanduser() / "hub"
    xdg_cache = env.get("XDG_CACHE_HOME")
    base = Path(xdg_cache).expanduser() if xdg_cache else _resolve_home(env) / ".cache"
    return base / "huggingface" / "hub"


def hf_model_cache_dir(hub_dir: Path, repo_id: str) -> Path:
    return hub_dir / ("models--" + repo_id.replace("/", "--"))


def resolve_uv_cache_dir(env: Mapping[str, str], uv_bin: Optional[str]) -> Optional[Path]:
    if env.get("UV_CACHE_DIR"):
        return Path(env["UV_CACHE_DIR"]).expanduser()
    if not uv_bin:
        return None
    try:
        proc = subprocess.run([uv_bin, "cache", "dir"], capture_output=True, text=True, check=True, env=dict(env))
    except (OSError, subprocess.SubprocessError):
        return None
    output = proc.stdout.strip()
    return Path(output) if output else None


def resolve_torchinductor_cache_dir(env: Mapping[str, str]) -> Optional[Path]:
    if env.get("TORCHINDUCTOR_CACHE_DIR"):
        return Path(env["TORCHINDUCTOR_CACHE_DIR"]).expanduser()
    try:
        user = env.get("USER") or getpass.getuser()
    except (KeyError, OSError):
        return None
    return Path(tempfile.gettempdir()) / f"torchinductor_{user}"


def resolve_triton_cache_dir(env: Mapping[str, str]) -> Path:
    if env.get("TRITON_CACHE_DIR"):
        return Path(env["TRITON_CACHE_DIR"]).expanduser()
    return _resolve_home(env) / ".triton" / "cache"


def _pruned_data_dir(root: Path, env: Mapping[str, str]) -> Optional[Path]:
    raw = env.get("PEDREC_DATA_DIR")
    if not raw:
        return None
    try:
        resolved_root = root.resolve()
        resolved_data = Path(raw).expanduser().resolve()
        resolved_data.relative_to(resolved_root)
    except (OSError, ValueError):
        return None
    return None if resolved_data == resolved_root else resolved_data


def _collect_local_items(root: Path, *, include_venv: bool, env: Mapping[str, str]) -> List[CleanItem]:
    items: List[CleanItem] = []
    scheduled_root_dirs: Set[str] = set(PRUNED_ROOT_DIRS)

    if include_venv:
        venv_item = _path_item(".venv", root / ".venv", recreates_with="mise run setup")
        if venv_item is not None:
            items.append(venv_item)

    seen_root_paths: Set[Path] = set()
    root_candidates = [root / name for name in ROOT_CACHE_DIRS]
    for pattern in ROOT_CACHE_GLOBS:
        root_candidates.extend(sorted(root.glob(pattern)))

    for candidate in root_candidates:
        if candidate in seen_root_paths:
            continue
        item = _path_item(candidate.name, candidate)
        if item is not None:
            seen_root_paths.add(candidate)
            if candidate.is_dir() and not candidate.is_symlink():
                scheduled_root_dirs.add(candidate.name)
            items.append(item)

    recursive_dirs: Dict[str, List[Path]] = {name: [] for name in RECURSIVE_CACHE_DIRS}
    stray_bytecode: List[Path] = []
    pruned_data_dir = _pruned_data_dir(root, env)

    for current_root, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        current_path = Path(current_root)
        is_top_level = current_path == root

        kept_dirs: List[str] = []
        for dirname in sorted(dirnames):
            child = current_path / dirname
            if is_top_level and dirname in scheduled_root_dirs:
                continue
            if pruned_data_dir is not None:
                try:
                    if child.resolve() == pruned_data_dir:
                        continue
                except OSError:
                    pass
            if dirname in recursive_dirs:
                recursive_dirs[dirname].append(child)
                continue
            kept_dirs.append(dirname)
        dirnames[:] = kept_dirs

        for filename in sorted(filenames):
            if filename.endswith(STRAY_BYTECODE_SUFFIXES):
                stray_bytecode.append(current_path / filename)

    for dirname in RECURSIVE_CACHE_DIRS:
        found = tuple(recursive_dirs[dirname])
        if found:
            noun = "dir" if len(found) == 1 else "dirs"
            items.append(CleanItem(f"{dirname} ({len(found)} {noun})", CleanActionKind.REMOVE_PATH, found, _measure_paths(found)))

    if stray_bytecode:
        noun = "file" if len(stray_bytecode) == 1 else "files"
        items.append(
            CleanItem(f"*.pyc / *.pyo ({len(stray_bytecode)} {noun})", CleanActionKind.REMOVE_PATH, tuple(stray_bytecode), _measure_paths(stray_bytecode))
        )

    return items


def _lstat_or_none(path: Path) -> Optional[os.stat_result]:
    try:
        return os.lstat(path)
    except OSError:
        return None


def is_nix_store_overlay(
    *,
    ro_store: Path = NIX_RO_STORE_DIR,
    rw_store: Path = NIX_RW_STORE_DIR,
    mounts_file: Path = PROC_MOUNTS,
) -> bool:
    """Detect overlay /nix/store (e.g. dev-sandbox guest with ro erofs boot image + rw nix.img)."""
    if ro_store.exists() or rw_store.exists():
        return True
    try:
        for line in mounts_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[1] == "/nix/store" and parts[2] == "overlay":
                return True
    except OSError:
        pass
    return False


def find_deletable_nix_store_paths(
    *,
    nix_store_bin: str,
    env: Mapping[str, str],
    store_dir: Path = NIX_STORE_DIR,
    ro_store: Path = NIX_RO_STORE_DIR,
    rw_store: Path = NIX_RW_STORE_DIR,
    mounts_file: Path = PROC_MOUNTS,
) -> Tuple[Tuple[Path, ...], Tuple[Path, ...], bool]:
    """Return ``(store_paths_to_delete, paths_to_measure, is_overlay)``.

    On overlay stores (dev-sandbox guests), only dead paths exclusive to ``rw_store`` and absent from
    ``ro_store`` are returned. Deleting any lowerdir path would create a whiteout in ``nix.img`` and
    can render the guest unbootable.
    """
    overlay = is_nix_store_overlay(ro_store=ro_store, rw_store=rw_store, mounts_file=mounts_file)
    if overlay and (not ro_store.is_dir() or not rw_store.is_dir()):
        return (), (), True

    try:
        proc = subprocess.run(
            [nix_store_bin, "--gc", "--print-dead"],
            capture_output=True,
            text=True,
            env=dict(env),
        )
    except OSError:
        return (), (), overlay
    if proc.returncode != 0:
        return (), (), overlay

    store_paths: List[Path] = []
    measure_paths: List[Path] = []
    seen: Set[str] = set()

    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        candidate = Path(line)
        name = candidate.name
        if candidate.parent != store_dir or name in ("", ".", "..", ".links") or name in seen:
            continue
        seen.add(name)

        if overlay:
            if _lstat_or_none(ro_store / name) is not None:
                continue
            rw_entry = rw_store / name
            rw_stat = _lstat_or_none(rw_entry)
            if rw_stat is None or stat.S_ISCHR(rw_stat.st_mode):
                continue
            store_paths.append(candidate)
            measure_paths.append(rw_entry)
        else:
            if _lstat_or_none(candidate) is None:
                continue
            store_paths.append(candidate)
            measure_paths.append(candidate)

    return tuple(store_paths), tuple(measure_paths), overlay


def _collect_shared_cache_items(
    *,
    env: Mapping[str, str],
    uv_bin: Optional[str],
    nix_store_bin: Optional[str],
) -> List[CleanItem]:
    items: List[CleanItem] = []

    if uv_bin:
        uv_cache_dir = resolve_uv_cache_dir(env, uv_bin)
        if uv_cache_dir is not None and uv_cache_dir.exists() and _dir_has_entries(uv_cache_dir, ignore_names=("CACHEDIR.TAG", ".lock")):
            items.append(CleanItem(f"uv cache ({uv_cache_dir})", CleanActionKind.UV_CACHE_CLEAN, (uv_cache_dir,), _measure_path(uv_cache_dir)))

    for label_prefix, path in (
        ("TorchInductor cache", resolve_torchinductor_cache_dir(env)),
        ("Triton cache", resolve_triton_cache_dir(env)),
    ):
        if path is not None:
            item = _path_item(f"{label_prefix} ({path})", path)
            if item is not None:
                items.append(item)

    hf_hub_dir = resolve_hf_hub_cache_dir(env)
    for repo_id in HF_MODEL_REPOS:
        item = _path_item(f"HF cache: {repo_id}", hf_model_cache_dir(hf_hub_dir, repo_id), recreates_with="mise run download:models")
        if item is not None:
            items.append(item)

    if nix_store_bin:
        nix_delete_paths, nix_measure_paths, overlay = find_deletable_nix_store_paths(
            nix_store_bin=nix_store_bin, env=env
        )
        if nix_delete_paths:
            noun = "path" if len(nix_delete_paths) == 1 else "paths"
            scope = "Nix rw-store dead" if overlay else "Nix store dead"
            items.append(
                CleanItem(
                    label=f"{scope} ({len(nix_delete_paths)} {noun})",
                    kind=CleanActionKind.NIX_STORE_DELETE,
                    paths=nix_delete_paths,
                    size_bytes=_measure_paths(nix_measure_paths),
                    measure_paths=nix_measure_paths,
                )
            )

    return items


def build_clean_plan(
    root: Path = REPO_ROOT,
    *,
    include_venv: bool = True,
    include_shared_caches: bool = True,
    env: Optional[Mapping[str, str]] = None,
    uv_bin: Optional[str] = None,
    nix_store_bin: Optional[str] = None,
) -> CleanPlan:
    effective_env = os.environ if env is None else env
    path_env = effective_env.get("PATH", "")
    effective_uv = shutil.which("uv", path=path_env) if uv_bin is None else uv_bin
    effective_nix = shutil.which("nix-store", path=path_env) if nix_store_bin is None else nix_store_bin

    items = _collect_local_items(root, include_venv=include_venv, env=effective_env)
    if include_shared_caches:
        items.extend(_collect_shared_cache_items(env=effective_env, uv_bin=effective_uv, nix_store_bin=effective_nix))

    seen_inodes: Set[Tuple[int, int]] = set()
    total_unique = sum(_measure_paths(item.measure_paths or item.paths, seen_inodes) for item in items)
    return CleanPlan(root=root, items=tuple(items), total_unique_bytes=total_unique)


def _remove_path(path: Path) -> None:
    try:
        if path.is_symlink() or path.is_file():
            path.unlink()
        elif os.path.ismount(path):
            _empty_directory(path)
        elif path.is_dir():
            shutil.rmtree(path)
    except FileNotFoundError:
        return


def _empty_directory(directory: Path) -> None:
    with os.scandir(directory) as entries:
        children = [Path(entry.path) for entry in entries]
    for child in children:
        _remove_path(child)


def execute_clean_plan(
    plan: CleanPlan,
    *,
    dry_run: bool = False,
    env: Optional[Mapping[str, str]] = None,
    uv_bin: Optional[str] = None,
    nix_store_bin: Optional[str] = None,
) -> List[str]:
    if dry_run:
        return []

    effective_env = os.environ if env is None else env
    path_env = effective_env.get("PATH", "")
    effective_uv = shutil.which("uv", path=path_env) if uv_bin is None else uv_bin
    effective_nix = shutil.which("nix-store", path=path_env) if nix_store_bin is None else nix_store_bin
    errors: List[str] = []

    for item in plan.items:
        if item.kind is CleanActionKind.REMOVE_PATH:
            for path in item.paths:
                try:
                    _remove_path(path)
                except OSError as exc:
                    errors.append(f"{path}: {exc}")
        elif item.kind is CleanActionKind.EMPTY_MOUNTPOINT:
            for path in item.paths:
                try:
                    _empty_directory(path)
                except OSError as exc:
                    errors.append(f"{path}: {exc}")
        elif item.kind is CleanActionKind.UV_CACHE_CLEAN:
            if not effective_uv:
                errors.append("uv not found on PATH; could not clean uv cache")
                continue
            try:
                proc = subprocess.run([effective_uv, "cache", "clean"], capture_output=True, text=True, env=dict(effective_env))
            except OSError as exc:
                errors.append(f"uv cache clean failed: {exc}")
                continue
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
                errors.append(f"uv cache clean failed: {detail}")
        elif item.kind is CleanActionKind.NIX_STORE_DELETE:
            if not effective_nix:
                errors.append("nix-store not found on PATH; could not delete dead Nix paths")
                continue
            try:
                proc = subprocess.run(
                    [effective_nix, "--delete", *(str(p) for p in item.paths)],
                    capture_output=True,
                    text=True,
                    env=dict(effective_env),
                )
            except OSError as exc:
                errors.append(f"nix-store --delete failed: {exc}")
                continue
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
                errors.append(f"nix-store --delete failed: {detail}")

    return errors


def resolve_fstrim_command(
    env: Optional[Mapping[str, str]] = None,
    *,
    is_root: Optional[bool] = None,
    fstrim_bin: Optional[str] = None,
    sudo_bin: Optional[str] = None,
    platform: Optional[str] = None,
) -> Optional[Tuple[str, ...]]:
    effective_platform = sys.platform if platform is None else platform
    if effective_platform != "linux":
        return None
    effective_env = os.environ if env is None else env
    path_env = effective_env.get("PATH")
    fstrim = shutil.which("fstrim", path=path_env) if fstrim_bin is None else fstrim_bin
    if not fstrim:
        return None
    running_as_root = (hasattr(os, "geteuid") and os.geteuid() == 0) if is_root is None else is_root
    if running_as_root:
        return (fstrim, "-av")
    sudo = shutil.which("sudo", path=path_env) if sudo_bin is None else sudo_bin
    if not sudo:
        return None
    return (sudo, "-n", fstrim, "-av")


def run_fstrim(
    *,
    env: Optional[Mapping[str, str]] = None,
    cmd: Optional[Sequence[str]] = None,
) -> TrimResult:
    effective_env = os.environ if env is None else env
    trim_cmd = resolve_fstrim_command(effective_env) if cmd is None else tuple(cmd)
    if not trim_cmd:
        return TrimResult(TrimStatus.SKIPPED, message="fstrim not available")
    try:
        proc = subprocess.run(list(trim_cmd), capture_output=True, text=True, env=dict(effective_env))
    except OSError as exc:
        return TrimResult(TrimStatus.FAILED, message=f"fstrim failed: {exc}")

    if proc.returncode == 0:
        lines = tuple(line.strip() for line in proc.stdout.splitlines() if line.strip())
        return TrimResult(TrimStatus.TRIMMED, lines=lines)

    detail = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
    used_sudo_non_interactive = len(trim_cmd) >= 2 and trim_cmd[1] == "-n"
    lower_detail = detail.lower()
    if used_sudo_non_interactive and any(
        hint in lower_detail
        for hint in ("password is required", "a terminal is required", "not in the sudoers", "no tty present")
    ):
        return TrimResult(
            TrimStatus.SKIPPED,
            message="requires root / passwordless sudo (run 'sudo fstrim -av' if needed)",
        )
    return TrimResult(TrimStatus.FAILED, message=f"fstrim failed: {detail}")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Remove recreatable PedRec environment (.venv) and build / runtime caches to free disk space.",
    )
    parser.add_argument("-n", "--dry-run", action="store_true", help="Preview what would be removed without deleting anything.")
    parser.add_argument(
        "--local-only", action="store_true", help="Clean workspace files only and keep shared uv / Torch / HF caches."
    )
    parser.add_argument("--keep-venv", action="store_true", help="Keep .venv and only clean caches and bytecode.")
    parser.add_argument("--no-trim", action="store_true", help="Skip running fstrim after cleaning.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    plan = build_clean_plan(args.root, include_venv=not args.keep_venv, include_shared_caches=not args.local_only)
    trim_cmd = None if args.no_trim else resolve_fstrim_command()

    print(f"PedRec clean ({plan.root})" + (" [dry-run]" if args.dry_run else ""))
    if not plan.items and not trim_cmd:
        print("  Nothing to clean.")
        return 0

    if not plan.items:
        print("  Nothing to delete.")

    verb = "would remove" if args.dry_run else "remove"
    clean_verb = "would clean" if args.dry_run else "clean"
    for item in plan.items:
        action_label = clean_verb if item.kind in (CleanActionKind.UV_CACHE_CLEAN, CleanActionKind.NIX_STORE_DELETE) else verb
        print(f"  {action_label:<12}  {item.label:<48}  {format_bytes(item.size_bytes):>10}")

    errors = execute_clean_plan(plan, dry_run=args.dry_run)

    if trim_cmd:
        if args.dry_run:
            print(f"  {'would run':<12}  fstrim -av")
        else:
            trim_result = run_fstrim(cmd=trim_cmd)
            if trim_result.status is TrimStatus.TRIMMED:
                print(f"  {'trim':<12}  fstrim -av")
                for line in trim_result.lines:
                    print(f"                  {line}")
            elif trim_result.status is TrimStatus.SKIPPED:
                print(f"  {'skip':<12}  fstrim ({trim_result.message})")
            else:
                errors.append(trim_result.message)

    for err in errors:
        print(f"ERROR: {err}", file=sys.stderr)

    if plan.items:
        summary_verb = "Would free" if args.dry_run else "Freed"
        print(f"\n{summary_verb} ~{format_bytes(plan.total_unique_bytes)} (data/, .env, and mise.local.toml untouched).")

    hints = list(dict.fromkeys(item.recreates_with for item in plan.items if item.recreates_with))
    if hints and not args.dry_run:
        print("To resume development:")
        for hint in hints:
            suffix = "  # or setup:cpu / setup:cu128" if hint == "mise run setup" else ""
            print(f"  {hint}{suffix}")

    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
