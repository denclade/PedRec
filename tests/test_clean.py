import os
import stat
import sys
from pathlib import Path

from pedrec.tools import clean


def _write_bytes(path: Path, size: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    return path


def _make_fake_uv(bin_dir: Path, *, fail: bool = False) -> Path:
    script = bin_dir / "uv"
    if fail:
        body = (
            f"#!{sys.executable}\n"
            "import os, sys\n"
            "if sys.argv[1:3] == ['cache', 'dir']:\n"
            "    print(os.environ['UV_CACHE_DIR'])\n"
            "    sys.exit(0)\n"
            "sys.stderr.write('simulated lock error\\n')\n"
            "sys.exit(2)\n"
        )
    else:
        body = (
            f"#!{sys.executable}\n"
            "import os, shutil, sys\n"
            "cache = os.environ['UV_CACHE_DIR']\n"
            "if sys.argv[1:3] == ['cache', 'dir']:\n"
            "    print(cache)\n"
            "elif sys.argv[1:3] == ['cache', 'clean']:\n"
            "    if os.path.isdir(cache):\n"
            "        shutil.rmtree(cache)\n"
            "else:\n"
            "    sys.exit(1)\n"
        )
    script.write_text(body)
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


def test_clean_removes_local_artifacts_and_preserves_protected_files(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()

    # Recreatable local artifacts
    _write_bytes(repo / ".venv" / "lib" / "pkg.py", 1024)
    _write_bytes(repo / ".pytest_cache" / "v" / "cache" / "nodeids", 64)
    _write_bytes(repo / ".mypy_cache" / "3.14" / "meta.json", 64)
    _write_bytes(repo / ".ruff_cache" / "CACHEDIR.TAG", 32)
    _write_bytes(repo / "build" / "out.o", 128)
    _write_bytes(repo / "dist" / "pedrec.whl", 256)
    _write_bytes(repo / "pedrec.egg-info" / "PKG-INFO", 64)
    _write_bytes(repo / ".coverage", 32)
    _write_bytes(repo / "pedrec" / "__pycache__" / "demo.cpython-314.pyc", 512)
    _write_bytes(repo / "notebooks" / ".ipynb_checkpoints" / "a-checkpoint.ipynb", 128)
    _write_bytes(repo / "pedrec" / "stray.pyc", 40)

    # Protected user / project files (must survive)
    src = _write_bytes(repo / "pedrec" / "demo.py", 100)
    env_file = _write_bytes(repo / ".env", 20)
    local_mise = _write_bytes(repo / "mise.local.toml", 30)
    git_obj = _write_bytes(repo / ".git" / "objects" / "aa.pyc", 50)
    data_model = _write_bytes(repo / "data" / "models" / "net.pth", 500)
    data_pycache = _write_bytes(repo / "data" / "__pycache__" / "keep.pyc", 50)
    custom_data_dir = repo / "custom_data"
    custom_data_pyc = _write_bytes(custom_data_dir / "__pycache__" / "keep.pyc", 50)

    env = {"PEDREC_DATA_DIR": str(custom_data_dir)}
    plan = clean.build_clean_plan(repo, include_shared_caches=False, env=env, uv_bin="")
    assert plan.total_unique_bytes == 1024 + 64 + 64 + 32 + 128 + 256 + 64 + 32 + 512 + 128 + 40

    # Dry-run must not delete anything
    assert clean.execute_clean_plan(plan, dry_run=True, env=env, uv_bin="") == []
    assert (repo / ".venv").exists()
    assert (repo / "pedrec" / "__pycache__").exists()

    # Actual run removes artifacts and keeps protected paths
    assert clean.execute_clean_plan(plan, dry_run=False, env=env, uv_bin="") == []
    assert not (repo / ".venv").exists()
    assert not (repo / ".pytest_cache").exists()
    assert not (repo / ".mypy_cache").exists()
    assert not (repo / ".ruff_cache").exists()
    assert not (repo / "build").exists()
    assert not (repo / "dist").exists()
    assert not (repo / "pedrec.egg-info").exists()
    assert not (repo / ".coverage").exists()
    assert not (repo / "pedrec" / "__pycache__").exists()
    assert not (repo / "notebooks" / ".ipynb_checkpoints").exists()
    assert not (repo / "pedrec" / "stray.pyc").exists()

    assert src.exists()
    assert env_file.exists()
    assert local_mise.exists()
    assert git_obj.exists()
    assert data_model.exists()
    assert data_pycache.exists()
    assert custom_data_pyc.exists()

    # Idempotent: second plan finds nothing
    second_plan = clean.build_clean_plan(repo, include_shared_caches=False, env=env, uv_bin="")
    assert second_plan.items == ()
    assert second_plan.total_unique_bytes == 0


def test_clean_empties_mounted_venv_in_place(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    venv = repo / ".venv"
    _write_bytes(venv / "bin" / "python", 200)
    _write_bytes(venv / ".hidden_marker", 16)

    orig_ismount = os.path.ismount
    monkeypatch.setattr(os.path, "ismount", lambda p: Path(p) == venv or orig_ismount(p))

    plan = clean.build_clean_plan(repo, include_shared_caches=False, env={}, uv_bin="")
    assert len(plan.items) == 1
    assert plan.items[0].kind is clean.CleanActionKind.EMPTY_MOUNTPOINT
    assert plan.items[0].recreates_with == "mise run setup"

    assert clean.execute_clean_plan(plan, dry_run=False, env={}, uv_bin="") == []
    assert venv.is_dir()
    assert list(venv.iterdir()) == []

    # Empty mountpoint is not re-listed on subsequent run
    second_plan = clean.build_clean_plan(repo, include_shared_caches=False, env={}, uv_bin="")
    assert second_plan.items == ()


def test_clean_does_not_follow_symlinks(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    external_dir = tmp_path / "external_target"
    precious = _write_bytes(external_dir / "keep.txt", 128)
    venv_link = repo / ".venv"
    venv_link.symlink_to(external_dir)

    plan = clean.build_clean_plan(repo, include_shared_caches=False, env={}, uv_bin="")
    assert clean.execute_clean_plan(plan, dry_run=False, env={}, uv_bin="") == []
    assert not venv_link.is_symlink()
    assert precious.exists()


def test_clean_shared_caches_and_preserves_other_hf_data(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_bytes(repo / ".venv" / "wheel.bin", 400)

    uv_cache = tmp_path / "uv_cache"
    _write_bytes(uv_cache / "archive-v0" / "torch.whl", 2048)
    _write_bytes(uv_cache / "CACHEDIR.TAG", 42)
    fake_uv = _make_fake_uv(tmp_path)

    inductor_dir = tmp_path / "torchinductor_test"
    _write_bytes(inductor_dir / "kernel.so", 512)

    triton_dir = tmp_path / "triton_cache"
    _write_bytes(triton_dir / "kernel.cubin", 256)

    hf_home = tmp_path / "hf_home"
    hf_hub = hf_home / "hub"
    hf_token = _write_bytes(hf_home / "token", 32)
    other_model = _write_bytes(hf_hub / "models--other--llm" / "weights.safetensors", 4096)
    pedrec_rtdetr = _write_bytes(hf_hub / "models--PekingU--rtdetr_v2_r18vd" / "model.safetensors", 1024)
    pedrec_backbone = _write_bytes(
        hf_hub / "models--timm--hgnetv2_b3.ssld_stage2_ft_in1k" / "model.safetensors", 1024
    )

    env = {
        "UV_CACHE_DIR": str(uv_cache),
        "TORCHINDUCTOR_CACHE_DIR": str(inductor_dir),
        "TRITON_CACHE_DIR": str(triton_dir),
        "HF_HOME": str(hf_home),
    }

    # --keep-venv leaves .venv alone
    plan_keep_venv = clean.build_clean_plan(
        repo, include_venv=False, include_shared_caches=True, env=env, uv_bin=str(fake_uv)
    )
    assert all(item.label != ".venv" for item in plan_keep_venv.items)
    assert clean.execute_clean_plan(plan_keep_venv, env=env, uv_bin=str(fake_uv)) == []

    assert (repo / ".venv" / "wheel.bin").exists()
    assert not uv_cache.exists()
    assert not inductor_dir.exists()
    assert not triton_dir.exists()
    assert not pedrec_rtdetr.exists()
    assert not pedrec_backbone.exists()
    assert hf_token.exists()
    assert other_model.exists()

    # Empty uv cache containing only .lock / CACHEDIR.TAG is skipped
    _write_bytes(uv_cache / ".lock", 0)
    _write_bytes(uv_cache / "CACHEDIR.TAG", 42)
    plan_empty_uv = clean.build_clean_plan(
        repo, include_venv=False, include_shared_caches=True, env=env, uv_bin=str(fake_uv)
    )
    assert plan_empty_uv.items == ()


def test_clean_deduplicates_hardlinked_files_in_total(tmp_path):
    repo = tmp_path / "repo"
    uv_cache = tmp_path / "uv_cache"
    cached_file = _write_bytes(uv_cache / "archive-v0" / "shared.so", 1000)
    venv_file = repo / ".venv" / "lib" / "shared.so"
    venv_file.parent.mkdir(parents=True, exist_ok=True)
    os.link(cached_file, venv_file)

    fake_uv = _make_fake_uv(tmp_path)
    env = {
        "UV_CACHE_DIR": str(uv_cache),
        "TORCHINDUCTOR_CACHE_DIR": str(tmp_path / "missing_inductor"),
        "TRITON_CACHE_DIR": str(tmp_path / "missing_triton"),
        "HF_HUB_CACHE": str(tmp_path / "missing_hf"),
    }
    plan = clean.build_clean_plan(repo, include_shared_caches=True, env=env, uv_bin=str(fake_uv))
    assert len(plan.items) == 2
    assert plan.items[0].size_bytes == 1000
    assert plan.items[1].size_bytes == 1000
    assert plan.total_unique_bytes == 1000


def test_clean_reports_uv_failure(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    uv_cache = tmp_path / "uv_cache"
    _write_bytes(uv_cache / "archive-v0" / "pkg.whl", 100)
    failing_uv = _make_fake_uv(tmp_path, fail=True)

    env = {
        "UV_CACHE_DIR": str(uv_cache),
        "TORCHINDUCTOR_CACHE_DIR": str(tmp_path / "missing_inductor"),
        "TRITON_CACHE_DIR": str(tmp_path / "missing_triton"),
        "HF_HUB_CACHE": str(tmp_path / "missing_hf"),
    }
    plan = clean.build_clean_plan(repo, include_shared_caches=True, env=env, uv_bin=str(failing_uv))
    errors = clean.execute_clean_plan(plan, env=env, uv_bin=str(failing_uv))
    assert len(errors) == 1
    assert "simulated lock error" in errors[0]


def test_clean_cli_roundtrip(tmp_path, capsys):
    repo = tmp_path / "repo"
    _write_bytes(repo / ".pytest_cache" / "state", 128)
    _write_bytes(repo / "pkg" / "__pycache__" / "m.cpython-314.pyc", 256)

    rc = clean.main(["--root", str(repo), "--local-only", "--no-trim"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Freed ~384 B" in out
    assert not (repo / ".pytest_cache").exists()
    assert not (repo / "pkg" / "__pycache__").exists()

    rc2 = clean.main(["--root", str(repo), "--local-only", "--no-trim"])
    out2 = capsys.readouterr().out
    assert rc2 == 0
    assert "Nothing to clean." in out2


def test_resolve_fstrim_command():
    assert clean.resolve_fstrim_command(platform="darwin", fstrim_bin="/sbin/fstrim", is_root=True) is None
    assert clean.resolve_fstrim_command(platform="linux", fstrim_bin="", is_root=True) is None
    assert clean.resolve_fstrim_command(platform="linux", fstrim_bin="/sbin/fstrim", is_root=True) == (
        "/sbin/fstrim",
        "-av",
    )
    assert clean.resolve_fstrim_command(
        platform="linux", fstrim_bin="/sbin/fstrim", sudo_bin="/usr/bin/sudo", is_root=False
    ) == ("/usr/bin/sudo", "-n", "/sbin/fstrim", "-av")
    assert (
        clean.resolve_fstrim_command(platform="linux", fstrim_bin="/sbin/fstrim", sudo_bin="", is_root=False) is None
    )


def _make_fake_cmd(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body}")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def test_run_fstrim_success_skip_and_error(tmp_path):
    ok_bin = _make_fake_cmd(
        tmp_path / "fstrim_ok",
        "import sys\nprint('/persist: 1.5 GiB trimmed on /dev/vdb')\nprint('/home: 1.2 GiB trimmed on /dev/vdc')\n",
    )
    res_ok = clean.run_fstrim(cmd=(str(ok_bin), "-av"))
    assert res_ok.status is clean.TrimStatus.TRIMMED
    assert res_ok.lines == ("/persist: 1.5 GiB trimmed on /dev/vdb", "/home: 1.2 GiB trimmed on /dev/vdc")

    sudo_pw = _make_fake_cmd(
        tmp_path / "sudo_pw",
        "import sys\nsys.stderr.write('sudo: a password is required\\n')\nsys.exit(1)\n",
    )
    res_skip = clean.run_fstrim(cmd=(str(sudo_pw), "-n", "/sbin/fstrim", "-av"))
    assert res_skip.status is clean.TrimStatus.SKIPPED
    assert "passwordless sudo" in res_skip.message

    fail_bin = _make_fake_cmd(
        tmp_path / "fstrim_fail",
        "import sys\nsys.stderr.write('fstrim: /persist: FITRIM ioctl failed\\n')\nsys.exit(1)\n",
    )
    res_fail = clean.run_fstrim(cmd=(str(fail_bin), "-av"))
    assert res_fail.status is clean.TrimStatus.FAILED
    assert "FITRIM ioctl failed" in res_fail.message


def test_clean_cli_runs_fstrim_even_when_nothing_to_delete(tmp_path, monkeypatch, capsys):
    repo = tmp_path / "repo"
    repo.mkdir()
    called = []

    monkeypatch.setattr(clean, "resolve_fstrim_command", lambda *a, **kw: ("/sbin/fstrim", "-av"))

    def fake_run_fstrim(*, env=None, cmd=None):
        called.append(cmd)
        return clean.TrimResult(clean.TrimStatus.TRIMMED, lines=("/persist: 62.4 GiB trimmed on /dev/vdb",))

    monkeypatch.setattr(clean, "run_fstrim", fake_run_fstrim)

    # Dry-run shows would run and does not invoke fstrim
    rc_dry = clean.main(["--root", str(repo), "--local-only", "--dry-run"])
    out_dry = capsys.readouterr().out
    assert rc_dry == 0
    assert "would run" in out_dry
    assert called == []

    # Actual run invokes fstrim even with nothing to delete
    rc = clean.main(["--root", str(repo), "--local-only"])
    out = capsys.readouterr().out
    assert rc == 0
    assert called == [("/sbin/fstrim", "-av")]
    assert "Nothing to delete." in out
    assert "/persist: 62.4 GiB trimmed on /dev/vdb" in out


def test_is_nix_store_overlay(tmp_path):
    ro = tmp_path / "ro"
    rw = tmp_path / "rw"
    mounts = tmp_path / "mounts"
    mounts.write_text("/dev/sda1 / ext4 rw 0 0\n")

    assert clean.is_nix_store_overlay(ro_store=ro, rw_store=rw, mounts_file=mounts) is False

    ro.mkdir()
    assert clean.is_nix_store_overlay(ro_store=ro, rw_store=rw, mounts_file=mounts) is True
    ro.rmdir()

    mounts.write_text("overlay /nix/store overlay rw,lowerdir=/nix/.ro-store,upperdir=/nix/.rw-store/store 0 0\n")
    assert clean.is_nix_store_overlay(ro_store=ro, rw_store=rw, mounts_file=mounts) is True


def test_nix_gc_overlay_deletes_only_rw_exclusive_dead_paths(tmp_path, monkeypatch):
    store = tmp_path / "nix" / "store"
    ro = tmp_path / "nix" / ".ro-store"
    rw = tmp_path / "nix" / ".rw-store" / "store"
    mounts = tmp_path / "mounts"
    mounts.write_text("overlay /nix/store overlay rw 0 0\n")

    # 1. Boot-image dead path (ro only, like closure-info) -> MUST NOT be deleted
    _write_bytes(ro / "aaa-closure-info", 500)
    # 2. Copied-up dead path (present in BOTH ro and rw) -> MUST NOT be deleted
    _write_bytes(ro / "bbb-copied-up" / "file", 300)
    _write_bytes(rw / "bbb-copied-up" / "file", 300)
    # 3. Guest-built dead path (rw ONLY) -> MUST be deleted
    _write_bytes(rw / "ccc-guest-build" / "bin", 1200)
    # 4. Simulated whiteout entry in rw -> MUST NOT be deleted
    _write_bytes(rw / "ddd-whiteout", 0)

    log_file = tmp_path / "nix_calls.txt"
    fake_nix = _make_fake_cmd(
        tmp_path / "nix-store",
        "import os, sys\n"
        f"with open({str(log_file)!r}, 'a') as f:\n"
        "    f.write(' '.join(sys.argv[1:]) + '\\n')\n"
        "if sys.argv[1:] == ['--gc', '--print-dead']:\n"
        f"    for name in ('aaa-closure-info', 'bbb-copied-up', 'ccc-guest-build', 'ddd-whiteout', '.links'):\n"
        f"        print(os.path.join({str(store)!r}, name))\n"
        f"    print('/outside/store/evil')\n"
        "elif sys.argv[1:2] == ['--delete']:\n"
        "    sys.exit(0)\n"
        "else:\n"
        "    sys.exit(99)\n",
    )

    real_lstat = clean._lstat_or_none
    whiteout_path = rw / "ddd-whiteout"

    class _FakeChrStat:
        st_mode = stat.S_IFCHR

    monkeypatch.setattr(
        clean,
        "_lstat_or_none",
        lambda p: _FakeChrStat() if Path(p) == whiteout_path else real_lstat(p),
    )

    delete_paths, measure_paths, overlay = clean.find_deletable_nix_store_paths(
        nix_store_bin=str(fake_nix),
        env={},
        store_dir=store,
        ro_store=ro,
        rw_store=rw,
        mounts_file=mounts,
    )
    assert overlay is True
    assert delete_paths == (store / "ccc-guest-build",)
    assert measure_paths == (rw / "ccc-guest-build",)

    # Execute deletion via execute_clean_plan and verify exact args passed to nix-store
    item = clean.CleanItem(
        label="Nix rw-store dead (1 path)",
        kind=clean.CleanActionKind.NIX_STORE_DELETE,
        paths=delete_paths,
        size_bytes=clean._measure_paths(measure_paths),
        measure_paths=measure_paths,
    )
    plan = clean.CleanPlan(root=tmp_path, items=(item,), total_unique_bytes=1200)
    assert clean.execute_clean_plan(plan, env={}, uv_bin="", nix_store_bin=str(fake_nix)) == []

    calls = log_file.read_text().splitlines()
    assert calls == [
        "--gc --print-dead",
        f"--delete {store / 'ccc-guest-build'}",
    ]


def test_nix_gc_overlay_fails_safe_when_layers_missing(tmp_path):
    store = tmp_path / "nix" / "store"
    _write_bytes(store / "aaa-dead", 100)
    mounts = tmp_path / "mounts"
    mounts.write_text("overlay /nix/store overlay rw 0 0\n")

    fake_nix = _make_fake_cmd(
        tmp_path / "nix-store",
        "import sys\nsys.exit(99)\n",
    )
    delete_paths, measure_paths, overlay = clean.find_deletable_nix_store_paths(
        nix_store_bin=str(fake_nix),
        env={},
        store_dir=store,
        ro_store=tmp_path / "missing_ro",
        rw_store=tmp_path / "missing_rw",
        mounts_file=mounts,
    )
    assert overlay is True
    assert delete_paths == ()
    assert measure_paths == ()


def test_nix_gc_non_overlay_deletes_dead_paths(tmp_path):
    store = tmp_path / "nix" / "store"
    _write_bytes(store / "zzz-dead" / "lib", 700)
    mounts = tmp_path / "mounts"
    mounts.write_text("/dev/nvme0n1p2 / ext4 rw 0 0\n")

    fake_nix = _make_fake_cmd(
        tmp_path / "nix-store",
        f"import os, sys\nif sys.argv[1:] == ['--gc', '--print-dead']:\n    print({str(store / 'zzz-dead')!r})\n",
    )
    delete_paths, measure_paths, overlay = clean.find_deletable_nix_store_paths(
        nix_store_bin=str(fake_nix),
        env={},
        store_dir=store,
        ro_store=tmp_path / "no_ro",
        rw_store=tmp_path / "no_rw",
        mounts_file=mounts,
    )
    assert overlay is False
    assert delete_paths == (store / "zzz-dead",)
    assert measure_paths == (store / "zzz-dead",)


def test_clean_cli_runs_nix_gc_before_fstrim(tmp_path, monkeypatch, capsys):
    repo = tmp_path / "repo"
    repo.mkdir()
    order = []

    nix_item = clean.CleanItem(
        label="Nix rw-store dead (1 path)",
        kind=clean.CleanActionKind.NIX_STORE_DELETE,
        paths=(Path("/nix/store/ccc-guest-build"),),
        size_bytes=2048,
    )
    fake_plan = clean.CleanPlan(root=repo, items=(nix_item,), total_unique_bytes=2048)

    monkeypatch.setattr(clean, "build_clean_plan", lambda *a, **kw: fake_plan)
    monkeypatch.setattr(clean, "resolve_fstrim_command", lambda *a, **kw: ("/sbin/fstrim", "-av"))

    def fake_execute(plan, *, dry_run=False, **kw):
        order.append(("execute", [i.kind for i in plan.items], dry_run))
        return []

    def fake_trim(*, env=None, cmd=None):
        order.append(("fstrim", cmd))
        return clean.TrimResult(clean.TrimStatus.TRIMMED, lines=("/nix/.rw-store: 2.0 KiB trimmed",))

    monkeypatch.setattr(clean, "execute_clean_plan", fake_execute)
    monkeypatch.setattr(clean, "run_fstrim", fake_trim)

    rc = clean.main(["--root", str(repo)])
    out = capsys.readouterr().out
    assert rc == 0
    assert order == [
        ("execute", [clean.CleanActionKind.NIX_STORE_DELETE], False),
        ("fstrim", ("/sbin/fstrim", "-av")),
    ]
    assert "Nix rw-store dead (1 path)" in out
    assert "/nix/.rw-store: 2.0 KiB trimmed" in out


def test_nix_store_delete_failure_is_reported(tmp_path):
    failing_nix = _make_fake_cmd(
        tmp_path / "nix-store",
        "import sys\nsys.stderr.write('error: path still alive\\n')\nsys.exit(1)\n",
    )
    item = clean.CleanItem(
        label="Nix rw-store dead (1 path)",
        kind=clean.CleanActionKind.NIX_STORE_DELETE,
        paths=(Path("/nix/store/ccc-guest-build"),),
        size_bytes=100,
    )
    plan = clean.CleanPlan(root=tmp_path, items=(item,), total_unique_bytes=100)
    errors = clean.execute_clean_plan(plan, env={}, uv_bin="", nix_store_bin=str(failing_nix))
    assert len(errors) == 1
    assert "path still alive" in errors[0]


def test_hf_model_repos_match_project_config():
    import timm
    from pedrec.configs import default_paths
    from pedrec.configs.pedrec_net_config import PedRecNetConfig

    backbone_repo = timm.models.get_pretrained_cfg(PedRecNetConfig().model.backbone).hf_hub_id
    assert clean.HF_MODEL_REPOS == (default_paths.RTDETR_MODEL, backbone_repo)
