"""``check`` / ``status`` / ``export`` agree with loading, and answer a user's
mistake with a message rather than a traceback."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from apairo.cli import main
from apairo.core.config import CONFIG_DIR, verify_config
from apairo.core.utils.exceptions import KeysEmptyError
from apairo.dataset.raw import RawDataset

ASSETS = Path(__file__).parent.parent / "assets"


def _run(argv) -> int:
    with pytest.raises(SystemExit) as exc:
        main(argv)
    return exc.value.code


def _seq(path: Path) -> Path:
    (path / "lidar").mkdir(parents=True)
    for i in range(3):
        np.save(path / "lidar" / f"{i:06d}.npy", np.zeros(2))
    np.savetxt(path / "lidar" / "timestamps.txt", np.arange(3) * 0.1)
    return path


# ── array_file globs ─────────────────────────────────────────────────────────


def test_check_accepts_the_copy_of_a_globbed_container(tmp_path, capsys):
    pytest.importorskip("h5py")
    pytest.importorskip("av")
    src, copy = tmp_path / "src", tmp_path / "copy"
    shutil.copytree(ASSETS / "mini_reassemble", src)
    assert _run(["export", str(src), str(copy), "--declare", "reassemble"]) == 0
    assert len(RawDataset(copy)) > 0
    capsys.readouterr()
    code = _run(["check", str(copy)])
    assert code == 0, capsys.readouterr().out


@pytest.mark.parametrize(
    "loader, names, pattern, ok",
    [
        ("hdf5", ["a.h5"], "*.h5", True),
        ("video", ["a.mp4"], "*.mp4", True),
        ("hdf5", ["a.h5", "b.h5"], "*.h5", False),  # loading wants exactly one
        ("hdf5", ["a.h5"], "*.hdf5", False),
        ("npy", ["a.npy"], "*.npy", False),  # an npy array_file is not a glob
    ],
)
def test_verify_config_reads_array_file_as_loading_does(
    tmp_path, loader, names, pattern, ok
):
    (tmp_path / "ch").mkdir()
    for name in names:
        (tmp_path / "ch" / name).write_bytes(b"0")
    (tmp_path / CONFIG_DIR).mkdir()
    (tmp_path / CONFIG_DIR / "channels.yaml").write_text(
        "version: 1\nchannels:\n"
        f"  ch: {{loader: {loader}, kind: raw, array_file: '{pattern}'}}\n"
    )
    issues = [i for i in verify_config(tmp_path) if "array_file" in i]
    assert (not issues) == ok, issues


# ── status reads the manifest's sequences ────────────────────────────────────


@pytest.mark.parametrize(
    "listed, loaded, complaint",
    [
        ("[s2]", ["s2"], "'s1' is on disk but not listed"),
        ("[s1, nope]", ["s1"], "'nope' is listed but is not a directory"),
    ],
)
def test_status_follows_the_manifest_sequences(
    tmp_path, capsys, listed, loaded, complaint
):
    root = tmp_path / "root"
    _seq(root / "s1")
    _seq(root / "s2")
    (root / CONFIG_DIR).mkdir()
    (root / CONFIG_DIR / "dataset.yaml").write_text(
        f"version: 1\nsequences: {listed}\n"
    )
    assert _run(["status", str(root), "--json"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["sequences"] == loaded
    assert any(complaint in issue for issue in status["issues"]), status["issues"]

    assert _run(["check", str(root), "--json"]) == 1
    issues = json.loads(capsys.readouterr().out)["issues"]
    assert sum(complaint in issue for issue in issues) == 1, issues


# ── hand-written sidecars that cannot be read ────────────────────────────────

_UNREADABLE = {
    "yaml syntax": ("apairo.yaml", b"channels: [a\n"),
    "numeric channel name": (
        "apairo.yaml",
        b"version: 1\nchannels:\n  0: {loader: npys}\n",
    ),
    "declaration not utf-8": ("apairo.yaml", b"# \xe9\nversion: 1\n"),
    "manifest not utf-8": (f"{CONFIG_DIR}/dataset.yaml", b"name: \xe9\n"),
    "registry not utf-8": (f"{CONFIG_DIR}/channels.yaml", b"# \xe9\n"),
}


@pytest.mark.parametrize("command", ["status", "check", "init"])
@pytest.mark.parametrize("name, text", _UNREADABLE.values(), ids=_UNREADABLE)
def test_an_unreadable_sidecar_is_a_message(tmp_path, capsys, command, name, text):
    seq = _seq(tmp_path / "seq")
    (seq / name).parent.mkdir(exist_ok=True)
    (seq / name).write_bytes(text)
    code = _run([command, str(seq)])
    out = capsys.readouterr()
    assert Path(name).name in out.out + out.err
    # init does not read the manifest it is about to rewrite
    if command != "init":
        assert code == 1 or "issue" in out.out


@pytest.mark.parametrize("name, text", _UNREADABLE.values(), ids=_UNREADABLE)
def test_loading_an_unreadable_sidecar_names_it(tmp_path, name, text):
    seq = _seq(tmp_path / "seq")
    (seq / name).parent.mkdir(exist_ok=True)
    (seq / name).write_bytes(text)
    with pytest.raises(ValueError, match=Path(name).name):
        RawDataset(seq)


# ── export of a profiled layout ──────────────────────────────────────────────


def test_export_says_what_it_covers(tmp_path, capsys):
    src = tmp_path / "kitti"
    shutil.copytree(
        ASSETS / "mini_semantic_kitti", src, ignore=shutil.ignore_patterns(".apairo")
    )
    assert _run(["init", str(src), "--as", "SemanticKittiDataset"]) == 0
    capsys.readouterr()
    with pytest.raises(KeysEmptyError):
        RawDataset(src)
    assert _run(["export", str(src), str(tmp_path / "copy")]) == 1
    assert "RawDataset" in capsys.readouterr().err
    assert not (tmp_path / "copy").exists()
