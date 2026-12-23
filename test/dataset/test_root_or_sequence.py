"""Root or sequence: the one rule of ``directory_role``, for opening and ``init``
(review 2026-12-23, CFG-01, 02, 08, 09, 10, 11, 13)."""

from __future__ import annotations

import os
import warnings

import numpy as np
import pytest
import yaml

from apairo.core.config import read_config, read_manifest
from apairo.dataset.raw import RawDataset
from apairo.dataset.raw.dataset import directory_role


def _channel(d, n=3, clock=True):
    d.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        np.save(d / f"{i:06d}.npy", np.full(2, float(i)))
    if clock:
        np.savetxt(d / "timestamps.txt", np.arange(n, dtype=float))


def _tables(seq, *names):
    seq.mkdir(parents=True, exist_ok=True)
    for name in names:
        (seq / f"{name}.csv").write_text("t,x\n0.0,1\n1.0,2\n2.0,3\n")


def _declare(path, channels):
    path.write_text("version: 1\nchannels:\n" + channels)


def _root_with_calib(root):
    for s in ("s1", "s2"):
        _channel(root / s / "lidar")
    (root / "calib").mkdir()
    np.save(root / "calib" / "K.npy", np.eye(3))


# ── CFG-01: channels with a clock make a sequence ────────────────────────────


@pytest.mark.parametrize("nested_clock", [True, False])
def test_a_sequence_with_a_nested_folder_is_a_sequence(tmp_path, nested_clock):
    _channel(tmp_path / "lidar", 5)
    _channel(tmp_path / "imu", 9)
    _channel(tmp_path / "camera" / "left", 4, clock=nested_clock)
    with pytest.warns(UserWarning, match="'camera' are not loaded"):
        ds = RawDataset(tmp_path)
    assert not ds._is_root
    assert ds.keys == ["imu", "lidar"]
    assert len(ds) == 14


def test_opening_the_nested_folder_first_changes_nothing(tmp_path):
    _channel(tmp_path / "lidar", 5)
    _channel(tmp_path / "camera" / "left", 4)
    RawDataset(tmp_path / "camera")  # leaves camera/.apairo
    with pytest.warns(UserWarning, match="'camera' are not loaded"):
        assert RawDataset(tmp_path).keys == ["lidar"]


# ── CFG-02: folders of tables are sequences whatever their siblings hold ─────

_TABLE_KEYS = "  imu: {key: {column: t}}\n  gps: {key: {column: t}}\n"


def test_opening_one_folder_of_tables_does_not_drop_its_siblings(tmp_path):
    for s in ("s1", "s2", "s3"):
        _tables(tmp_path / s, "imu", "gps")
    _declare(tmp_path / "apairo.yaml", _TABLE_KEYS)
    RawDataset(tmp_path / "s1")  # leaves s1/.apairo
    ds = RawDataset(tmp_path)
    assert ds.sequence_ids == ["s1", "s2", "s3"]
    assert len(ds) == 18


def test_a_folder_left_out_of_a_root_is_named(tmp_path):
    _root_with_calib(tmp_path)
    with pytest.warns(UserWarning, match="'calib'.*not read as a sequence"):
        assert RawDataset(tmp_path).sequence_ids == ["s1", "s2"]
    RawDataset.init(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert RawDataset(tmp_path).sequence_ids == ["s1", "s2"]


# ── CFG-08: init decides as opening does ─────────────────────────────────────


@pytest.mark.parametrize("opened_first", [True, False])
def test_init_keeps_a_root_beside_a_stray_folder(tmp_path, opened_first):
    _root_with_calib(tmp_path)
    if opened_first:
        with pytest.warns(UserWarning, match="calib"):
            RawDataset(tmp_path)
    assert RawDataset.init(tmp_path).name == "dataset.yaml"
    assert not (tmp_path / ".apairo" / "channels.yaml").exists()
    assert read_manifest(tmp_path)["sequences"] == ["s1", "s2"]
    assert RawDataset(tmp_path).sequence_ids == ["s1", "s2"]


def test_init_overwrite_frees_a_root_frozen_as_a_sequence(tmp_path):
    _root_with_calib(tmp_path)
    (tmp_path / ".apairo").mkdir()
    (tmp_path / ".apairo" / "channels.yaml").write_text(
        "version: 1\nchannels:\n  calib: {kind: raw, loader: npy}\n"
    )
    RawDataset.init(tmp_path, overwrite=True)
    assert RawDataset(tmp_path).sequence_ids == ["s1", "s2"]


# ── CFG-10: the root's own apairo.yaml recognises its sequences ──────────────

_NESTED = (
    "  lidar: {loader: npys, directory: lidar/data}\n"
    "  cam: {loader: npys, directory: cam/data}\n"
)


@pytest.fixture(params=["in_tree", "external"])
def nested_root(request, tmp_path):
    root = tmp_path / "root"
    for s in ("d1", "d2"):
        _channel(root / s / "lidar" / "data", 3)
        _channel(root / s / "cam" / "data", 4)
    if request.param == "in_tree":
        _declare(root / "apairo.yaml", _NESTED)
        return root, None
    _declare(tmp_path / "decl.yaml", _NESTED)
    return root, tmp_path / "decl.yaml"


def test_a_root_declaring_nested_channels(nested_root):
    root, declare = nested_root
    ds = RawDataset(root, declare=declare)
    assert ds.sequence_ids == ["d1", "d2"]
    assert ds.keys == ["cam", "lidar"]
    assert len(ds) == 14


def test_a_channel_beside_the_nested_ones_drops_no_sequence(nested_root):
    root, declare = nested_root
    _channel(root / "d1" / "imu", 7)
    ds = RawDataset(root, declare=declare)
    assert ds.sequence_ids == ["d1", "d2"]
    assert len(ds) == 21


def test_a_sequence_of_such_a_root_opens_alone(nested_root):
    root, declare = nested_root
    ds = RawDataset(root / "d1", declare=declare)
    assert not ds._is_root
    assert ds.keys == ["cam", "lidar"]


@pytest.mark.parametrize("extra", [False, True])
def test_a_root_of_containers_declared_in_its_own_file(tmp_path, extra):
    h5py = pytest.importorskip("h5py")
    for s in ("d1", "d2"):
        (tmp_path / s).mkdir()
        with h5py.File(tmp_path / s / "x.h5", "w") as f:
            f["j"], f["t"] = np.zeros((4, 2)), np.arange(4.0)
    if extra:
        _channel(tmp_path / "d1" / "lidar")
    _declare(
        tmp_path / "apairo.yaml",
        "  joints: {loader: hdf5, directory: '.', array_file: '*.h5', array: /j, "
        "key: {array: /t, units: [s]}}\n",
    )
    assert RawDataset(tmp_path).sequence_ids == ["d1", "d2"]


# ── CFG-13: a directory that cannot be listed counts for nothing ─────────────


@pytest.mark.skipif(
    os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0,
    reason="needs a directory this user cannot read",
)
@pytest.mark.parametrize("where", ["sequence", "root"])
def test_an_unreadable_directory_is_ignored(tmp_path, where):
    _channel(tmp_path / ("lidar" if where == "sequence" else "s1/lidar"))
    lost = tmp_path / "lost+found"
    lost.mkdir()
    lost.chmod(0)
    try:
        assert RawDataset(tmp_path).keys == ["lidar"]
    finally:
        lost.chmod(0o755)


# ── CFG-09: one warning, for the root ────────────────────────────────────────


def test_a_channel_clockless_in_one_sequence_warns_for_the_root(tmp_path):
    for s in ("s1", "s2", "s3"):
        _channel(tmp_path / s / "imu", 5)
        _channel(tmp_path / s / "lidar", 3, clock=s == "s1")
        _channel(tmp_path / s / "map", 1, clock=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ds = RawDataset(tmp_path)
    assert len(caught) == 1
    message = str(caught[0].message)
    assert "'map' in every sequence" in message
    assert "'lidar' in 2 of 3 (s2, s3)" in message
    assert "ALL the sequences" in message
    assert caught[0].filename == __file__
    # What the message announces.
    assert set(ds.synchronize(reference="imu")[0].data) == {"imu"}


# ── CFG-11: the manifest is updated, atomically ──────────────────────────────


def test_init_again_keeps_the_manifest_fields_it_does_not_write(tmp_path):
    _channel(tmp_path / "s1" / "lidar")
    path = RawDataset.init(tmp_path)
    manifest = {**yaml.safe_load(path.read_text()), "class": "RawDataset", "note": "x"}
    path.write_text(yaml.dump(manifest))
    _channel(tmp_path / "s2" / "lidar")
    RawDataset.init(tmp_path)
    again = read_manifest(tmp_path)
    assert (again["class"], again["note"]) == ("RawDataset", "x")
    assert again["sequences"] == ["s1", "s2"]


def test_an_interrupted_manifest_write_leaves_the_old_one(tmp_path, monkeypatch):
    _channel(tmp_path / "s1" / "lidar")
    path = RawDataset.init(tmp_path)
    before = path.read_text()

    def crash(data, stream=None, **kwargs):
        stream.write("version: 1\nsequences:\n")
        raise KeyboardInterrupt

    monkeypatch.setattr(yaml, "dump", crash)
    with pytest.raises(KeyboardInterrupt):
        RawDataset.init(tmp_path)
    assert path.read_text() == before


# ── CFG-16: names equal as numbers ───────────────────────────────────────────


def test_sequences_equal_as_numbers_have_one_order(tmp_path, monkeypatch):
    from pathlib import Path

    names = ["demo_1", "demo_01", "demo_001", "demo_0001"]
    for s in names:
        _channel(tmp_path / s / "lidar", 2)
    listing = Path.iterdir
    orders = []
    for reverse in (False, True):  # the disk may list them in any order
        monkeypatch.setattr(
            Path,
            "iterdir",
            lambda p, r=reverse: iter(sorted(listing(p), reverse=r)),
        )
        orders.append(RawDataset(tmp_path).sequence_ids)
    assert orders == [sorted(names)] * 2


def test_registry_of_a_plain_sequence_is_unchanged(tmp_path):
    _channel(tmp_path / "lidar")
    RawDataset(tmp_path)
    assert read_config(tmp_path) == {
        "version": 1,
        "channels": {"lidar": {"kind": "raw", "loader": "npys"}},
    }


# ── a channel that is itself a folder of folders (a Zarr group) ──────────────


@pytest.fixture
def group_format(monkeypatch):
    """A plugin format whose channel is a store: a marked directory of arrays."""
    from apairo.core import formats as registry
    from apairo.core.formats import Format, register_format

    class GroupFormat(Format):
        name = "test_group"
        per_frame = False

        def detect(self, directory):
            return (directory / ".group").exists()

        def open(self, directory, meta, files=None):
            raise NotImplementedError

    registry.format_names()  # built-ins in first
    monkeypatch.setattr(registry, "_FORMATS", dict(registry._FORMATS))
    register_format(GroupFormat)


def _group(d, *arrays):
    for name in arrays:
        _channel(d / name, clock=False)
    (d / ".group").touch()


def test_a_sequence_of_container_groups_is_a_sequence(tmp_path, group_format, capsys):
    # GrandTour: 18 Zarr groups; `declare` listed the arrays of the first one.
    from apairo.cli import main

    for g in ("adis", "anymal", "gnss"):
        _group(tmp_path / g, "ang_vel", "timestamp")
    assert directory_role(tmp_path) == "sequence"
    with pytest.raises(SystemExit) as done:
        main(["declare", str(tmp_path), "-o", "-"])
    assert not done.value.code
    channels = yaml.safe_load(capsys.readouterr().out)["channels"]
    assert sorted(channels) == ["adis", "anymal", "gnss"]


def test_a_root_of_sequences_of_groups_is_a_root(tmp_path, group_format):
    for s in ("s1", "s2"):
        for g in ("adis", "gnss"):
            _group(tmp_path / s / g, "ang_vel", "timestamp")
    assert directory_role(tmp_path) == "root"
    assert directory_role(tmp_path / "s1") == "sequence"


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_a_zarr_group_is_not_an_array(tmp_path, zarr_format):
    """The `zarr` format reads an array. A zarr 3 group has a zarr.json too."""
    zarr = pytest.importorskip("zarr")
    from apairo.core.formats import detect_format

    group = zarr.open_group(str(tmp_path / "ep0"), mode="w", zarr_format=zarr_format)
    group.create_array("imu", data=np.zeros((4, 3)))
    assert detect_format(tmp_path / "ep0") is None
    assert detect_format(tmp_path / "ep0" / "imu").name == "zarr"
    assert directory_role(tmp_path) == "root"


# ── init on a directory whose registry names no channel ──────────────────────

_TABLE = "  x: {loader: npy, directory: '.', array_file: t.npy, key: {file: t.txt}}\n"


def _loaded_through(tmp_path):
    """A sequence only an external declaration reads, once loaded: its registry
    is written, empty."""
    seq = tmp_path / "ds"
    (seq / "readme").mkdir(parents=True)
    np.save(seq / "t.npy", np.zeros((3, 2)))
    (seq / "t.txt").write_text("0\n1\n2\n")
    decl = tmp_path / "decl.yaml"
    _declare(decl, _TABLE)
    RawDataset(seq, declare=decl)
    assert read_config(seq)["channels"] == {}
    return seq, decl


def test_init_refuses_a_directory_without_channel_even_once_loaded(tmp_path, capsys):
    from apairo.cli import main

    seq, _ = _loaded_through(tmp_path)
    with pytest.raises(SystemExit) as done:
        main(["init", str(seq)])
    assert done.value.code == 1
    assert "has no channels" in capsys.readouterr().err


@pytest.mark.parametrize("where", ["in the tree", "given"])
def test_init_accepts_an_empty_registry_beside_a_declaration(tmp_path, capsys, where):
    from apairo.cli import main

    seq, decl = _loaded_through(tmp_path)
    if where == "given":
        args = ["--declare", str(decl)]
    else:
        _declare(seq / "apairo.yaml", _TABLE)
        args = []
    with pytest.raises(SystemExit) as done:
        main(["init", str(seq), *args])
    assert not done.value.code
    assert "up to date" in capsys.readouterr().out
