"""Frictions found running apairo on 11 public datasets (cas concrets 2026-12-09)."""

from __future__ import annotations

import numpy as np
import pytest

from apairo.dataset.raw import RawDataset


def _nested_sensors(seq):
    for sensor in ("lidar", "imu"):
        (seq / sensor / "data").mkdir(parents=True)
        (seq / sensor / "timestamps.txt").write_text("0.0\n0.1\n0.2\n")
        for i in range(3):
            np.save(seq / sensor / "data" / f"{i:010d}.npy", np.zeros((5, 4)))


_DECL = (
    "version: 1\nchannels:\n"
    "  lidar: {loader: npys, directory: lidar/data, key: {name: '(\\d+)$', units: [s]}}\n"
    "  imu: {loader: npys, directory: imu/data, key: {name: '(\\d+)$', units: [s]}}\n"
)


def test_f21_a_declared_nested_layout_is_one_sequence(tmp_path):
    """Friction F-21, cas concrets 2026-12-09: <sensor>/data with a declaration."""
    seq = tmp_path / "drive"
    _nested_sensors(seq)
    (tmp_path / "decl.yaml").write_text(_DECL)
    ds = RawDataset(seq, declare=tmp_path / "decl.yaml")
    assert sorted(ds.keys) == ["imu", "lidar"]


def test_f21_an_undeclared_nested_layout_says_how_to_declare_it(tmp_path):
    """Friction F-21, cas concrets 2026-12-09: the error names the misreading."""
    seq = tmp_path / "drive"
    _nested_sensors(seq)
    with pytest.raises(
        ValueError, match=r"read as a root of 2 sequences.*apairo\.yaml"
    ):
        RawDataset(seq)


def test_f22_a_datetime_clock_names_file_line_and_form(tmp_path):
    """Friction F-22, cas concrets 2026-12-09: timestamps.txt in date-time text."""
    ch = tmp_path / "seq" / "lidar"
    ch.mkdir(parents=True)
    for i in range(2):
        np.save(ch / f"{i}.npy", np.zeros(2))
    (ch / "timestamps.txt").write_text(
        "2011-09-26 13:04:32.35\n2011-09-26 13:04:32.45\n"
    )
    with pytest.raises(ValueError, match=r"timestamps\.txt.*line 1.*one number"):
        RawDataset(ch.parent)


def test_f11_check_samples_bin_frames_for_a_wrong_width(tmp_path):
    """Friction F-11, cas concrets 2026-12-09: 6 float32 per point read as 4."""
    from apairo.cli import main

    ch = tmp_path / "seq" / "lidar"
    ch.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i, n in enumerate((1000, 1001, 1000)):  # one even, one odd count
        rng.normal(size=(n, 6)).astype(np.float32).tofile(ch / f"{i:04d}.bin")
    (ch / "timestamps.txt").write_text("0.0\n0.1\n0.2\n")
    with pytest.raises(SystemExit) as stop:
        main(["check", str(ch.parent)])
    assert stop.value.code == 1


def test_a_table_format_does_not_claim_frame_files(tmp_path, monkeypatch):
    """Frame files are not tables (argoverse2 case, cas concrets 2026-12-09)."""
    from apairo.core import formats as formats_module
    from apairo.core.formats import Format, register_format
    from apairo.dataset.async_layout.dataset import _bare_channel_entries
    from apairo.loader import BINLoader

    class BinTable(Format):
        name = "bin_table_demo"
        loader = BINLoader
        extensions = frozenset({".bin"})
        per_frame = False
        one_channel_per_file = True
        priority = 95

    monkeypatch.setitem(formats_module._FORMATS, "bin_table_demo", None)  # undone
    register_format(BinTable, replace=True)
    lidar = tmp_path / "lidar"
    lidar.mkdir()
    for k in range(3):
        np.zeros((5, 4), np.float32).tofile(lidar / f"{k}.bin")
    assert list(_bare_channel_entries(lidar)) == ["lidar"]


def test_f29_a_declaration_without_channels_is_empty(tmp_path):
    """Friction F-29, cas concrets 2026-12-09: `version: 1` alone declares nothing."""
    from apairo.core.config import read_declaration

    stub = tmp_path / "apairo.yaml"
    stub.write_text("version: 1\n")
    assert read_declaration(stub) == {}
    stub.write_text("version: 1\nchannels: [a]\n")
    with pytest.raises(ValueError, match="'channels' mapping"):
        read_declaration(stub)
