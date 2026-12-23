"""Frictions found running apairo on 11 public datasets (cas concrets 2026-12-09)."""

from __future__ import annotations

import numpy as np
import pytest

from apairo.dataset.raw import RawDataset


def _seq_with_static_dir(tmp_path):
    seq = tmp_path / "seq"
    (seq / "imu").mkdir(parents=True)
    np.save(seq / "imu" / "0.npy", np.zeros((3, 2)))
    (seq / "imu" / "timestamps.txt").write_text("0.0\n0.1\n0.2\n")
    (seq / "map").mkdir()
    np.save(seq / "map" / "grid.npy", np.zeros((4, 4)))
    return seq


def test_f28_detected_clockless_channel_is_set_aside(tmp_path):
    """Friction F-28, cas concrets 2026-12-09: a static map/ must not block opening."""
    seq = _seq_with_static_dir(tmp_path)
    with pytest.warns(UserWarning, match="'map'.*declare its clock"):
        ds = RawDataset(seq)
    assert ds.keys == ["imu"]


def test_f28_explicit_keys_naming_it_still_fail(tmp_path):
    """Friction F-28, cas concrets 2026-12-09: asking for the clockless channel errors."""
    seq = _seq_with_static_dir(tmp_path)
    with pytest.raises(ValueError, match="No timestamps.txt for 'map'"):
        RawDataset(seq, keys=["imu", "map"])


def test_f28_declared_clockless_channel_still_fails(tmp_path):
    """Friction F-28, cas concrets 2026-12-09: a declared channel needs its clock."""
    seq = _seq_with_static_dir(tmp_path)
    (seq / "apairo.yaml").write_text("version: 1\nchannels:\n  map:\n    loader: npy\n")
    with pytest.raises(ValueError, match="No timestamps.txt for 'map'"):
        RawDataset(seq)


def test_f28_check_does_not_fail_on_the_set_aside_channel(tmp_path):
    """Friction F-28, cas concrets 2026-12-09: check agrees with loading."""
    from apairo.cli import main

    seq = _seq_with_static_dir(tmp_path)
    with pytest.raises(SystemExit) as stop:
        main(["check", str(seq)])
    assert stop.value.code == 0
